"""真实买一卖一抽样（问题02、03、2.4）。只读行情接口，可中断续跑；原始报价存 cache/us，不进仓库。
A：B+、A2、B 真实下单时刻，TQQQ 和 QQQ 同一时刻都取，15:59 平仓全取；另取全部真 QQQM、SGOV 单。每个时刻取 0–30 秒的报价。
B：普通 ETF 和杠杆 ETF 在同一批随机时刻的价差（按年、按时段分层），取到 5 秒。
python3 quotes3.py [每分钟留给别的程序的余量，默认 40]"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import engine3 as E  # noqa
from market import DEC, SEED, SYMS, UNI, US, cal  # noqa

OUT = US / "phase3_quotes.csv"
SEC = (0, 1, 3, 5, 10, 15, 30)
VER = {"B+": {}, "A2": {"thr": .4}, "B": {"legs": {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}, "bills": False}, "A2-QQQ": {"legs": {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}, "bills": False, "thr": .4}}


def orders(name):
    o = {"legs": E.FIRST} | VER[name]
    return E.run(["QQQ"], log=True, **o)[2]


def plan():
    g = np.random.default_rng(SEED)
    L = pd.concat([orders(v).assign(v=v) for v in VER])
    x = L[L.腿 == 0][["日期", "成交分钟"]].drop_duplicates().sort_values(["日期", "成交分钟"])
    late, day = x[x.成交分钟 == 389], x[x.成交分钟 < 389]
    day = day.iloc[g.permutation(len(day))[:3200]]
    jobs = [(s, r.日期, int(r.成交分钟), -2, 31) for y in (day, late) for r in y.itertuples() for s in ("TQQQ", "QQQ")]
    for s, d0 in (("QQQM", "2020-10-14"), ("SGOV", "2020-06-01")):
        y = L[(L.代码 == s) & (L.日期 >= d0)][["日期", "成交分钟"]].drop_duplicates()
        jobs += [(s, r.日期, int(r.成交分钟), -2, 31) for r in y.itertuples()]
    days, half, _ = cal()
    ok = days[~half & (days >= "2016-04-01")]
    rest = ",".join([s for s in SYMS if s != "QQQ"] + [s for v in UNI["leveraged"].values() for s in v if s != "TQQQ"])
    yr = np.array_split(np.arange(len(ok)), 11)  # 按年代分层
    for q in range(1000):
        d = ok[g.choice(yr[q % 11])]
        m = 389 if q % 5 == 0 else 381 if q % 5 == 1 else int(g.choice(DEC)) + 1
        jobs.append((rest, d, m, -3, 5.5))
    p = g.permutation(len(jobs))
    extra = set(range(4400, 6400))  # 盘中单第 2,200 个以后的放最后，时间不够就到此为止（抽样本来就是随机顺序，不影响代表性）
    return [jobs[i] for i in p if i not in extra] + [jobs[i] for i in p if i in extra]


def ask(url):
    for i in range(8):
        r = subprocess.run(["curl", "-sS", "-m", "60", "--compressed", "-w", "\n%header{x-ratelimit-remaining}", "-K", str(US.parent / "alpaca.curl"), url], capture_output=True, text=True).stdout
        body, _, left = r.rpartition("\n")
        try:
            d = json.loads(body)
            if d.get("quotes") is not None:
                return d, int(left or 100)
            if "message" not in d:
                return {"quotes": {}}, int(left or 100)
        except ValueError:
            pass
        time.sleep(4 * (i + 1))
    raise RuntimeError("报价取不到")


def main(spare):
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT, usecols=["键"]).键)
    f = open(OUT, "a")
    if not done:
        f.write("键,代码,日期,分钟,秒,买价,卖价,买量,卖量,报价时刻差\n")
    wait = [0.0]

    def one(j):
        syms, d, m, a, b = j
        key = f"{syms if ',' not in syms else 'X'}-{d.date()}-{m}"
        if key in done:
            return
        while time.time() < wait[0]:
            time.sleep(.5)
        t = (pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(minutes=570 + m)).tz_convert("UTC")
        z = lambda s: (t + pd.Timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        got, tok = {}, ""
        while True:
            q, left = ask(f"https://data.alpaca.markets/v2/stocks/quotes?feed=sip&limit=10000&symbols={syms}&start={z(a)}&end={z(b)}" + (f"&page_token={tok}" if tok else ""))
            for s, v in q["quotes"].items():
                got.setdefault(s, []).extend((x["t"], x["bp"], x["ap"], x["bs"], x["as"]) for x in v if x["bp"] > 0 and x["ap"] > x["bp"])
            if left < spare:
                wait[0] = time.time() + 6
                time.sleep(6)
            tok = q.get("next_page_token")
            if not tok:
                break
        rows = []
        for s, v in got.items():
            if not v:
                continue
            at = (pd.to_datetime([x[0] for x in v], format="ISO8601", utc=True) - t).total_seconds().to_numpy()
            for sec in SEC if a == -2 else (5,):
                i = max(int(np.searchsorted(at, sec, "right")) - 1, 0)
                rows.append(f"{key},{s},{d.date()},{m},{sec},{v[i][1]},{v[i][2]},{v[i][3]},{v[i][4]},{at[i] - sec:.3f}\n")
        f.write("".join(rows) or f"{key},无,{d.date()},{m},0,,,,,\n")
        f.flush()

    jobs = plan()
    print(len(jobs), "个时刻，已有", len(done), flush=True)
    with ThreadPoolExecutor(4) as p:
        for k, _ in enumerate(p.map(one, jobs)):
            if k % 200 == 0:
                print(k, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
