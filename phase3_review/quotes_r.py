"""第 3 项：同一批下单时刻，按同一个标准重取两列报价。只读历史行情接口（data.alpaca.markets），不碰交易接口。可中断续跑。
目标时刻＝那一分钟开始后 5 秒（和主检验一样）。
  看得到：时间 ≤ 目标时刻的最后一条有效报价（最多往前找到当天 9:30），绝不看后面。
  到达后：时间 > 目标时刻的第一条有效报价，最多等 60 秒，绝不越过 16:00。
有效＝买一卖一都大于 0、卖一高于买一、价差不到 1%。原文存 cache/us（不进仓库），仓库里只放换算后的 bp。
python3 quotes_r.py"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import boot
from boot import E, M

FILE = M.US / "phase3_review_quotes.csv"
WAIT, DELAY = 60, 5
HEAD = "键,代码,日期,分钟,目标时刻,看得到_时刻,看得到_买一,看得到_卖一,看得到_买量,看得到_卖量,看得到_已过秒,到达后_时刻,到达后_买一,到达后_卖一,到达后_买量,到达后_卖量,到达后_等了秒,时区"


def ask(url):
    for i in range(8):
        r = subprocess.run(["curl", "-sS", "-m", "60", "--compressed", "-w", "\n%header{x-ratelimit-remaining}", "-K", str(boot.ROOT / "cache/alpaca.curl"), url], capture_output=True, text=True).stdout
        body, _, left = r.rpartition("\n")
        try:
            d = json.loads(body)
            if "message" not in d:
                if int(left or 100) < 40:
                    time.sleep(6)
                return d
        except ValueError:
            pass
        time.sleep(4 * (i + 1))
    raise RuntimeError("取不到：" + url.split("?")[0])


ok = lambda x: x["bp"] > 0 and x["bp"] < x["ap"] < x["bp"] * 1.01
iso = lambda t: t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
base = "https://data.alpaca.markets/v2/stocks/quotes?feed=sip"


def edge(s, t, day, back):
    """往前找最后一条，或往后找第一条。"""
    if back:
        spans, sort = [(t - pd.Timedelta(seconds=120), t), (day + pd.Timedelta(minutes=570), t)], "desc"
    else:
        spans, sort = [(t + pd.Timedelta(microseconds=1), min(t + pd.Timedelta(seconds=WAIT), day + pd.Timedelta(hours=16)))], "asc"
    for a, b in spans:
        for x in ask(f"{base}&limit=20&sort={sort}&symbols={s}&start={iso(a)}&end={iso(b)}")["quotes"].get(s, []):
            if ok(x) and (pd.Timestamp(x["t"]) <= t) == back:
                return x


def two(syms, d, m, sec=DELAY):
    """→ {代码: (看得到, 到达后)}"""
    day = pd.Timestamp(d).tz_localize("America/New_York")
    t = day + pd.Timedelta(minutes=570 + m, seconds=sec)
    q = ask(f"{base}&limit=10000&symbols={','.join(syms)}&start={iso(t - pd.Timedelta(seconds=1))}&end={iso(min(t + pd.Timedelta(seconds=1), day + pd.Timedelta(hours=16)))}")
    out = {}
    for s in syms:
        v = [] if q.get("next_page_token") else [x for x in (q["quotes"] or {}).get(s, []) if ok(x)]  # 一页装不下就不用，单独问
        old, new = [x for x in v if pd.Timestamp(x["t"]) <= t], [x for x in v if pd.Timestamp(x["t"]) > t]
        out[s] = old[-1] if old else edge(s, t, day, True), new[0] if new else edge(s, t, day, False), t
    return out


def row(key, s, d, m, a, b, t):
    f = lambda x, sg: ",".join(map(str, (pd.Timestamp(x["t"]).tz_convert("America/New_York").strftime("%H:%M:%S.%f"), x["bp"], x["ap"], x["bs"], x["as"], round(sg * (pd.Timestamp(x["t"]) - t).total_seconds(), 4)))) if x else ",,,,,"
    return f"{key},{s},{pd.Timestamp(d).date()},{m},{t:%H:%M:%S},{f(a, -1)},{f(b, 1)},America/New_York\n"


def moments():
    q = pd.read_csv(M.US / "phase3_quotes.csv", usecols=["键", "代码", "日期", "分钟"]).drop_duplicates("键")
    q = q[q.键.str[0] != "X"]
    q["代码"] = q.键.str.split("-").str[0]
    j = {}
    for s, d, m in zip(q.代码, q.日期, q.分钟):
        j.setdefault((d, int(m)), set()).add(s)
    for thr in (0.0, .4):  # 34 次回退的那一分钟
        L = E.bplus(thr=thr, bp=E.measured(), log=True, fix=False)[2]
        for r in L[L.状态 == 2].itertuples():
            j.setdefault((str(r.日期.date()), 389), set()).add(r.代码)
    return sorted((d, m, tuple(sorted(s))) for (d, m), s in j.items())


def main():
    done = set(pd.read_csv(FILE, usecols=["键"]).键) if FILE.exists() else set()
    f = open(FILE, "a")
    if not done:
        f.write(HEAD + "\n")

    def one(j):
        d, m, ss = j
        ss = [s for s in ss if f"{s}-{d}-{m}" not in done]
        if ss:
            f.write("".join(row(f"{s}-{d}-{m}", s, d, m, *v) for s, v in two(ss, d, m).items()))
            f.flush()

    J = moments()
    print(len(J), "个时刻，已有", len(done), flush=True)
    with ThreadPoolExecutor(6) as p:
        for k, _ in enumerate(p.map(one, J)):
            if k % 200 == 0:
                print(k, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    sys.exit(main())
