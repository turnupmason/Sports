"""补取 A2、七成A2、A2用QQQ 每一个日内下单时刻的报价，和到达以后的真实逐笔成交。只读历史行情，可中断续跑。
报价取法和 phase3_review/quotes_r.py 完全一样（目标时刻＝那一分钟开始后 5 秒），写在同一格式的新文件里，旧文件不动。
逐笔：目标时刻以后的前 200 笔，原文只留 cache/us/exec，不进仓库。
python3 get_exec.py quotes | trades | bplus"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase3_review"))
import boot  # noqa
import quotes_r as Q  # noqa

BOX = boot.M.US / "exec"
BOX.mkdir(exist_ok=True)
NEW, TICK = BOX / "quotes.csv", BOX / "trades.jsonl"


def moments(who=("A2", "七成A2", "A2用QQQ")):
    L = pd.read_parquet(boot.OUT / "main_orders.parquet")
    L = L[(L.腿 == 0) & L.版本.isin(who) & (L.状态 != "收盘没成交作废")]
    k = L[["日期", "成交分钟"]].drop_duplicates().sample(frac=1, random_state=20261223)  # 打乱：中途停了，已有的也是随机样本
    return [(str(d.date()), int(m)) for d, m in k.itertuples(index=False)]


def quotes(who=("A2", "七成A2", "A2用QQQ")):
    old = set(pd.read_csv(Q.FILE, usecols=["键"]).键)
    done = old | (set(pd.read_csv(NEW, usecols=["键"]).键) if NEW.exists() else set())
    f = open(NEW, "a")
    if NEW.stat().st_size == 0:
        f.write(Q.HEAD + "\n")

    def one(j):
        d, m = j
        ss = [s for s in ("TQQQ", "QQQ") if f"{s}-{d}-{m}" not in done]
        if ss:
            f.write("".join(Q.row(f"{s}-{d}-{m}", s, d, m, *v) for s, v in Q.two(ss, d, m).items()))
            f.flush()
    go(one, "报价", who)


def trades():
    done = {tuple(json.loads(x)[k] for k in ("d", "m")) for x in open(TICK)} if TICK.exists() else set()
    f = open(TICK, "a")
    url = "https://data.alpaca.markets/v2/stocks/trades?feed=sip&symbols=TQQQ,QQQ"

    def one(j):
        d, m = j
        if (d, m) in done:
            return
        day = pd.Timestamp(d).tz_localize("America/New_York")
        t, end = day + pd.Timedelta(minutes=570 + m, seconds=Q.DELAY), day + pd.Timedelta(hours=16)
        x = Q.ask(f"{url}&limit=10000&start={Q.iso(t)}&end={Q.iso(t + pd.Timedelta(seconds=2))}")["trades"] or {}
        for s in ("TQQQ", "QQQ"):
            y = x.get(s, [])
            if sum(z["s"] for z in y) < 2000:  # 两秒里不够吃，再往后要 200 笔
                y = Q.ask(f"{url.replace('TQQQ,QQQ', s)}&limit=200&start={Q.iso(t)}&end={Q.iso(min(t + pd.Timedelta(seconds=300), end))}")["trades"]
                y = (y or {}).get(s, [])
            x[s] = [[z["t"], z["p"], z["s"], "".join(z["c"])] for z in y[:200]]
        f.write(json.dumps({"d": d, "m": m, **{s: x[s] for s in ("TQQQ", "QQQ")}}) + "\n")
        f.flush()
    go(one, "逐笔")


def go(one, name, who=("A2", "七成A2", "A2用QQQ")):
    J = moments(who)
    print(name, len(J), "个时刻", flush=True)
    with ThreadPoolExecutor(4) as p:
        for k, _ in enumerate(p.map(one, J)):
            if k % 500 == 0:
                print(name, k, time.strftime("%H:%M:%S"), flush=True)
    print(name, "取完", flush=True)


if __name__ == "__main__":
    {"quotes": quotes, "trades": trades, "bplus": lambda: quotes(("B+",))}[sys.argv[1]]()
