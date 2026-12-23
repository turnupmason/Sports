"""真实盘口抽样：修正版 B+ 真实下单时刻之后 1、5、15 秒的 TQQQ、QQQM、SGOV 买一卖一。只读行情接口，可中断续跑。
python3 quotes.py        抽样（约 10 分钟）
python3 quotes.py sum    汇总成每一美元真实成交额的成本"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import ev

OUT = ev.US / "phase2_quotes.csv"
N, SEC = {"TQQQ": 420, "QQQM": 120, "SGOV": 60}, (1, 5, 15)


def plan():
    d = ev.Desk()
    _, L = d.run(log=True)
    rng = np.random.default_rng(ev.SEED + 1)
    out = []
    for s, n in N.items():
        x = L[(L.代码 == s) & (L.日期 >= ("2016-02-01" if s == "TQQQ" else "2023-01-03"))]
        x = x[x.分钟 < 389].reset_index(drop=True)
        out.append(x.loc[rng.permutation(len(x))[:n]])
    # 品种轮流排，早停也各有样本
    y = pd.concat([o.assign(序=np.arange(len(o)) / len(o)) for o in out]).sort_values("序")
    return y, d


def take():
    y, d = plan()
    done = set(pd.read_csv(OUT).键) if OUT.exists() else set()
    f = open(OUT, "a")
    if not done:
        f.write("键,日期,分钟,代码,方向,秒,买价,卖价,买量,卖量,回测价\n")
    jobs = [(f"{r.代码}-{r.日期.date()}-{int(r.分钟)}-{sec}", sec, r) for r in y.itertuples() for sec in SEC]

    def one(job):
        key, sec, r = job
        t = (pd.Timestamp(r.日期).tz_localize("America/New_York") + pd.Timedelta(minutes=570 + int(r.分钟), seconds=sec)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        x = subprocess.run(["curl", "-sS", "-m", "40", "-K", str(ev.ROOT / "cache/alpaca.curl"), f"https://data.alpaca.markets/v2/stocks/{r.代码}/quotes?start={t}&limit=1&feed=sip"], capture_output=True, text=True).stdout
        try:
            q = json.loads(x)["quotes"][0]
            f.write(f"{key},{r.日期.date()},{int(r.分钟)},{r.代码},{np.sign(r.股数):.0f},{sec},{q['bp']},{q['ap']},{q['bs']},{q['as']},{r.价}\n")
            f.flush()
        except (KeyError, IndexError, TypeError, ValueError):
            print("缺", key, x[:120], file=sys.stderr)

    with ThreadPoolExecutor(8) as p:  # 单个请求慢，八路并发；每 0.5 秒最多发一个，给模拟盘留额度
        for j in jobs:
            if j[0] not in done:
                p.submit(one, j)
                time.sleep(.5)


def summary():
    q = pd.read_csv(OUT)
    q = q[(q.买价 > 0) & (q.卖价 > q.买价) & (q.卖价 / q.买价 < 1.004)].copy()
    mid = (q.买价 + q.卖价) / 2
    q["总成本bp"] = q.方向 * (np.where(q.方向 > 0, q.卖价, q.买价) / q.回测价 - 1) * 1e4
    q["半价差bp"] = (q.卖价 - q.买价) / 2 / mid * 1e4
    q["漂移bp"] = q.方向 * (mid / q.回测价 - 1) * 1e4
    g = q.groupby(["代码", "秒"])
    t = pd.DataFrame({"样本": g.size(), "平均总成本bp": g.总成本bp.mean(), "标准误": g.总成本bp.sem(), "中位总成本bp": g.总成本bp.median(), "半价差均值bp": g.半价差bp.mean(), "半价差中位bp": g.半价差bp.median(), "半价差P95bp": g.半价差bp.quantile(.95), "漂移均值bp": g.漂移bp.mean()})
    y = q[q.代码 == "TQQQ"].groupby([pd.to_datetime(q.日期).dt.year]).半价差bp.agg(["mean", "median", "count"])
    return t, y


if __name__ == "__main__":
    if "sum" in sys.argv:
        t, y = summary()
        t.to_csv(ev.RAW / "s1_quotes.csv", encoding="utf-8-sig")
        y.to_csv(ev.RAW / "s1_quotes_tqqq_year.csv", encoding="utf-8-sig")
        five = t.平均总成本bp.xs(5, level="秒").round(2).to_dict()  # 下单后 5 秒按对手价成交；QQQ 用第一阶段同样方法量的（约 300 个样本）
        x = pd.read_csv(ev.ROOT / "strategy_validation/results/execution_failure/quote_delay.csv")
        k = x[x.iloc[:, 0].astype(str).str.fullmatch(r"5(\.0)?|5 ?秒")].iloc[0]
        five["QQQ"] = round(float(k[[c for c in x if "总成本" in c or "成本" in c][0]]), 2)
        (ev.RAW / "s1_quotes_bp.json").write_text(json.dumps(five))
        print(five)
        print(t.round(3).to_string(), "\n", y.round(3).to_string())
    else:
        take()
