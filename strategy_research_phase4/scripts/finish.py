"""收尾：11 类主规则按预注册的四条及格线判，加“全篮子”。F 没有数据时按没过算（p 记 1），不删。约 5 秒。"""
import sys

import numpy as np
import pandas as pd

import prem as P
from combo4 import DESK, RF, ci, show

R = P.ROOT / "strategy_research_phase4/results"
MAIN = {}
for f in ("main1.pkl", "main2.pkl", "main3.pkl"):
    if (P.P4 / f).exists():
        x = pd.read_pickle(P.P4 / f)
        MAIN |= {x.name or "F 杠杆基金尾盘": x} if isinstance(x, pd.Series) else {c: x[c].dropna() for c in x}
T = pd.concat([pd.read_csv(R / f"r{i}.csv") for i in (1, 2, 3) if (R / f"r{i}.csv").exists()])
T = T[T.规则 == "主规则"]
A2 = DESK.run(thr=.4, start="2016-02-01", end="2026-12-22", money=10_000.0)


def gate4(x):
    """按过去 252 天波动放到一年 5%，加到 A2 上；A2 当天最高倍数＋它超过 1.9 倍的部分砍掉。看全程共同日子。"""
    x = x.reindex(A2.index)
    w = (.05 / (x.rolling(252, min_periods=60).std().shift() * 252 ** .5)).clip(upper=5)
    w = np.minimum(w, (1.9 - A2.最大等效倍.shift().fillna(1.9)).clip(lower=0)).where(x.notna(), 0).fillna(0)
    y = A2.r + w * x.fillna(0)
    a, b = show(A2.r), show(y)
    d, s, p = ci(A2.r.to_numpy(), y.to_numpy())
    return a, b, p, w[w > 0].mean()


def holm(p):
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum(np.maximum.accumulate(np.asarray(p)[o] * np.arange(len(p), 0, -1)), 1)
    return q


if __name__ == "__main__":
    rows = []
    for k in "ABCDEFGHKQS":
        t = T[T.类.str.startswith(k)].set_index("段")
        if not len(t):
            rows.append({"类": "F 杠杆基金尾盘", "挑选段年化": np.nan, "p": 1.0})
            continue
        a, b = t.loc["挑选段"], t.loc["封存段"]
        x = next(v for n, v in MAIN.items() if n.startswith(k))
        o, z, p, w = gate4(x)
        rows.append({"类": t.类.iloc[0], "挑选段年化": a.年化超额, "挑选段夏普": a.夏普, "p": a.p, "封存段年化": b.年化超额, "封存段夏普": b.夏普, "和QQQ相关": b.和QQQ相关, "加到A2后夏普": z["夏普"], "加到A2后回撤": z["回撤"], "加的平均倍数": w, "4 组合更好": z["夏普"] > o["夏普"] and z["回撤"] <= o["回撤"] + 1e-9})
    d = pd.DataFrame(rows)
    d["Holm p"] = holm(d.p.to_numpy())
    d["1 挑选段"] = (d.挑选段年化 > 0) & (d["Holm p"] < .10)
    d["2 封存段"] = (d.封存段年化 > 0) & (d.封存段夏普 >= .3)
    d["3 跟QQQ无关"] = d.和QQQ相关.abs() <= .3
    d["4 组合更好"] = d["4 组合更好"].fillna(False).astype(bool)
    d["结论"] = np.where(d[["1 挑选段", "2 封存段", "3 跟QQQ无关", "4 组合更好"]].all(axis=1), "过", np.where(d.挑选段年化.isna(), "没数据，按没过算", "没过"))
    d.to_csv(R / "gates.csv", index=False)
    M = pd.DataFrame(MAIN)["2016-02":]
    w = (.05 / (M.rolling(252, min_periods=60).std().shift() * 252 ** .5)).clip(upper=5)
    B = (w * M).where(w.notna()).mean(axis=1).dropna()
    s = max(P.SEG[c][1][0] for c in MAIN)
    out = [{"段": n, "几类": len(MAIN), **P.line(B[a:]), "和A2相关": B[a:].corr(A2.r.reindex(B[a:].index))} for n, a in ((f"封存段共同时期（{s} 起，正式）", s), ("2022 起（旁证）", "2022"))]
    pd.DataFrame(out).to_csv(R / "basket.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(show(A2.r)); print(d.round(4).T.to_string()); print(pd.DataFrame(out).round(4).T.to_string())
