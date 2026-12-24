"""F 单只股票杠杆基金尾盘调仓：15:30 时比昨收涨跌超过 1 倍日波动就顺着做到 16:00。"""
import numpy as np
import pandas as pd

import prem as P
import r1
from lev_list import MAP

COST, BIG = 3e-4, 2e7


def frames():
    t = pd.read_parquet(P.P4 / "lev_30m.parquet")
    m = t.t.dt.hour * 60 + t.t.dt.minute
    t = t[(m >= 570) & (m < 960)].assign(m=m, d=t.t.dt.tz_localize(None).dt.normalize())
    w = lambda k, at: t[t.m == at].pivot(index="d", columns="s", values=k)
    f = pd.read_parquet(P.P4 / "lev_day.parquet").assign(d=lambda x: x.t.dt.tz_localize(None).dt.normalize(), usd=lambda x: x.c * x.v)
    f = f.pivot(index="d", columns="s", values="usd")
    size = pd.DataFrame({s: f[[x for x in v.split() if x in f]].fillna(0).sum(axis=1) for s, v in MAP.items()}).rolling(20).mean().shift()
    return w("c", 900), w("o", 930), w("c", 930), size


def F(k=1.0, big=BIG, side=None):
    see, enter, close, size = frames()
    see, close = see.reindex_like(enter), close.reindex_like(enter)
    last = close.shift()
    sd = (close / last - 1).rolling(20).std().shift()
    move = (see / last - 1) / sd
    on = (size.reindex(index=enter.index, columns=enter.columns) >= big) & (move.abs() > k)
    if side:
        on &= np.sign(move) == side
    r = np.sign(move) * (close / enter - 1)
    n = on.sum(axis=1)
    x = ((r - 2 * COST).where(on, 0).sum(axis=1) / np.maximum(n, 5)).fillna(0)
    return x["2022-08":], int(n.sum()), (r.where(on).stack().mean() * 1e4 if n.sum() else 0)


if __name__ == "__main__":
    x, n, g = F()
    print(f"一共 {n} 笔，每笔毛赚 {g:.1f} 个基点，成本 6")
    side = {}
    for name, kw in {"2 倍波动才做": dict(k=2.0), "杠杆基金日均 1 亿美元以上": dict(big=1e8), "只做涨的": dict(side=1), "只做跌的": dict(side=-1)}.items():
        side[name], n, g = F(**kw)
        print(name, n, "笔，每笔毛赚", round(g, 1))
    t = pd.DataFrame(r1.table("F 杠杆基金尾盘", x, side))
    t.to_csv(P.ROOT / "strategy_research_phase4/results/r3.csv", index=False)
    x.to_pickle(P.P4 / "main3.pkl")
    print(t.round(4).to_string(index=False))
