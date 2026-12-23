"""阶段三到七的登记实验：每个编号对应一套传给引擎的参数。成交、资金、成本全和修正版 B+ 一样，只差登记的那一处。
python3 exp.py 3 4   跑这两个阶段（不写就全跑）"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd

import ev
from ev import DEC, RAW, V1
from judge import REG, fill, row, verdict
from sig2 import Feat, confirm, gate, tranche2

desk = ev.Desk()
s, n = desk.s, desk.s.n
F = Feat(s)
base = s.tranche()
YES = np.ones(base.shape, bool)
days = desk.days
px = pd.Series(s.sw.c.to_numpy(), s.sw.c.index)  # 日收盘（含 2016 年前指数）
ret = px.pct_change()


@nb.njit(cache=True)
def at_entry(x, mult, lanes=6):
    """每份开仓那一刻按 mult 定大小，拿到离场为止；mult 为 0 就先不开，下次再看。"""
    out = np.zeros(x.shape)
    for i in range(x.shape[0]):
        for a in range(lanes):
            p, m = 0.0, 0.0
            for j in range(a, x.shape[1], lanes):
                if x[i, j] != p or m == 0:
                    p, m = x[i, j], mult[i, j]
                out[i, j] = p * m
    return out


def past_median(x, least=60):
    """每列（同一时刻）用今天以前全部日子的中位数。"""
    return pd.DataFrame(x).expanding(least).median().shift().to_numpy()


def back(x):
    """今天以前的数据（按全日历）对齐到交易日。"""
    return x.shift().reindex(days).to_numpy()


vix = pd.to_numeric(pd.read_csv(ev.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
v0 = vix.reindex(days, method="ffill").shift().to_numpy()
vmed = vix.rolling(252).median().reindex(days, method="ffill").shift().to_numpy()
er = F.er[:, DEC]
er_low = er < past_median(er)
open30 = (s.mk.h[:, :30].max(1) - s.mk.l[:, :30].min(1)) / s.mk.o0 / s.mk.vol(14)
o30_low = open30 < pd.Series(open30).expanding(60).median().shift().to_numpy()
wide = lambda x: np.repeat(np.asarray(x)[:, None], len(DEC), 1)
m_ = lambda bad, k: np.where(bad, k, 1.0)
up50, up200 = (back((px > px.rolling(k).mean()) * 1.0) > 0 for k in (50, 200))
trend = lambda up: np.where(wide(up), base > 0, base < 0)
W = lambda x: s.way(x)
G = lambda ok=YES, **k: W(gate(base, ok, **k))

rule = {"RSI2": s.sw.oversold(), "连跌": s.sw.drops(), "MACD": s.sw.macd(), "50日线": s.sw.above()}
rr = pd.DataFrame({k: v * 0 + v for k, v in rule.items()}, px.index)
legs = rr.shift() * ret.to_numpy()[:, None]  # 每条规则 1 倍时的日收益（含 2016 年前指数预热）
cut = s.sw.cut
R4 = rr.to_numpy()


def erc(C):
    x = np.ones(len(C)) / len(C)
    for _ in range(200):
        x = x * (np.mean(x * (C @ x)) / np.maximum(x * (C @ x), 1e-12)) ** .5
        x /= x.sum()
    return x


def weights(kind):
    v = legs.rolling(252).std().shift()
    if kind == "Z1":
        a = 1 / v
        a = a.div(a.sum(axis=1), axis=0)
    elif kind == "Z3":
        g = pd.DataFrame({"反": legs[["RSI2", "连跌"]].mean(axis=1), "顺": legs[["MACD", "50日线"]].mean(axis=1)}).rolling(252).std().shift()
        a = 1 / g
        a = a.div(a.sum(axis=1), axis=0)
        a = pd.DataFrame({"RSI2": a["反"] / 2, "连跌": a["反"] / 2, "MACD": a["顺"] / 2, "50日线": a["顺"] / 2})
    else:
        a = pd.DataFrame(np.nan, legs.index, legs.columns)
        k0 = s.sw.k
        for i in range(k0, len(legs), 5):
            a.iloc[i] = erc(np.cov(legs.iloc[i - 252:i].T.to_numpy()))
        a = a.ffill()
    return cut((a * rr).sum(axis=1).to_numpy())


def leave(*k):
    keep = [c for c in rule if c not in k]
    return cut(rr[keep].mean(axis=1).to_numpy())


def risk(r, look=14):
    v = s.mk.vol(look)
    a = np.nan_to_num(np.minimum(r / v, 2.0))
    if look == 14:
        b = np.where(s.nxt > 0, s.nxt, 0)
        b = np.minimum(np.where(b >= 2, np.nan, b) * r / .02, 2.0)
        mk = s.mk  # 触顶时要用没截断的波动重算
        last, at = mk.close[mk.ix], np.searchsorted(mk.ix, np.arange(n))
        for i in np.flatnonzero(np.isnan(b)):
            p = np.r_[last[at[i] - 14:at[i]], mk.c[i, ev.SW]]
            b[i] = min(r / np.std(p[1:] / p[:-1] - 1, ddof=1), 2.0)
    else:
        b = np.r_[a[1:], a[-1]]  # 60 天波动多一天影响极小；只用来给短债留额度
    return {"size": a, "nxt": b}


def weekly():
    wk = days.to_period("W")
    first = pd.Series(s.size).groupby(np.asarray(wk)).transform("first").to_numpy()
    same = np.r_[np.asarray(wk[1:] == wk[:-1]), False]
    return {"size": first, "nxt": np.where(same, first, s.nxt)}


v20 = ret.rolling(20).std() * 252 ** .5
vol20 = back(v20)
hot = back((v20 > v20.rolling(252).quantile(.8)) * 1.0) > 0


def even():
    """两条腿各按过去一年自己的实际波动调到年 10%，倍数限在 0.5–2。"""
    a, b = desk.run(w=np.zeros(n), bills=False, start="2016-01-05", lots=False).r, desk.run(intraday=False, bills=False, start="2016-01-05", lots=False).r
    f = lambda x: np.nan_to_num((.10 / (x.rolling(252, min_periods=60).std() * 252 ** .5)).clip(.5, 2).shift().reindex(days).to_numpy(), nan=1.0)
    ka, kb = f(a), f(b)
    return {"size": np.minimum(s.size * ka, 2), "nxt": np.minimum(s.nxt * ka, 2), "w": s.w * kb}


c1 = lambda k: F.cross[:, DEC] < k
EXP = {
    "A1": lambda: dict(thr=.25), "A2": lambda: dict(thr=.4), "A3": lambda: dict(thr=.6), "B1": lambda: dict(thr=.2, edge=True), "B2": lambda: dict(thr=.35, edge=True), "B3": lambda: dict(thr=.5, edge=True),
    "C1": lambda: dict(way=W(tranche2(F, .75))), "C2": lambda: dict(way=W(tranche2(F, .5))), "C3": lambda: dict(way=W(tranche2(F, None))),
    "D1": lambda: dict(way=G(cool=2)), "D2": lambda: dict(way=G(cool=3)), "D3": lambda: dict(way=G(most=2)), "E1": lambda: {},
    "F1": lambda: dict(way=W(tranche2(F, away=2e-4))), "F2": lambda: dict(way=W(tranche2(F, away=5e-4))), "F3": lambda: dict(way=W(tranche2(F, away=1e-3))),
    "G1": lambda: dict(way=s.way(base, 12)), "G2": lambda: dict(way=s.way(base, 18)), "G3": lambda: dict(way=s.way(base, 3)),
    "P1": lambda: dict(way=W(s.tranche(vwap=False))), "P2": lambda: dict(way=W(np.sign(s.mk.c - s.mk.vwap)[:, DEC] * s.full[:, None])), "P3": lambda: dict(size=np.ones(n), nxt=np.ones(n)), "P4": lambda: dict(way=W(np.maximum(base, 0))), "P5": lambda: dict(way=W(np.minimum(base, 0))),
    "S1": lambda: dict(way=W(tranche2(F, away_vol=.1))), "S2": lambda: dict(way=W(tranche2(F, away_vol=.2))), "S3": lambda: dict(way=W(tranche2(F, away_vol=.3))),
    "K1": lambda: dict(way=G(confirm(base, 2))), "K2": lambda: dict(way=G(confirm(base, 3))), "V1": lambda: dict(way=G(F.rvol[:, DEC] > 1)), "V2": lambda: dict(way=G(F.rvol[:, DEC] > 1.2)), "T1": lambda: dict(way=G(trend(up50))), "T2": lambda: dict(way=G(trend(up200))),
    "X1": lambda: dict(way=G(c1(4))), "X2": lambda: dict(way=G(c1(8))), "X3": lambda: dict(way=G(c1(12))), "N1": lambda: dict(way=G(nofast=2)), "N2": lambda: dict(way=G(oneway=True)),
    "R1": lambda: dict(way=W(at_entry(base, m_(er_low, .5)))), "R2": lambda: dict(way=W(at_entry(base, m_(er_low, 0.)))), "R3": lambda: dict(way=W(at_entry(base, m_(wide(o30_low), .5)))), "R4": lambda: dict(way=W(at_entry(base, m_(wide(o30_low), 0.)))),
    "R5": lambda: dict(way=W(at_entry(base, m_(wide(v0 < vmed), .5)))), "R6": lambda: dict(way=W(at_entry(base, m_(wide(v0 < vmed), 0.)))),
    "Q1": lambda: dict(w=leave("RSI2")), "Q2": lambda: dict(w=leave("连跌")), "Q3": lambda: dict(w=leave("MACD")), "Q4": lambda: dict(w=leave("50日线")), "Q5": lambda: dict(w=leave("RSI2", "连跌")), "Q6": lambda: dict(w=leave("MACD", "50日线")),
    "Z1": lambda: dict(w=weights("Z1")), "Z2": lambda: dict(w=weights("Z2")), "Z3": lambda: dict(w=weights("Z3")),
    "H1": lambda: dict(cap=1.0), "H2": lambda: dict(cap=1.5), "H3": lambda: dict(cap=1.2, mult=1.0),
    "Y1": lambda: dict(w=s.w * np.minimum(1, .15 / (1.5 * vol20))), "Y2": lambda: dict(w=s.w * np.minimum(1, .20 / (1.5 * vol20))), "Y3": lambda: dict(w=s.w * np.where(hot, .5, 1)),
    "J1": lambda: risk(.01), "J2": lambda: risk(.015), "J3": lambda: risk(.03), "J4": even, "U1": weekly, "U2": lambda: risk(.02, 60), "U3": lambda: dict(band=.2), "U4": lambda: dict(band=.05),
    "O1": lambda: dict(dd=(.08, .04, .5)), "O2": lambda: dict(dd=(.10, .05, .5)), "O3": lambda: dict(dd=(.10, .05, 0.0))}

if __name__ == "__main__":
    reg = pd.read_csv(REG).set_index("编号")
    want = [int(a) for a in sys.argv[1:]] or [3, 4, 5, 6, 7]
    ids = [i for i in reg.index if reg.阶段[i] in want and i in EXP]
    T0, T02 = desk.run(), desk.run(bp=2.0, fee=6e-5)
    b = row(desk, T0.r, T0, twice=T02.r)
    keep = {"对照": T0.r}

    def one(i):
        o = EXP[i]()
        T, T2 = desk.run(**o), desk.run(**o, bp=2.0, fee=6e-5)
        keep[i] = T.r
        return i, row(desk, T.r, T, T0.r, T2.r) | {"方向": reg.方向[i], "设置": reg.设置[i]}

    one(ids[0])  # 先编译、先备好重抽样下标，免得几个线程一起做
    with ThreadPoolExecutor(2) as p:
        t = pd.DataFrame(dict(p.map(one, ids))).T
    num = [c for c in t if c not in ("方向", "设置")]
    t[num] = t[num].astype(float)
    t = verdict(t, b)
    fill(t)
    tag = "".join(map(str, want))
    pd.concat([pd.DataFrame({"对照": b}).T, t]).to_csv(RAW / f"exp_{tag}.csv", encoding="utf-8-sig")
    pd.DataFrame(keep).to_parquet(RAW / f"exp_{tag}_daily.parquet")
    print({k: round(float(v), 4) for k, v in b.items()})
    print(t[["设置", "年化", "回撤", "夏普", "换手", "成本翻倍年化", "2022年", "夏普差", "p", "Holm p", "夏普差16-20", "夏普差21-26", "结论"]].round(3).to_string())
