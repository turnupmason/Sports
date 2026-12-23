"""第 7 项：`qbars > 380` 有没有让早上的信号偷看下午。办法：把某天某分钟以后的行情、成交、根数全改掉，看那一刻以前的信号、单子、预热窗口动没动。约 40 秒。"""
import contextlib
import copy
import pickle

import numpy as np
import pandas as pd

import boot
from boot import E, M

days, half, qbars = M.cal()
at = lambda d: days.get_loc(pd.Timestamp(d))
CASES = {"熔断（早上）": ["2020-03-09", "2020-03-12", "2020-03-16"], "熔断（中午 12:56）": ["2020-03-18"], "普通日": ["2023-05-10"], "半天市": ["2024-07-03"]}
KINDS = ("下午停牌（价和量都没了）", "下午价格全改", "只把当天根数改少")


def bend(sym, i, m0, kind):
    """改掉第 i 天第 m0 分钟以后的一切。返回新的信号对象和改过的表。"""
    if sym == "QQQ":
        r = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in pickle.loads((M.V1.CKPT / "market_QQQ.pkl").read_bytes()).items()}
        close = None
        if kind == KINDS[0]:
            for k in "ohl":
                r[k][i, m0 + 1:] = r["c"][i, m0]
            r["c"][i, m0 + 1:], r["v"][i, m0 + 1:] = r["c"][i, m0], 0
            r["bars"] = r["bars"].copy(); r["bars"][i] = m0 + 1
        elif kind == KINDS[1]:
            for k in "ohlc":
                r[k][i, m0 + 1:] *= .9
        else:
            r["bars"] = r["bars"].copy(); r["bars"][i] = 200
        return M.ev.Sig(r, close), r
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in M.table(sym).items()}
    q = qbars.copy()
    if kind == KINDS[0]:
        for k in "ohl":
            t[k][i, m0 + 1:] = np.nan
        t["c"][i, m0 + 1:], t["v"][i, m0 + 1:] = t["c"][i, m0], 0
        q[i] = m0 + 1
    elif kind == KINDS[1]:
        for k in "ohlc":
            t[k][i, m0 + 1:] *= .9
    else:
        q[i] = 200
    with swap(M, "cal", lambda: (days, half, q)):
        return M.Sig(sym, t), t


@contextlib.contextmanager
def swap(o, k, v):
    old = getattr(o, k)
    setattr(o, k, v)
    try:
        yield
    finally:
        setattr(o, k, old)


def same(sym, d, m0, kind):
    """那一刻以前的东西是不是一个数都没变。"""
    i = at(d)
    a = M.ev.Sig() if sym == "QQQ" else M.Sig(sym)
    b, _ = bend(sym, i, m0, kind)
    j = i - (0 if sym == "QQQ" else a.a)
    k = int((M.DEC <= m0).sum())
    eq = lambda x, y: bool(np.array_equal(np.nan_to_num(x, nan=-9), np.nan_to_num(y, nan=-9)))
    A, B = a.tranche(), b.tranche()
    r = {"当天这一刻前的方向": eq(A[j, :k], B[j, :k]), "以前每天的方向": eq(A[:j], B[:j]), "当天仓位大小（预热窗口）": eq(a.size[:j + 1], b.size[:j + 1]), "当天噪声带（预热窗口）": eq(a.mk.noise(14)[:j + 1], b.mk.noise(14)[:j + 1]), "以前的波段目标": eq(np.asarray(a.sw.vote())[:j], np.asarray(b.sw.vote())[:j])}
    nxt = eq(A[j + 1], B[j + 1])
    return r | {"第二天的方向也没变（变了不算偷看，前一天收盘后已经知道缺根数）": nxt}


def orders_same(sym, d, m0, kind):
    """整个引擎重跑：这一刻以前的每张单（时刻、股数、价）是不是一张没变。"""
    i = at(d)
    s0 = M.signals(sym)
    b, t = bend(sym, i, m0, kind)
    a = 0 if sym == "QQQ" else b.a
    pad = lambda x: np.concatenate([np.zeros((a,) + x.shape[1:]), x])
    s1 = dict(s0) | {"base": pad(b.tranche()), "size": pad(b.size), "nxt": pad(b.nxt), "rules": pad(np.stack([b.sw.cut(x) for x in (b.sw.oversold(), b.sw.drops(), b.sw.macd(), b.sw.above())], 1))}
    p0 = E.px(sym)
    p1 = {k: v.copy() for k, v in p0.items()}
    if kind == KINDS[0]:
        p1["o"][i, m0 + 1:], p1["c"][i, m0 + 1:], p1["v"][i, m0 + 1:] = np.nan, p1["c"][i, m0], 0
    elif kind == KINDS[1]:
        p1["o"][i, m0 + 1:] *= .9; p1["c"][i, m0 + 1:] *= .9
    end = str(days[i].date())
    run = lambda: E.run([sym], bp=1.0, log=True, thr=.4, start=str(days[max(i - 60, 0)].date()), end=end)[2]
    A = run()
    with swap(M, "signals", lambda s: s1):
        E._px[sym] = p1
        E.block.cache_clear()
        try:
            B = run()
        finally:
            E._px[sym] = p0
            E.block.cache_clear()
    cut = lambda L: L[(L.日期 < days[i]) | (L.成交分钟 <= m0)][["日期", "判断分钟", "成交分钟", "股数", "价"]].to_numpy()
    x, y = cut(A), cut(B)
    return len(x) == len(y) and (x == y).all(), len(x), len(A[A.日期 == days[i]]), len(B[B.日期 == days[i]])


def late_open():
    """另一种偷看：早盘一直没成交，却拿当天后来第一笔当“开盘价”去算 10:00 的信号。逐只数有几天。"""
    rows = []
    for s in M.SYMS:
        t = M.table(s)
        a = t["first"]
        n = ~np.isnan(t["o"][a:])
        first = np.where(n.any(1), n.argmax(1), 999)
        ok = ~half[a:]
        rows.append({"标的": s, "完整交易日": int(ok.sum()), "第一笔晚于 10:00 的天数": int(((first > 29) & ok).sum()), "当天一笔都没有的天数": int(((first == 999) & ok).sum()), "没成交的分钟占比": 1 - n[ok].mean(), "上市第一天": str(days[a].date())})
    return pd.DataFrame(rows)


def splits():
    """拆股并股那天：换算后前后收盘的涨跌，和真实收盘涨跌一不一致。"""
    rows = []
    for s in [*M.SYMS, "TQQQ"]:
        p = E.px(s)
        for i in np.flatnonzero((p["ratio"] != 1) & (p["ratio"] != 0)):
            rows.append({"标的": s, "日期": str(days[i].date()), "1 股变几股": p["ratio"][i], "换算后当天涨跌": p["close"][i] * p["ratio"][i] / p["close"][i - 1] - 1})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rows = []
    for g, ds in CASES.items():
        for d in ds:
            for sym in ("QQQ", "SPY", "GLD"):
                for kind in KINDS:
                    m0 = 100 if g == "半天市" else 200
                    r = same(sym, d, m0, kind)
                    o = orders_same(sym, d, m0, kind) if sym != "QQQ" or kind != KINDS[2] else (True, 0, 0, 0)
                    rows.append({"情形": g, "日期": d, "标的": sym, "改了什么": kind, "从几点以后改": "11:11" if m0 == 100 else "12:51", **r, "这一刻前的单子": bool(o[0]), "比了几张单": o[1]})
    t = boot.save(pd.DataFrame(rows), "lookahead")
    c = t.columns[5:]
    print(t[c].astype(object).apply(lambda x: x.value_counts().to_dict()).to_string())
    z, s = boot.save(late_open(), "late_open"), boot.save(splits(), "split_checks")
    print(z[(z["第一笔晚于 10:00 的天数"] > 0)].to_string(), "\n", s.round(4).to_string())
    print("四个熔断日 QQQ 根数", {d: int(qbars[at(d)]) for g in list(CASES)[:2] for d in CASES[g]}, "根数≤380的非半天市", [str(x.date()) for x in days[(qbars <= 380) & ~half]])
