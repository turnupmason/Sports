"""阶段3、5：复现原始回测，审计版重算，把差异一项项拆开，算全部指标。"""
import numpy as np
import pandas as pd

import engine as E
from common import SETS, cagr, drawdown, full_metrics, minute_nav, quick, trade_log


def original():
    """原回测脚本原样调用（不改一行）。"""
    import combo
    from honest import book, votes
    from options import series
    z = combo.legs(1)
    g = pd.read_pickle(E.US / "luck.pkl")["QQQ"].reindex(z.index).fillna(0)
    sd = series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index)
    size = (.02 / sd).clip(upper=2).fillna(0)
    mine, near = (v.shift().reindex(z.index).fillna(0) for v in votes())
    return {"A": book(z, g[0], mine, size, 1.5), "B": book(z, g[list(E.SIX)].mean(axis=1), mine, size, 1.5), "C": book(z, g.mean(axis=1), near, size, 1.5)}


def bridge(b, V):
    """从“和原回测同口径”一步步改到审计版，每步只改一处。"""
    mk, sw = b.mk, b.sw
    k0 = (b.p_in, b.div, sw.live)
    rows = {}
    leg, _, _ = V["B"]
    old = E.Swing(mk)
    old.live = old.c  # 用收盘价定信号
    idx = pd.Series(mk.close, mk.days).pct_change()
    def add(name, w, **o):
        r = b.run(leg, w, **o)
        rows[name] = quick(r, b.rf)
    w_old, w_new = old.vote(), sw.vote()
    b.p_in, b.div = mk.close, np.zeros(mk.n)
    add("① 收盘价定信号、同一收盘价成交，没分红，每天调到准", w_old, band=0.0)
    b.p_in = k0[0]
    add("② 改成 15:51 看价、下一分钟成交", w_new, band=0.0)
    b.div = k0[1]
    add("③ 加上真实分红", w_new, band=0.0)
    add("④ 差不到一成不调仓（和机器人一样）", w_new)
    add("⑤ 整股（1 万美元）＝审计版", w_new, integer=True)
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    b = E.Book()
    V, legs = E.versions(b)
    orig = original()
    said = {"A": (.257, .182, .129, .275, -.038), "B": (.231, .164, .118, .275, .013), "C": (.219, .155, .126, .290, .009)}
    from calm import pain
    from health import after_tax
    rep = {}
    for k, x in orig.items():
        p = pain(x)
        got = (p["年化"], after_tax(x, .2975), p["回撤"], p["亏钱月"], p["最差年"])
        rep[k] = {n + t: v for t, vals in (("·原报告", said[k]), ("·复现", got)) for n, v in zip(("税前年化", "税后年化", "最大回撤", "亏损月份", "最差年"), vals)} | {"一致": all(abs(a - c) < .0006 for a, c in zip(said[k], got))}
    E.save(pd.DataFrame(rep).T, "baseline", "reproduction")
    print(pd.DataFrame(rep).T.to_string())
    br = bridge(b, V)
    br.loc["原始（honest.py）"] = quick(orig["B"], b.rf)
    E.save(br, "baseline", "bridge_B")
    print(br.round(4).to_string())
    out, daily, tabs = {}, {f"{k}原始": v for k, v in orig.items()}, {}
    for k, (leg, w, o) in V.items():
        r, T = b.run(leg, w, table=True, integer=True, **o)
        tr = trade_log(b, k, SETS[k], T)
        path = minute_nav(b, SETS[k], T)
        out[k] = full_metrics(b, k, r, T, tr, path)
        daily[k] = r
        E.save(tr, "baseline", f"trades_{k.replace('+', 'plus')}")
        E.save(T, "baseline", f"account_{k.replace('+', 'plus')}")
        gap = tr.盈亏.sum() - (T.日内盈亏 + T.波段盈亏 - T.成本).sum()
        out[k]["交易明细与账本差（占利润）"] = gap / (T.nav.iloc[-1] - 1e4)
    hold = pd.Series(b.mk.close, b.mk.days)
    daily["QQQ 一直拿"] = ((hold + b.div) / hold.shift() - 1)[b.ok]
    daily["国债"] = b.rf[b.ok]
    D = pd.DataFrame(daily)
    E.save(D, "baseline", "daily_returns")
    M = pd.DataFrame(out)
    E.save(M, "baseline", "metrics")
    print(M.to_string())
    year = (1 + D.fillna(0)).groupby(D.index.year).prod() - 1
    year.index = [f"{y}YTD" if y == 2026 else str(y) for y in year.index]
    E.save(year, "baseline", "yearly")
    month = (1 + D.fillna(0)).resample("ME").prod() - 1
    E.save(month, "baseline", "monthly")
    print(year.round(3).to_string())
    roll = {}
    for k in ("A", "B", "C", "B+", "QQQ 一直拿"):
        x = D[k].fillna(0)
        lg = np.log1p(x)
        for m in (3, 6, 12, 24, 36):
            roll[f"{k}·{m}月收益"] = np.expm1(lg.rolling(m * 21).sum())
        roll[f"{k}·12月回撤"] = x.rolling(252).apply(lambda v: drawdown(v).max(), raw=True)
        ex = x - D.国债.fillna(0)
        roll[f"{k}·12月夏普"] = ex.rolling(252).mean() / ex.rolling(252).std() * 252 ** .5
    R = pd.DataFrame(roll)
    E.save(R, "baseline", "rolling")
    worst = pd.DataFrame({k: {f"最差连续{m}月": R[f"{k}·{m}月收益"].min() for m in (3, 6, 12, 24, 36)} for k in ("A", "B", "C", "B+", "QQQ 一直拿")})
    E.save(worst, "baseline", "worst_windows")
    print(worst.round(3).to_string())
