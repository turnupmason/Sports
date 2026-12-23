"""把组合也放进逐笔税务账本，并写出每天的税后净值。单只 QQQ 的几套由 tax_run.py 算；这里用第三阶段引擎重算一遍，两边应该对得上。
写 tax_nav.csv（每年 4 月 15 日交上一年的税；没扣最后清仓的税）和 tax_portfolios.csv。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa
from c6_portfolio import play, weights  # noqa
from tax import QUALIFIED, Rate, book, pay  # noqa

days = M.cal()[0]
FEDS = (.12, .22, .24, .32, .35, .37)


def ledger(T, L):
    syms = sorted(set(L.代码))
    P = {s: E.px(s) for s in syms}
    col = lambda s, k: pd.Series(np.nan_to_num(P[s][k]), days)
    sp = [(d, s, float(x)) for s in syms for d, x in col(s, "ratio").items() if x not in (0, 1) and T.index[0] < d <= T.index[-1]]
    t = pd.DataFrame({"日期": L.日期, "代码": L.代码, "股数": L.股数, "价": L.价, "费用": L.滑点 + L.规费})
    t = t[t.股数 != 0]
    return book(t, T.nav, {s: col(s, "close") for s in syms}, {s: col(s, "div") for s in syms}, T[INTEREST], T.attrs["money"], splits=[x for x in sp if x[1] not in ("TQQQ", "SQQQ")])


def path(b, nav, r):
    """税后每日净值：交税那天按比例卖一点。"""
    bills, k, s = pay(b, r)["税单"], 1.0, pd.Series(1.0, nav.index)
    for y in sorted(b["U"]):
        due, n = bills.get(y - 1, 0.0), b["U"][y][1]
        k *= 1 - due / (k * n)
        s[s.index >= next(d for d in nav.index if d.year == y and (d.month, d.day) >= (4, 15))] = k
    return nav * s


INTEREST = "利息"
if __name__ == "__main__":
    A2, ex = dict(legs=E.FIRST, thr=.4), dict(bp=E.measured(), log=True)
    runs = {"B（QQQ 成交）": lambda: E.run(["QQQ"], legs={"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}, bills=False, **ex), "B+（TQQQ＋短债）": lambda: E.bplus(**ex), "A2（TQQQ＋短债）": lambda: E.bplus(thr=.4, **ex), "A2 配 QQQ（＋短债）": lambda: E.run(["QQQ"], legs={"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}, thr=.4, **ex), "A2 只用七成本金（探索）": lambda: E.bplus(thr=.4, f=[.7], **ex)}
    for p, n in (("P07", "QQQ＋GLD"), ("P09", "QQQ＋GLD＋TLT"), ("P10", "QQQ＋SPY＋IWM＋GLD＋TLT")):
        runs[f"{p} {n}"] = lambda p=p: play(*weights(p), log=True)
    nav, rows = {}, []
    for k, go in runs.items():
        o = go()
        T, L = o[0], o[-1]
        b = ledger(T, L)
        assert abs(b["对不上"]) < T.attrs["money"] * 1e-4, (k, b["对不上"])
        n = len(T) / 252
        for fed in FEDS:
            p = pay(b, Rate(fed))
            rows.append({"策略": k, "联邦税率": fed, "起点": T.index[0].date(), "税前终值": b["nav"], "税后终值": p["税后终值"], "税前年化": (b["nav"] / 1e4) ** (1 / n) - 1, "税后年化": (p["税后终值"] / 1e4) ** (1 / n) - 1, "累计交税": p["累计交税"]})
        nav[k] = path(b, T.nav, Rate())
        s = E.stats(nav[k].pct_change().fillna(nav[k].iloc[0] / 1e4 - 1))
        print(k, {c: round(float(rows[-4][c]), 4) for c in ("税前年化", "税后年化")}, "税后路径 夏普", round(float(s["夏普"]), 2), "回撤", round(float(s["回撤"]), 3), "对不上", round(b["对不上"], 4), flush=True)
    import tax_run as R  # 一直拿的用原来那套账
    a, z = R.DAYS[0], R.DAYS[-1]
    for k, mix in {"一直拿 QQQ": {"QQQ": 1.0}, "一直拿 SPY": {"SPY": 1.0}, "三分之二 QQQ＋短债": {"QQQ": 2 / 3, "SGOV": 1 / 3}}.items():
        got = []
        old, R.book = R.book, lambda t, v, *x: (got.append(v), old(t, v, *x))[1]
        b = R.hold(mix, 10_000, a, z)
        R.book = old
        nav[k] = path(b, got[0], Rate())
        n = len(got[0]) / 252
        for fed in FEDS:
            p = pay(b, Rate(fed))
            rows.append({"策略": k, "联邦税率": fed, "起点": a.date(), "税前终值": b["nav"], "税后终值": p["税后终值"], "税前年化": (b["nav"] / 1e4) ** (1 / n) - 1, "税后年化": (p["税后终值"] / 1e4) ** (1 / n) - 1, "累计交税": p["累计交税"]})
    pd.DataFrame(rows).round(6).to_csv(RAW / "tax_portfolios.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(nav).round(2).rename_axis("日期").to_csv(RAW / "tax_nav.csv", encoding="utf-8-sig")
    t = pd.DataFrame(rows).pivot(index="策略", columns="联邦税率", values="税后年化")
    print(t.round(4).to_string())
