"""第 11 项：税。账本和付税滚动仍用第三阶段的 tax.py（一字不改），这里只改一件事：3.8% 投资税（NIIT）按报税身份和收入线单独算，不再跟着联邦税率自动加。
NIIT＝3.8% ×（净投资收入、收入超过线的部分，两个取小）。线：单身和户主 20 万、夫妻合报 25 万、夫妻分报 12.5 万，不随通胀调整。来源：IRS Topic 559。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import boot
from boot import E, M
import tax as X
from tax import Rate, book, pay  # noqa

LINE = {"单身": 200_000, "夫妻合报": 250_000, "夫妻分报": 125_000, "户主": 200_000}
_old = X.year_tax


@dataclass
class Person(Rate):
    status: str = "单身"
    wage: float | None = None  # 投资以外的收入。None＝不知道，用 niit 开关假设

    def __post_init__(self):
        self.niit = bool(self.niit)  # 不填＝不加，绝不看联邦税率自动加
        super().__post_init__()


def niit_base(g, carry, r):
    """净投资收入（盈亏先互抵，亏损最多抵 3,000）和超线部分取小。融资利息按不能扣处理。"""
    st, lt = g["短期"] - carry[0], g["长期"] - carry[1]
    net = max(st + lt, -3000.0)
    nii = max(net + g["普通分红"] + g["合格分红"] + max(g["利息"], 0), 0.0)
    return nii if r.wage is None else min(nii, max(r.wage + nii - LINE[r.status], 0.0))


def year_tax(g, carry, r):
    if not isinstance(r, Person):
        return _old(g, carry, r)
    on = r.wage is not None or r.niit
    keep, r.niit = r.niit, False
    try:
        t, left = _old(g, carry, r)
    finally:
        r.niit = keep
    return t + (.038 * niit_base(g, carry, r) if on else 0.0), left


X.year_tax = year_tax
days = M.cal()[0]


def ledger(T, L):
    """引擎流水 → 税务账本。作废没成交的单不进账；TQQQ 当天进出，不受拆股影响。"""
    L = L[(L.状态 != 3) & (L.股数 != 0)]
    syms = sorted(set(L.代码))
    P = {s: E.px(s) for s in syms}
    col = lambda s, k: pd.Series(np.nan_to_num(P[s][k]), days)
    sp = [(d, s, float(x)) for s in syms if s != "TQQQ" for d, x in col(s, "ratio").items() if x not in (0, 1) and T.index[0] < d <= T.index[-1]]
    t = pd.DataFrame({"日期": L.日期, "代码": L.代码, "股数": L.股数, "价": L.价, "费用": L.滑点 + L.规费})
    b = book(t, T.nav, {s: col(s, "close") for s in syms}, {s: col(s, "div") for s in syms}, T["利息"], T.attrs["money"], splits=sp)
    assert abs(b["对不上"]) < T.attrs["money"] * 1e-4, b["对不上"]
    return b


def after(b, r, n):
    """（税后终值, 税后年化, 累计交税）"""
    p = pay(b, r)
    return p["税后终值"], (p["税后终值"] / b["money"]) ** (252 / n) - 1, p["累计交税"]
