"""税务账本。两步走：
① book()：逐笔成交 → 先进先出、洗售、分红分类，得到每年短期／长期盈亏（没扣税的账）。
② pay()：按税率算每年的税，次年 4 月 15 日（顺延到交易日）从账户里付，之后本金按比例变小，再滚下去；最后一天全部卖出、付清欠税 = 税后终值。
多资产组合直接用：b = book(trades, nav, close, divs, interest)；pay(b, Rate(...), money)["税后终值"]。

付税怎么影响复利：付税那天各持仓按同一比例卖出凑钱（卖出本身又产生盈亏，计入当年），以后每笔成交同比例缩小。每年 3,000 美元抵扣上限不随比例缩放，所以本金大小会影响结果。
规则（来源见 Raw_Results/tax_notes.md）：
- 持有超过一年才算长期；空头平仓一律短期。
- 洗售：同代码、同方向。亏损平仓前后 30 天内有别的新开仓（平仓前买的要还拿着），一股对一股，亏损不许抵，加进新仓成本，旧仓持有天数并过去。同一笔买单剩下的股不算“替换”（Rev. Rul. 56-602）。日内反复买卖时亏损会一路往后滚，直到替换仓赚钱平掉或 30 天没再开仓。
- 分红：代码在 qualified 里的按合格分红，但每批股票要在除息日前后 121 天里拿够 61 天，不够的算普通分红；其余全算普通分红。state_free 里的代码按比例免州税。
- 净亏损每年最多抵 3,000 美元普通收入（假设工资够抵），其余结转，短期长期分开留。"""
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

QUALIFIED = {"QQQ": 1.0, "QQQM": 1.0, "SPY": 1.0}  # QQQ 按 SEC 年报 100% 合格；QQQM、SPY 按同类假设
STATE_FREE = {"SGOV": .95}  # iShares 2022–2025 年各年在 92.6%–97.5% 之间；BIL 代理期沿用
B = ["短期", "长期", "合格分红", "普通分红", "免州税分红", "利息"]


@lru_cache(None)
def anniv(d):
    x = date.fromordinal(d)
    return (date(x.year + 1, 3, 1) if (x.month, x.day) == (2, 29) else x.replace(year=x.year + 1)).toordinal()


class Lot:
    __slots__ = ("q", "px", "day", "back", "bump", "used", "id", "divs")

    def __init__(self, q, px, day, id, back=0, bump=0.0, used=False, divs=()):
        """back：洗售并过来的持有天数；bump：洗售压在这批股上的每股亏损；used：已当过别的亏损的替换股；divs：[(除息日, 记账格, 每股)]"""
        self.q, self.px, self.day, self.id, self.back, self.bump, self.used, self.divs = q, px, day, id, back, bump, used, list(divs)

    def split(self, q):
        """切出 q 股，自己留下其余。"""
        self.q -= q
        return Lot(q, self.px, self.day, self.id, self.back, self.bump, self.used, self.divs)


def adjust(trades, divs, splits):
    """拆股：全部换算成最后一天的股数和价。splits：[(日期, 代码, 1 股变几股)]"""
    t, divs = trades.copy(), dict(divs)
    t["股数"], t["价"] = t.股数.astype(float), t.价.astype(float)
    for d, s, r in splits:
        k = (t.代码 == s) & (t.日期 < pd.Timestamp(d))
        t.loc[k, "股数"] *= r
        t.loc[k, "价"] /= r
        if s in divs:
            divs[s] = divs[s].where(divs[s].index >= pd.Timestamp(d), divs[s] / r)
    return t, divs


def book(trades, nav, close, divs=None, interest=None, money=None, splits=(), qualified=QUALIFIED, state_free=STATE_FREE):
    """trades：日期、代码、股数（买正卖负）、价、费用（美元），按成交先后排好。nav：每日税前净值。close：{代码: 每日收盘价}（真实价）。
    divs：{代码: 每股分红，按除息日}。interest：每日利息，负数是付出去的。返回 dict，格 = (年, 0 付税日及以前 / 1 以后)。"""
    trades, divs = adjust(trades, divs or {}, splits)
    days = nav.index
    ords = [d.toordinal() for d in days]
    payday = {}
    for d in days:
        if (d.month, d.day) >= (4, 15):
            payday.setdefault(d.year, d.toordinal())
    first = (days[0].year, int((days[0].month, days[0].day) > (4, 15)))
    if first[1] == 1 or days[0].toordinal() == payday.get(days[0].year):
        payday.pop(days[0].year, None)  # 开账那年没有去年的税要付
    cell = lambda d, o: (d.year, int(d.year in payday and o > payday[d.year]))
    G = defaultdict(lambda: dict.fromkeys(B, 0.0))
    disallow, defer = defaultdict(float), defaultdict(float)
    lots = defaultdict(deque)   # 代码 → 未平的批次（同一时刻只会有一个方向，q 恒正）
    side = defaultdict(int)
    pool = defaultdict(deque)   # (代码, 方向) → 等着看 30 天内有没有新开仓的亏损：[天, 股数, 每股亏损, 格, 是否长期, 持有天数]
    U = {}
    n = 0

    def settle_divs(lot, s, end):
        for ex, c, r in lot.divs:
            if min(end, ex + 60) - max(lot.day - lot.back, ex - 61) > 60:  # 卖出那天算、买进那天不算
                x = lot.q * r * qualified[s]
                G[c]["普通分红"] -= x
                G[c]["合格分红"] += x

    def close_part(s, lot, px, o, c):
        """平掉一整个 lot，返回亏损（待判洗售）或 0。"""
        sg = side[s]
        gain = sg * (px - lot.px) - lot.bump
        long = sg > 0 and o > anniv(lot.day - lot.back)
        G[c]["长期" if long else "短期"] += gain * lot.q
        settle_divs(lot, s, o)
        if gain < -1e-12:
            left, year = lot.q, date.fromordinal(o).year
            for i in range(len(lots[s])):  # 先看前 30 天买进、还拿着的别的批次
                w = lots[s][i]
                if left <= 1e-9:
                    break
                if w.used or w.id == lot.id or o - w.day > 30:
                    continue
                q = min(left, w.q)
                if w.q - q > 1e-9:
                    lots[s].insert(i, w.split(q))
                    w = lots[s][i]
                w.used, w.bump, w.back = True, w.bump - gain, w.back + o - lot.day + lot.back
                G[c]["长期" if long else "短期"] -= gain * q
                disallow[year] -= gain * q
                left -= q
            if left > 1e-9:
                pool[s, sg].append([o, left, -gain, c, long, o - lot.day + lot.back])

    def fill(s, d, px, o, c, id):
        nonlocal n
        L = lots[s]
        while abs(d) > 1e-9 and L and side[s] * d < 0:  # 平仓，先进先出
            q = min(abs(d), L[0].q)
            lot = L.popleft() if L[0].q - q <= 1e-9 else L[0].split(q)
            close_part(s, lot, px, o, c)
            d += side[s] * q
        if abs(d) <= 1e-9:
            return
        side[s] = sg = 1 if d > 0 else -1
        q, P = abs(d), pool[s, sg]
        while P and o - P[0][0] > 30:
            P.popleft()
        while q > 1e-9 and P:  # 前 30 天内的亏损滚到这笔新仓上
            e = P[0]
            k = min(q, e[1])
            L.append(Lot(k, px, o, id, e[5], e[2], True))
            G[e[3]]["长期" if e[4] else "短期"] += e[2] * k
            y = date.fromordinal(e[0]).year
            disallow[y] += e[2] * k
            if y < date.fromordinal(o).year:
                defer[y] += e[2] * k
            q -= k
            e[1] -= k
            if e[1] <= 1e-9:
                P.popleft()
        if q > 1e-9:
            L.append(Lot(q, px, o, id))

    def paper(o):
        """浮动盈亏：(短期, 长期)"""
        r = [0.0, 0.0]
        for s, L in lots.items():
            for w in L:
                r[int(side[s] > 0 and o > anniv(w.day - w.back))] += (side[s] * (px_of[s][o] - w.px) - w.bump) * w.q
        return r

    px_of = {s: dict(zip([d.toordinal() for d in c.index], c)) for s, c in close.items()}
    if splits:
        for d, s, r in splits:
            if s in px_of:
                px_of[s] = {o: p / r if o < pd.Timestamp(d).toordinal() else p for o, p in px_of[s].items()}
    dv = {s: {d.toordinal(): r for d, r in x[x != 0].items()} for s, x in divs.items()}
    cost = trades.费用.to_numpy() / trades.股数.abs().to_numpy()
    q = trades.股数.to_numpy()
    rows = defaultdict(list)
    for o, s, a, p in zip([d.toordinal() for d in trades.日期], trades.代码, q, trades.价.to_numpy() + np.sign(q) * cost):
        rows[o].append((s, a, p))
    it = dict(zip(ords, interest.reindex(days).fillna(0))) if interest is not None else {}
    for i, (d, o) in enumerate(zip(days, ords)):
        c = cell(d, o)
        for s, x in dv.items():
            if o in x:
                for w in lots[s]:
                    a = side[s] * w.q * x[o]  # 空头付出去的分红记成负的普通分红
                    G[c]["普通分红"] += a
                    G[c]["免州税分红"] += a * state_free.get(s, 0)
                    if side[s] > 0 and qualified.get(s):
                        w.divs.append((o, c, x[o]))
        G[c]["利息"] += it.get(o, 0.0)
        for s, a, p in rows.get(o, ()):
            n += 1
            fill(s, a, p, o, c, n)
        if payday.get(d.year) == o:
            U[d.year] = (paper(o), nav.iloc[i])
        if i + 1 == len(days) or days[i + 1].year > d.year:
            for s, L in lots.items():
                defer[d.year] += sum(w.bump * w.q for w in L)
    end = paper(o)
    for s, L in lots.items():
        for w in L:
            settle_divs(w, s, o)
    G = {k: G[k] for k in sorted(G)}
    money = float(nav.iloc[0] if money is None else money)
    total = sum(sum(g[k] for k in ("短期", "长期", "合格分红", "普通分红", "利息")) for g in G.values()) + sum(end)
    years = sorted({k[0] for k in G})
    T = pd.DataFrame([{k: sum(G[c][k] for c in G if c[0] == y) for k in B} for y in years], years)
    T["洗售不让抵"] = pd.Series(disallow).reindex(years).fillna(0)
    T["其中推到下一年"] = pd.Series(defer).reindex(years).fillna(0)
    return {"G": G, "U": U, "end": end, "nav": float(nav.iloc[-1]), "money": money, "table": T, "对不上": total - (nav.iloc[-1] - money), "last": days[-1]}


@dataclass
class Rate:
    fed: float = .24
    state: float = .0575
    long: float | None = None    # 空着就按联邦档位推：12% 档 0，37% 档 20%，其余 15%
    niit: bool | None = None     # 空着就按档位推：32% 以上收 3.8%（单身 20 万美元收入线大致落在 24% 档顶上）
    deduct_interest: bool = False  # 融资利息只有逐项扣除的人能抵，默认不抵；开了也只抵到净投资收入为止

    def __post_init__(self):
        if self.long is None:
            self.long = 0.0 if self.fed <= .12 else .2 if self.fed >= .37 else .15
        if self.niit is None:
            self.niit = self.fed >= .32


def year_tax(g, carry, r):
    """一年的税。g：这一年的各项；carry：[短期结转, 长期结转, 利息结转]（正数）。返回 (税, 新结转)。"""
    st, lt = g["短期"] - carry[0], g["长期"] - carry[1]
    if st * lt < 0:  # 短期和长期先互相抵
        st, lt = (0.0, st + lt) if abs(lt) > abs(st) else (st + lt, 0.0)
    cut = min(3000.0, max(-st, 0) + max(-lt, 0))
    a = min(cut, max(-st, 0))  # 先用短期亏损
    left = [max(-st, 0) - a, max(-lt, 0) - (cut - a), 0.0]
    ordinary, pref = max(st, 0) + g["普通分红"] + max(g["利息"], 0), max(lt, 0) + g["合格分红"]
    if r.deduct_interest:
        owe = carry[2] + max(-g["利息"], 0)
        use = min(owe, max(ordinary, 0))
        ordinary, left[2] = ordinary - use, owe - use
    ordinary -= cut
    tax = r.fed * ordinary + r.long * pref + r.state * (ordinary + pref - g["免州税分红"])
    if r.niit:
        tax += .038 * max(ordinary + pref, 0)
    return tax, left


def pay(b, r, money=None):
    """税后往前滚。返回税后终值、累计交税、最后没用完的亏损、每年税单。税是负数时（亏损抵了工资）当退税加回账户。"""
    k, carry, due, bills, paid = 1.0, [0.0, 0.0, 0.0], 0.0, {}, 0.0
    years = sorted({c[0] for c in b["G"]})
    zero = dict.fromkeys(B, 0.0)
    for y in years:
        g0, g1 = b["G"].get((y, 0), zero), b["G"].get((y, 1), zero)
        x = 0.0
        if y in b["U"]:
            (us, ul), nav = b["U"][y]
            x = due / (k * nav)
        else:
            us = ul = 0.0
        y_g = {n: k * g0[n] + k * (1 - x) * g1[n] for n in B}
        y_g["短期"] += k * x * us  # 卖一小块凑税钱，那一小块的浮盈也实现了
        y_g["长期"] += k * x * ul
        if y in b["U"]:
            k *= 1 - x
            paid += due
            due = 0.0
        if y == years[-1]:
            y_g["短期"] += k * b["end"][0]
            y_g["长期"] += k * b["end"][1]
        t, carry = year_tax(y_g, carry, r)
        bills[y] = t
        due += t
    end = k * b["nav"] - due
    return {"税后终值": end, "累计交税": paid + due, "没用完的亏损": carry[0] + carry[1], "税单": pd.Series(bills)}
