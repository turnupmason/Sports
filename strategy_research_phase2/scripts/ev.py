"""第二阶段的事件引擎：一分钟一分钟往前走，一本账，真实股数，真实（不复权）价格。
每分钟的次序：①到点的单按这一分钟开盘价成交（买加滑点、卖减滑点、卖出扣规费）→ ②改持仓、改现金 → ③按这一分钟收盘价估净值 → ④用截至这一分钟收盘的数据判断、下单（最早下一分钟成交）。
15:51 那次调仓只看得到 15:50 走完时的价、当时还没平的日内浮动盈亏和当时的现金。规则逐行对应 frozen_strategy/daybot_v2.py。
三种名义分开记：QQQ 等效敞口＝TQQQ 金额×3；成交金额、滑点、规费只按 TQQQ 真实成交金额；保证金占用另算。"""
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "strategy_validation/scripts"))
import engine as V1  # noqa  第一阶段引擎：只借它读行情、算指标用的函数，不用它记账

RAW, CK, US = HERE / "Raw_Results", HERE / "checkpoints", ROOT / "cache/us"
CFG = json.loads((HERE / "configs/config.json").read_text())
SEED, (START, END) = CFG["seed"], CFG["period"]
DEC = np.arange(29, 385, 5)  # 日内判断时刻（那一分钟走完）
SW, FLAT, FIRE = 380, 388, 389


def acts():
    return json.loads((US / "phase2_actions.json").read_text())


def grid(d, days, half):
    """分钟行情 → 天×390 的开盘价、收盘价、成交量。没成交的分钟：估值用之前最近的价，成交等到之后第一个真实开盘价。"""
    m = d.index.hour * 60 + d.index.minute - 570
    t = {k: pd.Series(d[k].to_numpy(), [V1.naive(d.index), m]).unstack().reindex(index=days, columns=range(390)) for k in "ocv"}
    bars = t["c"].notna().sum(axis=1).to_numpy()
    t["c"].iloc[half, 210:] = np.nan
    c = t["c"].ffill(axis=1)
    lead = c.iloc[:, -1].ffill().shift().to_numpy()  # 开盘后还没成交的分钟，用上一天最后的价，不许往后看
    c = np.where(c.isna() & (bars > 0)[:, None], lead[:, None], c)
    o = t["o"].bfill(axis=1).to_numpy().copy()
    o[np.isnan(o)] = c[np.isnan(o)]
    return o, c, t["v"].fillna(0).to_numpy().copy(), bars


def daily(sym):
    return pd.read_pickle(US / f"rawday_{sym}.pkl")["c"]


def paid(sym, days):
    x = {(a["ex_date"], a["rate"] + 0.0, a["special"]) for a in acts()["cash_dividend"] if a["symbol"] == sym}  # 去重：2022-09-19 QQQ 同一笔分红在源数据里记了两次
    s = pd.Series([r for _, r, _ in x], pd.to_datetime([d for d, _, _ in x]), dtype=float).groupby(level=0).sum()
    return s.reindex(days).fillna(0).to_numpy().copy()


def factor(sym, days):
    """某天的不复权价 ÷ 拆股复权价。"""
    f = np.ones(len(days))
    for k in ("forward_split", "reverse_split"):
        for a in acts()[k]:
            if a["symbol"] == sym:
                f[days < pd.Timestamp(a["ex_date"])] *= a["new_rate"] / a["old_rate"]
    return f


def build(real=True):
    """整理全部行情。real=False：QQQM、SGOV 全程用代理，用来量代理和真货差多少。QQQM 上市前用 QQQ 按上市日比价折算、SGOV 上市前用 BIL 折算（都是代理，real 列标出哪天起是真的）。"""
    q = V1.market("QQQ")
    days, half = q.days, q.half
    out = {"days": days, "half": half, "QQQ": {"o": q.o, "c": q.c, "v": q.v, "close": q.close, "div": paid("QQQ", days), "bars": q.bars}}
    t = V1.market("TQQQ")
    f = factor("TQQQ", days)[:, None]
    assert (t.days == days).all()
    out["TQQQ"] = {"o": t.o * f, "c": t.c * f, "v": t.v / f, "close": daily("TQQQ").reindex(days).to_numpy(), "div": paid("TQQQ", days), "bars": t.bars, "split": f[:, 0]}
    for sym, old in (("QQQM", "QQQ"), ("SGOV", "BIL")):
        o, c, v, bars = grid(pd.read_pickle(US / f"rawmin_{sym}.pkl"), days, half)
        close, div = daily(sym).reindex(days).to_numpy().copy(), paid(sym, days)
        first = int(np.flatnonzero(~np.isnan(close))[0]) + 1  # 上市次日起用真的
        if old == "QQQ":
            po, pc, pv, pcl, pdv = q.o, q.c, q.v, q.close, out["QQQ"]["div"]
        else:
            po, pc, pv, _ = grid(pd.read_pickle(US / "rawmin_BIL.pkl"), days, half)
            g = factor("BIL", days)
            po, pc, pcl, pdv = po / g[:, None], pc / g[:, None], daily("BIL").reindex(days).to_numpy() / g, paid("BIL", days) / g
        k = close[first] / pcl[first]
        first = first if real else len(days)
        for a, b, w in ((o, po, k), (c, pc, k), (v, pv, 1)):
            a[:first] = b[:first] * w
        close[:first], div[:first] = pcl[:first] * k, pdv[:first] * k
        for a in (o, c):  # 整天没分钟行情的日子用前一天收盘价垫
            bad = np.isnan(a)
            a[bad] = np.broadcast_to(pd.Series(close).shift().bfill().to_numpy()[:, None], a.shape)[bad]
        out[sym] = {"o": o, "c": c, "v": v, "close": close, "div": div, "bars": bars, "first": first}
    return out


@lru_cache(None)
def data():
    f = CK / "data.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(build(), 4))
    return pickle.loads(f.read_bytes())


class Sig:
    """全部信号。只用当时看得到的数据；和机器人一样，昨收和波动用 15:59 那根的收盘价。"""
    def __init__(self, raw=None, close=None):
        """raw、close 只给篡改未来的测试用。"""
        r = dict(raw or pickle.loads((V1.CKPT / "market_QQQ.pkl").read_bytes()))
        self.mk = mk = V1.Market(r, "QQQ 分钟收盘")
        day = V1.Market(r, "QQQ")  # 波段用官方收盘价，和机器人取日线一致
        if close is not None:
            day.close = close
        self.sw = V1.Swing(day, SW)
        self.days, self.n, self.full = mk.days, mk.n, mk.full
        v = mk.vol(14)
        self.size = np.nan_to_num(np.minimum(.02 / v, 2.0))
        # 明天的仓位，15:51 就要定：今天这根收盘还没有，用 15:50 的价代替
        last = mk.close[mk.ix]
        at = np.searchsorted(mk.ix, np.arange(mk.n))  # 今天以前的完整日个数
        nxt = np.full(mk.n, np.nan)
        for i in range(mk.n):
            if at[i] >= 14:
                p = np.r_[last[at[i] - 14:at[i]], mk.c[i, SW]]
                nxt[i] = np.std(p[1:] / p[:-1] - 1, ddof=1)
        self.nxt = np.nan_to_num(np.minimum(.02 / nxt, 2.0))
        self.w = self.sw.vote()

    def tranche(self, look=14, wide=1.0, vwap=True, at=DEC):
        """每个判断时刻当场的方向（一份的看法）。"""
        return self.mk.state(at, look, wide, vwap)

    def way(self, s=None, every=6):
        """六份：第 j 次判断时的目标＝最近 every 次判断的平均。返回 天×次。"""
        s = self.tranche() if s is None else s
        c = np.cumsum(np.c_[np.zeros(len(s)), s], 1)
        j = np.arange(1, s.shape[1] + 1)
        return (c[:, j] - c[:, np.maximum(j - every, 0)]) / every


LOG = ["天", "分钟", "品种", "股数", "价", "滑点", "规费", "现金后", "持股后", "下单时净值"]
OUT = ["nav", "日内毛利", "波段毛利", "短债毛利", "利息", "分红", "滑点", "规费", "日内成交额", "波段成交额", "短债成交额", "日内满仓等效倍", "收盘波段倍", "收盘短债倍", "盘中最低", "盘中最高", "最大等效倍", "最大保证金占用倍", "最低现金"]


@nb.njit(cache=True)
def walk(money, act, way, at, size, nxt, w, oI, cI, vI, oS, cS, vS, oB, cB, vB, clS, clB, dS, dB, gap,
         times, marg, bills, swing, cap, loan, bpI, bpS, bpB, fee, band, lots, delay, part, thr, edge, ddcut, ddback, ddmul, nlog):
    """act：这天能不能交易。way：天×次的目标方向；at：判断时刻。times：日内基金倍数，marg：它一块钱算几块保证金额度。
    thr：目标和现仓差不到满仓的 thr 倍就不动；edge：1 时只调到不动区的边上。part：每单最多吃掉那一分钟成交量的几成，剩下的撤掉。"""
    n, K = len(act), len(at)
    out = np.zeros((n, 19))
    log = np.zeros((nlog, 10))
    L = 0
    cash, qI, qS, qB, nav, peak, cut = money, 0.0, 0.0, 0.0, money, money, False
    pI, pS, pB = 0.0, clS[0], clB[0]
    for i in range(n):
        r = out[i]
        if i:
            it = min(cash, 0.0) * loan / 360 * gap[i]
            dv = qS * dS[i] + qB * dB[i]
            cash += it + dv
            r[4], r[5] = it, dv
        ps0, pb0 = clS[i - 1] if i else clS[0], clB[i - 1] if i else clB[0]
        sS, sB, gI = 0.0, 0.0, 0.0  # 各腿当天按成交价算的现金流
        startS, startB = qS * ps0, qB * pb0
        lo, hi, gross, used_, lowcash = 1e18, 0.0, 0.0, 0.0, cash
        fullq, first, k = 0.0, True, 0
        want, share, dueI, dueS, eq = 0.0, -1.0, -1, -1, 0.0  # 等着成交的单：日内在 dueI、波段＋短债在 dueS；389 日内全平再补波段
        for m in range(390):
            # ① 成交
            if act[i] and (m == dueI or m == dueS or m == 389):
                for step in range(3):
                    if step == 0 and (m == dueI or m == 389):
                        sym, tgt, now, px, bp, vol = 0, 0.0 if m == 389 else want, qI, oI[i, m], bpI, vI[i, m]
                    elif step >= 1 and (m == dueS or m == 389) and share >= 0:
                        if step == 1:
                            # 规则同 rebalance()：先算两只各要几股，先卖后买
                            pI, pS, pB = cI[i, m - 1], cS[i, m - 1], cB[i, m - 1]
                            E = cash + qI * pI + qS * pS + qB * pB
                            tS = E * min(share, cap) / pS
                            tS = np.floor(tS) if lots else tS
                            if abs(tS - qS) * pS <= band * E:
                                tS = qS
                            tB = qB
                            if bills:
                                sh = tS * pS / E
                                sp = max(min(.98 - sh, cap - sh - marg * min(nxt[i], max(cap - sh, 0.0)) / times), 0.0)
                                tB = E * sp / pB
                                tB = np.floor(tB) if lots else tB
                                if tB > 0 and abs(tB - qB) * pB <= .05 * E:
                                    tB = qB
                            sfirst = tS - qS <= tB - qB
                            eq = E
                        isS = (step == 1) == sfirst
                        if isS:
                            sym, tgt, now, px, bp, vol = 1, tS, qS, oS[i, m], bpS, vS[i, m]
                            if tgt > now:
                                rm = max(cap * eq - abs(qI) * pI * marg - qB * pB, 0.0) / pS
                                tgt = now + min(tgt - now, max((np.floor(rm) if lots else rm) - now, 0.0))
                        else:
                            sym, tgt, now, px, bp, vol = 2, tB, qB, oB[i, m], bpB, vB[i, m]
                            if tgt > now:
                                rm = max(cap * eq - abs(qI) * pI * marg - qS * pS, 0.0) / pB
                                tgt = now + min(tgt - now, max((np.floor(rm) if lots else rm) - now, 0.0))
                    else:
                        continue
                    d = tgt - now
                    if part > 0 and abs(d) > part * vol and not (sym == 0 and tgt == 0):
                        d = np.sign(d) * np.floor(part * vol)
                    if abs(d) < 1e-9:
                        continue
                    slip = abs(d) * px * bp
                    fe = max(-d, 0.0) * px * fee
                    cash -= d * px + slip + fe
                    lowcash = min(lowcash, cash)
                    r[6] += slip; r[7] += fe
                    if sym == 0:
                        qI += d; gI -= d * px; r[8] += abs(d) * px
                    elif sym == 1:
                        qS += d; sS -= d * px; r[9] += abs(d) * px
                    else:
                        qB += d; sB -= d * px; r[10] += abs(d) * px
                    if L < nlog:
                        log[L] = (float(i), float(m), float(sym), d, px, slip, fe, cash, now + d, eq)
                    L += 1
            # ③ 估值
            pI, pS, pB = cI[i, m], cS[i, m], cB[i, m]
            v = cash + qI * pI + qS * pS + qB * pB
            if act[i] or m < 210:
                lo, hi = min(lo, v), max(hi, v)
                gross = max(gross, (abs(qI) * pI * times + qS * pS) / v)
                used_ = max(used_, (abs(qI) * pI * marg + qS * pS + qB * pB) / v)
            # ④ 判断、下单
            if not act[i]:
                continue
            if k < K and m == at[k] and np.isnan(way[i, k]):
                k += 1  # 行情停了 5 分钟以上，这次不动（和机器人一致）
            elif k < K and m == at[k]:
                eq = v
                if first:
                    first = False
                    z = size[i] * (ddmul if cut else 1.0)
                    risk = min(v * z, max(cap * v - qS * pS, 0.0)) / times
                    room = max(cap * v - qS * pS - qB * pB, 0.0) / marg
                    fullq = min(risk, room) / oI[i, 0]
                    r[11] = fullq * oI[i, 0] * times / v
                x = fullq * way[i, k]
                k += 1
                x = np.rint(x) if lots else x
                g = x - qI
                if thr > 0 and x != 0 and abs(g) < thr * fullq - 1e-9:
                    g = 0.0
                elif edge and thr > 0 and x != 0 and g != 0:
                    x -= np.sign(g) * thr * fullq
                    x = np.rint(x) if lots else x
                    g = x - qI
                if abs(g) > 1e-9:
                    want, dueI = x, min(m + 1 + delay, 389)
            if m == 380:
                eq = v
                share = min(w[i] * swing, cap) * (ddmul if cut else 1.0)
                dueS = min(m + 1 + delay, 389)
            if m == 388:
                eq = v
        # 收盘估值
        nav = cash + qI * cI[i, 389] + qS * clS[i] + qB * clB[i]
        r[0], r[1] = nav, gI + qI * cI[i, 389]
        r[2] = qS * clS[i] - startS + sS
        r[3] = qB * clB[i] - startB + sB
        r[12], r[13] = qS * clS[i] / nav, qB * clB[i] / nav
        r[14], r[15], r[16], r[17], r[18] = min(lo, nav), max(hi, nav), gross, used_, lowcash
        peak = max(peak, nav)
        if ddcut > 0:
            if not cut and nav < peak * (1 - ddcut):
                cut = True
            elif cut and nav > peak * (1 - ddback):
                cut = False
    return out, log[:min(L, nlog)], L


class Desk:
    """一张交易台：行情＋信号备好，run() 给出每日账和订单流水。"""
    def __init__(self, sig=None, D=None):
        self.D, self.s = D or data(), sig or Sig()
        self.days = self.D["days"]
        rf = pd.to_numeric(pd.read_csv(ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
        self.rf = rf.reindex(self.days, method="ffill").shift().bfill() / 100 / 252
        self.gap = np.r_[0, np.diff(self.days.values).astype("timedelta64[D]").astype(float)]
        self.way = self.s.way()
        v = np.where(self.D["QQQ"]["v"] > 0, np.arange(390.0), np.nan)
        self.stale = ~(np.arange(390) - pd.DataFrame(v).ffill(axis=1).to_numpy() <= 5) & self.s.full[:, None]  # 最近一根 QQQ 行情早于 5 分钟前

    def run(self, way=None, w=None, trade="TQQQ", swing="QQQM", idle="SGOV", bills=True, intraday=True, size=None, nxt=None, at=DEC, start=START, end=END, money=None, lots=True,
            mult=1.5, cap=1.9, loan=None, bp=None, fee=None, band=.1, delay=0, part=0.0, thr=0.0, edge=False, dd=(0.0, 0.0, 1.0), log=False):
        c = CFG["costs"]
        k = np.asarray((self.days >= start) & (self.days <= end))
        X = lambda s, f: self.D[s][f][k]
        bp = c["bp"] if bp is None else ({s: bp for s in c["bp"]} if np.isscalar(bp) else c["bp"] | bp)
        way = self.way if way is None else way
        times, marg = (3.0, 2.0) if trade == "TQQQ" else (1.0, 1.0)
        size, nxt = self.s.size if size is None else size, self.s.nxt if nxt is None else nxt
        z = 1.0 if intraday else 0.0
        money = float(money or CFG["initial_capital"])
        gap = self.gap[k].copy()
        gap[0] = 0
        go = np.nan_to_num(way[k]).astype(float) * z
        go[self.stale[k][:, np.asarray(at)]] = np.nan
        o, L, n = walk(money, self.s.full[k], go, np.asarray(at), size[k].astype(float) * z, nxt[k].astype(float) * z, (self.s.w if w is None else w)[k].astype(float),
                       X(trade, "o"), X(trade, "c"), X(trade, "v"), X(swing, "o"), X(swing, "c"), X(swing, "v"), X(idle, "o"), X(idle, "c"), X(idle, "v"), X(swing, "close"), X(idle, "close"), X(swing, "div"), X(idle, "div"),
                       gap, times, marg, bills, float(mult), float(cap), c["loan_rate"] if loan is None else loan, *(bp.get(z, 1.0) * 1e-4 for z in (trade, swing, idle)), c["sell_fee"] if fee is None else fee, float(band), lots, int(delay), float(part), float(thr), bool(edge), *map(float, dd), 400_000 if log else 1)
        T = pd.DataFrame(o, self.days[k], OUT)
        T["r"] = T.nav / T.nav.shift().fillna(money) - 1
        if not log:
            return T
        L = pd.DataFrame(L, columns=LOG)
        L["日期"] = self.days[k][L.天.astype(int)]
        L["代码"] = L.品种.map({0: trade, 1: swing, 2: idle})
        return T, L.drop(columns=["天", "品种"])


def stats(r, rf=None, T=None, money=None):
    """统一指标。r：日收益。"""
    x = r - (rf.reindex(r.index) if rf is not None else 0)
    e = (1 + r).cumprod()
    dd = 1 - e / e.cummax().clip(lower=1)
    a = e.iloc[-1] ** (252 / len(r)) - 1
    q = {"年化": a, "回撤": dd.max(), "夏普": x.mean() / x.std() * 252 ** .5, "卡玛": a / dd.max() if dd.max() else np.nan, "波动": r.std() * 252 ** .5}
    if T is not None:
        nav0 = T.nav.shift().fillna(money or CFG["initial_capital"])
        y = len(r) / 252
        t = T[["日内成交额", "波段成交额", "短债成交额"]].div(nav0, axis=0).sum() / y
        q |= {"换手": t.sum(), "日内换手": t.iloc[0], "成本年": (T.滑点 + T.规费).div(nav0).sum() / y}
    return q


if __name__ == "__main__":
    import time
    d = Desk()
    t = time.time()
    for k, o in {"B+": {}, "B": {"trade": "QQQ", "bills": False}, "只有波段": {"intraday": False, "bills": False}, "只有日内": {"w": np.zeros(d.s.n), "bills": False}}.items():
        for lots in (True, False):
            T = d.run(lots=lots, **o)
            print(k, "整股" if lots else "碎股", {a: round(b, 4) for a, b in stats(T.r, d.rf, T).items()}, "盘中回撤", round((1 - T.盘中最低 / T.盘中最高.cummax()).max(), 4), "最大等效倍", round(T.最大等效倍.max(), 2))
    print(round(time.time() - t, 1), "秒")
