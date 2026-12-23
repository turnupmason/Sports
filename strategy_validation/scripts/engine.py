"""审计用的独立引擎。和原回测的区别：
- 波段用 15:51 的真实分钟价定信号、下一分钟开盘成交（原回测用当天收盘价定信号又按同一收盘价成交）；
- 用 QQQ 真实价格和分红（原回测用纳指 100 指数，没有分红）；
- 日内按当天开盘价定股数，当天不再调（原回测每分钟按固定金额重配）；
- 一本现金账：借款按自然日计息，一份本金，合计不超 1.9 倍。
信号时刻 m 只用到第 m 分钟收盘，最早第 m+1 分钟开盘成交。"""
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
sys.path.insert(0, str(ROOT))
CFG = json.loads((HERE / "configs/config.json").read_text())
RES, CKPT = HERE / "results", HERE / "checkpoints"
SEED, COST = CFG["seed"], CFG["costs"]
START, END = CFG["period"]
SIX, ALL30, HALF = (0, 5, 10, 15, 20, 25), tuple(range(30)), (0,)
US = ROOT / "cache/us"


HALF_DAYS = pd.DatetimeIndex("2016-11-25 2017-07-03 2017-11-24 2018-07-03 2018-11-23 2018-12-24 2019-07-03 2019-11-29 2019-12-24 2020-11-27 2020-12-24 2021-11-26 2022-11-25 2023-07-03 2023-11-24 2024-07-03 2024-11-29 2024-12-24 2025-07-03 2025-11-28 2025-12-24 2026-11-27 2026-12-24".split())  # 交易所 13:00 收市


def naive(ix):
    return ix.normalize().tz_localize(None)


def load(symbol="QQQ"):
    """分钟行情排成 天×390。half：按交易所日历认的半天市（日内不做、波段不调、只估值，13:00 以后的盘后价丢掉）。
    停牌或没成交的分钟：信号看之前最近的价，成交等到之后第一个真实开盘价。"""
    d = pd.read_pickle(US / f"{symbol}.pkl")
    m = d.index.hour * 60 + d.index.minute - 570
    keep = (m >= 0) & (m < 390) & ~(naive(d.index).isin(HALF_DAYS) & (m >= 210))
    d, m = d[keep], m[keep]
    t = {k: pd.Series(d[k].to_numpy(), [d.index.normalize(), m]).unstack().reindex(columns=range(390)) for k in "ohlcv"}
    days = naive(t["c"].index)
    n = t["c"].notna().sum(axis=1).to_numpy()
    c = t["c"].ffill(axis=1).bfill(axis=1).to_numpy()
    o = t["o"].bfill(axis=1).to_numpy().copy()
    o[np.isnan(o)] = c[np.isnan(o)]
    prev = np.c_[c[:, :1], c[:, :-1]]
    h, l = (t[k].to_numpy().copy() for k in "hl")
    for x in (h, l):
        x[np.isnan(x)] = prev[np.isnan(x)]
    half = np.asarray(days.isin(HALF_DAYS))
    return {"o": o, "h": h, "l": l, "c": c, "v": t["v"].fillna(0).to_numpy(), "days": days, "bars": n, "half": half}


class Market:
    def __init__(self, raw=None, symbol="QQQ"):
        r = raw or load(symbol)
        self.__dict__.update(r)
        self.n = len(self.days)
        self.full = ~self.half  # 可以交易的日子，含熔断日：开盘时不可能预先知道要熔断
        full = self.full & (self.bars > 380)  # 和机器人一样，行情不全的日子不进历史平均
        self.vwap = np.cumsum((self.h + self.l + self.c) / 3 * self.v, 1) / np.maximum(np.cumsum(self.v, 1), 1)
        self.o0 = self.o[:, 0]
        raw = pd.read_csv(US / f"raw_{symbol}.csv", index_col=0, parse_dates=True).c.reindex(self.days).to_numpy() if symbol == "QQQ" else self.c[:, -1]
        self.close = np.where(np.isnan(raw), self.c[:, -1], raw)  # 官方收盘价
        fc = pd.Series(np.where(full, self.close, np.nan))
        self.before = fc.shift().ffill().to_numpy()  # 上一个完整交易日收盘，和机器人一致
        self.move = np.abs(self.c / self.o0[:, None] - 1)
        ix = np.flatnonzero(full)
        r_ = pd.Series(self.close[ix]).pct_change()
        self.ix, self.fret = ix, r_
        self._noise, self._vol = {}, {}

    def noise(self, n):
        if n not in self._noise:
            x = pd.DataFrame(self.move[self.ix]).rolling(n).mean().to_numpy()
            out = np.full((self.n, 390), np.nan, np.float32)
            at = np.searchsorted(self.ix, np.arange(self.n)) - 1  # 今天以前最近的完整交易日
            out[at >= 0] = x[at[at >= 0]]
            self._noise[n] = out
        return self._noise[n]

    def vol(self, n):
        if n not in self._vol:
            out = np.full(self.n, np.nan)
            at = np.searchsorted(self.ix, np.arange(self.n)) - 1
            out[at >= 0] = self.fret.rolling(n).std().to_numpy()[at[at >= 0]]
            self._vol[n] = out
        return self._vol[n]

    def state(self, cols, look=14, wide=1.0, vwap=True):
        """每天在 cols 这些分钟收盘时的方向：1 多，-1 空，0 空仓。"""
        f, b = self.o0[:, None], np.where(np.isnan(self.before), self.o0, self.before)[:, None]
        nz, c = self.noise(look)[:, cols] * wide, self.c[:, cols]
        top, low = np.maximum(f, b) * (1 + nz), np.minimum(f, b) * (1 - nz)
        if vwap:
            top, low = np.maximum(top, self.vwap[:, cols]), np.minimum(low, self.vwap[:, cols])
        with np.errstate(invalid="ignore"):
            s = np.where(c > top, 1.0, np.where(c < low, -1.0, 0.0))
        s[~self.full] = 0
        return s


def looks(phase, every=30, start=29, stop=384):
    return np.arange(start + phase, stop + 1, every)


@nb.njit(cache=True)
def legpnl(pos, fill, last, o0):
    """pos[天,次]、fill 同形状成交价、last 收盘前平仓价。返回 1 倍名义的毛利、成交额（倍）、卖出额。"""
    n, k = pos.shape
    g, t, s = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        p = 0.0
        for j in range(k):
            d = pos[i, j] - p
            if d != 0:
                g[i] -= d * fill[i, j]
                t[i] += abs(d) * fill[i, j]
                s[i] += max(-d, 0) * fill[i, j]
                p = pos[i, j]
        if p != 0:
            g[i] += p * last[i]
            t[i] += abs(p) * last[i]
            s[i] += max(p, 0) * last[i]
        g[i] /= o0[i]; t[i] /= o0[i]; s[i] /= o0[i]
    return g, t, s


def phase_leg(mk, phase=0, every=30, start=29, stop=384, delay=0, look=14, wide=1.0, vwap=True, exit_=389, trade=None):
    """一份日内：返回 (毛利, 成交额, 卖出额)，按 1 倍名义。trade：换一只基金成交（只用它的价）。"""
    at = looks(phase, every, start, stop)
    pos = mk.state(at, look, wide, vwap)
    x = trade or mk
    return legpnl(pos, x.o[:, np.minimum(at + 1 + delay, exit_)], x.o[:, exit_], x.o0)


def mean_leg(legs):
    return tuple(sum(x) / len(legs) for x in zip(*legs))


# ---------- 波段 ----------
@lru_cache(None)
def index_history():
    p = pd.read_csv(ROOT / "cache/long/NASDAQ100.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(p, errors="coerce").dropna()


class Swing:
    """c：每天收盘（含早年预热），live：当天 15:51 能看到的价。规则都是“昨天以前的收盘＋今天这个价”。"""
    def __init__(self, mk, when=380):
        q = pd.Series(mk.close, mk.days)
        old = index_history()[:str(mk.days[0] - pd.Timedelta(days=1))]
        old = old * q.iloc[0] / index_history().reindex([mk.days[0]], method="ffill").iloc[0]
        self.c = pd.concat([old, q])
        live = q.where(~mk.full, mk.c[:, when])
        self.live = pd.concat([old, live])
        self.days, self.k = mk.days, len(old)
        self.memo = {}

    def cut(self, w):
        return np.asarray(w, float)[self.k:]

    def ma(self, n):
        if ("ma", n) not in self.memo:
            self.memo["ma", n] = (self.c.rolling(n - 1).sum().shift().to_numpy() + self.live.to_numpy()) / n if n > 1 else self.live.to_numpy()
        return self.memo["ma", n]

    def ema(self, n):
        if ("ema", n) not in self.memo:
            e = self.c.ewm(span=n, adjust=False).mean().shift().to_numpy()
            self.memo["ema", n] = e + (self.live.to_numpy() - e) * 2 / (n + 1)
        return self.memo["ema", n]

    def rsi(self, n):
        if ("rsi", n) not in self.memo:
            d, a = self.c.diff(), 1 / n
            up, dn = (x.ewm(alpha=a, adjust=False).mean() for x in (d.clip(lower=0), (-d).clip(lower=0)))
            m = (self.live - self.c.shift()).to_numpy()
            u, w = up.shift().to_numpy() * (1 - a) + a * np.maximum(m, 0), dn.shift().to_numpy() * (1 - a) + a * np.maximum(-m, 0)
            self.memo["rsi", n] = (100 * u / (u + w), (100 * up / (up + dn)).to_numpy())
        return self.memo["rsi", n]

    def hold(self, enter, leave, enter_c, leave_c):
        """enter_c、leave_c 用真实收盘算出昨天的状态，今天再用 15:51 的价走一步。"""
        s = pd.Series(np.where(enter_c, 1.0, np.where(leave_c, 0.0, np.nan))).ffill().fillna(0).shift().fillna(0).to_numpy()
        return np.where(enter, 1.0, np.where(leave, 0.0, s))

    def oversold(self, n=2, x=10, m=5):
        live, full = self.rsi(n)
        with np.errstate(invalid="ignore"):
            return self.hold(live < x, self.live.to_numpy() > self.ma(m), full < x, (self.c > self.c.rolling(m).mean()).to_numpy())

    def drops(self, n=3, m=0):
        d, live = self.c.diff(), (self.live - self.c.shift()).to_numpy()
        fell = (d < 0).rolling(n).sum().eq(n).to_numpy()
        before = (d < 0).rolling(n - 1).sum().eq(n - 1).shift(fill_value=False).to_numpy() if n > 1 else np.ones(len(d), bool)
        out, out_c = (live > 0, (d > 0).to_numpy()) if m == 0 else (self.live.to_numpy() > self.ma(m), (self.c > self.c.rolling(m).mean()).to_numpy())
        return self.hold((live < 0) & before, out, fell, out_c)

    def macd(self, f=12, g=26):
        return (self.ema(f) > self.ema(g)) * 1.0

    def above(self, n=50):
        with np.errstate(invalid="ignore"):
            return (self.live.to_numpy() > self.ma(n)) * 1.0

    def vote(self, rsi=(2, 10, 5), drop=(3, 0), macd=(12, 26), ma=50):
        return self.cut((self.oversold(*rsi) + self.drops(*drop) + self.macd(*macd) + self.above(ma)) / 4)

    def configs(self):
        """67 组：每组是四条规则里某一条的一个参数。"""
        out = {f"RSI{n}<{x}，过{k}日线卖": ("超跌", self.cut(self.oversold(n, x, k))) for n in (2, 3) for x in (5, 10, 15, 20) for k in (3, 5, 7, 10)}
        out |= {f"连跌{n}天，{'涨一天' if k == 0 else f'过{k}日线'}卖": ("连跌", self.cut(self.drops(n, k))) for n in (2, 3, 4) for k in (0, 3, 5)}
        out |= {f"MACD {f}/{g}": ("MACD", self.cut(self.macd(f, g))) for f in (8, 10, 12, 15, 18) for g in (20, 26, 32, 40)}
        return out | {f"站上{n}日线": ("均线", self.cut(self.above(n))) for n in (30, 40, 50, 60, 70, 80)}

    def near(self):
        c = self.configs().values()
        return sum(np.mean([w for g, w in c if g == k], axis=0) for k in ("超跌", "连跌", "MACD", "均线")) / 4


# ---------- 一本账 ----------
@nb.njit(cache=True)
def account(money, w, g, t, s, size, full, o0, p_in, close, prev, div, gap, bill, on, swing, cap, loan, cash_rate, bp, fee, band, lot_i, lot_s, bills, times):
    """逐日过账。w：波段信号 0–1；g、t、s：日内 1 倍名义的毛利、成交额、卖出额；lot>0 时按整股取整（lot 是每股价）。
    返回列：净值、日内盈亏、波段盈亏、利息、成本、日内倍数、波段倍数（收盘后）、短债倍数、最大总倍数、成交额。"""
    n = len(w)
    out = np.zeros((n, 10))
    cash, hold, bil = money, 0.0, 0.0
    nav = money
    for i in range(n):
        start = nav
        ip = -min(cash, 0) * loan / 360 * gap[i] * -1.0 + max(cash, 0) * cash_rate / 252
        cash += ip
        cash += hold * div[i]
        sp = hold * (close[i] - prev[i] + div[i])
        by = bil * bill[i] * on[i]
        bil += by
        ip += by
        cost, pi, fit, turn = 0.0, 0.0, 0.0, 0.0
        gross = hold * o0[i] / nav if nav > 0 else 0.0
        if full[i] and on[i] and nav > 0:
            fit = min(size[i], max(cap - gross, 0.0))
            if lot_i > 0:
                fit = np.floor(nav * fit / lot_i / times + .5) * lot_i * times / nav
            pi = nav * fit * g[i]
            c1 = nav * fit * (t[i] * bp + s[i] * fee / times)
            cash += pi - c1
            cost += c1
            turn += fit * t[i]
            now = cash + hold * p_in[i] + bil
            want = min(w[i] * swing, cap) * now
            have = hold * p_in[i]
            if abs(want - have) > band * now:
                if lot_s > 0:
                    want = np.floor(want / lot_s) * lot_s
                d = want - have
                c2 = abs(d) * bp + max(-d, 0) * fee
                cash -= d + c2
                cost += c2
                turn += abs(d) / now
                hold += d / p_in[i]
                sp += d / p_in[i] * (close[i] - p_in[i])
            if bills:
                nxt = min(size[min(i + 1, n - 1)], 2.0)
                have = hold * p_in[i] / now
                b = max(min(.98 - have, cap - have - 2 * min(nxt, max(cap - have, 0)) / 3), 0) * now
                if abs(b - bil) > .05 * now or b == 0:
                    c3 = abs(b - bil) * 1e-4
                    cash -= b - bil + c3
                    cost += c3
                    bil = b
        nav = cash + hold * close[i] + bil
        out[i] = (nav, pi, sp, ip, cost, fit, hold * close[i] / nav if nav > 0 else 0, bil / nav if nav > 0 else 0, max(gross + fit, hold * close[i] / nav if nav > 0 else 0), turn)
        if abs((nav - start) - (pi + sp + ip - cost)) > 1e-6 * max(start, 1):
            out[i, 0] = np.nan
    return out


COLS = ["nav", "日内盈亏", "波段盈亏", "利息", "成本", "日内倍数", "波段倍数", "短债倍数", "最大总倍数", "成交额倍"]


class Book:
    """把行情、分红、利率准备好，run() 给出一条账户曲线。"""
    def __init__(self, mk=None):
        self.mk = mk = mk or market()
        self.sw = Swing(mk)
        paid = pd.read_csv(US / "div_QQQ.csv", index_col=0, parse_dates=True).rate.groupby(level=0).sum()
        self.div = paid.reindex(mk.days).fillna(0).to_numpy()  # 除息日每股分红
        b = pd.read_pickle(US / "day_BIL.pkl")["c"]
        b.index = naive(b.index)
        self.bill = b.pct_change().reindex(mk.days).fillna(0).to_numpy()
        self.prev = np.r_[mk.close[0], mk.close[:-1]]
        self.gap = np.r_[0, np.diff(mk.days.values).astype("timedelta64[D]").astype(float)]
        self.p_in = mk.o[:, 381]
        rf = pd.to_numeric(pd.read_csv(ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
        self.rf = rf.reindex(mk.days, method="ffill").shift().bfill() / 100 / 252
        self.ok = (mk.days >= START) & (mk.days <= END)

    def run(self, leg, w, swing=1.5, cap=1.9, risk=.02, vol=14, most=2.0, bp=None, money=1e4, integer=False, bills=False, loan=None, cash=None, band=.1, on=None, fee=None, size=None, table=False):
        mk = self.mk
        if size is None:
            size = np.nan_to_num(np.minimum(risk / mk.vol(vol), most))
        on = np.ones(mk.n) if on is None else on
        k = self.ok
        bp = COST["trade_bp_per_side"] if bp is None else bp
        out = account(float(money), w[k].astype(float), *(np.nan_to_num(x[k]).astype(float) for x in leg), size[k].astype(float), mk.full[k], mk.o0[k], self.p_in[k], mk.close[k], self.prev[k], self.div[k], np.r_[0.0, self.gap[k][1:]], self.bill[k], on[k] if len(on) == mk.n else on, float(swing), float(cap),
                      COST["loan_rate"] if loan is None else loan, COST["cash_rate"] if cash is None else cash, bp * 1e-4, COST["sell_fee"] if fee is None else fee, float(band), (52.6 if bills else 672.5) if integer else 0.0, 276.9 if integer else 0.0, bills, 3.0 if bills else 1.0)
        nav = pd.Series(out[:, 0], mk.days[k])
        r = nav.pct_change()
        r.iloc[0] = nav.iloc[0] / money - 1
        return (r, pd.DataFrame(out, mk.days[k], COLS)) if table else r


@lru_cache(None)
def market(symbol="QQQ"):
    f = CKPT / f"market_{symbol}.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(load(symbol)))
    return Market(pickle.loads(f.read_bytes()), symbol)


def versions(book=None):
    """{版本: (日内份, 波段信号, 其他设置)}"""
    b = book or Book()
    legs = {p: phase_leg(b.mk, p) for p in ALL30}
    own, near = b.sw.vote(), b.sw.near()
    tq = market("TQQQ")
    at = tq.days.get_indexer(b.mk.days)
    good = (at >= 0) & (tq.bars[at] > 200) & b.mk.full
    live = []
    for p in SIX:
        a = looks(p)
        pos = np.zeros((b.mk.n, len(a)))
        pos[good] = b.mk.state(a)[good]
        x = legpnl(pos[good], tq.o[at[good]][:, a + 1], tq.o[at[good]][:, 389], tq.o0[at[good]])
        mix = [y.copy() for y in legs[p]]
        mix[0][good] = x[0] / 3
        mix[1][good], mix[2][good] = x[1], x[2]
        live.append(tuple(mix))
    return {"A": (legs[0], own, {}), "B": (mean_leg([legs[p] for p in SIX]), own, {}), "C": (mean_leg(list(legs.values())), near, {}), "B+": (mean_leg(live), own, {"bills": True})}, legs


def save(obj, where, name):
    f = RES / where / name
    if isinstance(obj, (dict, list)):
        f.with_suffix(".json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    elif len(obj) > 20000:
        (obj.to_frame() if isinstance(obj, pd.Series) else obj).to_parquet(f.with_suffix(".parquet"))
    else:
        obj.to_csv(f.with_suffix(".csv"), encoding="utf-8-sig")


if __name__ == "__main__":
    import time
    t = time.time()
    b = Book()
    v, legs = versions(b)
    print("准备", round(time.time() - t, 1), "天数", b.mk.n, "半天市", b.mk.half.sum(), "分红次数", (b.div > 0).sum())
    for k, (leg, w, o) in v.items():
        for integer in (False, True):
            r, T = b.run(leg, w, integer=integer, table=True, **o)
            e = (1 + r).cumprod()
            print(k, "整股" if integer else "碎股", f"年化 {e.iloc[-1] ** (252 / len(r)) - 1:.2%} 回撤 {(1 - e / e.cummax()).max():.2%} 夏普 {(r - b.rf[r.index]).mean() / r.std() * 252 ** .5:.2f}", ((1 + r).groupby(r.index.year).prod() - 1).round(3).to_dict(), "空账", T.nav.isna().sum())
