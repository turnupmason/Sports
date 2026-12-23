"""第三阶段行情和信号：每只 ETF 整理成 天×390 的真实价（不复权），没成交的分钟开盘价留空（单子只能挂着等）。
信号逐行复用第一、二阶段冻结代码；普通 ETF 只做 configs/config.json 里写明的机械适配。"""
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "strategy_research_phase2/scripts"))
import ev  # noqa  冻结的第二阶段引擎：借信号代码和对照用
from ev import V1  # noqa

US, CK, RAW = ROOT / "cache/us", HERE / "checkpoints", HERE / "Raw_Results"
CFG = json.loads((HERE / "configs/config.json").read_text())
UNI = json.loads((HERE / "configs/universe.json").read_text())
GROUP = {s: g for g, ss in UNI["groups"].items() for s in ss}
SYMS, TECH, SEED = list(GROUP), UNI["tech"], CFG["seed"]
START, END = CFG["period"]
DEC = ev.DEC
PROXY = {"QQQM": ("QQQ", "2020-10-14"), "SGOV": ("BIL", "2020-05-29")}


@lru_cache(None)
def acts():
    return json.loads((US / "phase3_actions.json").read_text())


@lru_cache(None)
def cal():
    m = V1.market("QQQ")
    return m.days, m.half, m.bars


def factor(sym, days):
    """当天真实价 ÷ 拆股复权价。"""
    f = np.ones(len(days))
    for k in ("forward_splits", "reverse_splits", "forward_split", "reverse_split"):
        for a in acts().get(k, []):
            if a["symbol"] == sym:
                f[days < pd.Timestamp(a["ex_date"])] *= a["new_rate"] / a["old_rate"]
    return f


def dividends(sym, days):
    x = {(a["ex_date"], a["rate"] + 0.0, a["special"]) for a in acts()["cash_dividend"] if a["symbol"] == sym}
    s = pd.Series([r for _, r, _ in x], pd.to_datetime([d for d, _, _ in x]), dtype=float).groupby(level=0).sum()
    return s.reindex(days).fillna(0).to_numpy().copy()


def table(sym, raw=False):
    """→ dict(o 没成交为空, c 往前填, h, l, v, bars, close 官方收盘, div, f)。o、c、h、l 是拆股复权价，f 是换回真实价的倍数。"""
    days, half, _ = cal()
    d = pd.read_pickle(US / (f"rawmin_{sym}.pkl" if raw else f"{sym}.pkl"))
    m, day = d.index.hour * 60 + d.index.minute - 570, V1.naive(d.index)
    i = days.get_indexer(day)
    ok = np.asarray((m >= 0) & (m < 390) & (i >= 0) & ~(half[i] & (m >= 210)))
    t = {}
    for k in "ohlcv":
        t[k] = np.full((len(days), 390), np.nan)
        t[k][i[ok], m[ok]] = d[k].to_numpy(float)[ok]
    t["bars"] = (~np.isnan(t["c"])).sum(1)
    t["c"] = pd.Series(t["c"].ravel()).ffill().to_numpy().reshape(-1, 390)
    t["v"] = np.nan_to_num(t["v"])
    t["f"] = np.ones(len(days)) if raw and sym != "BIL" else factor(sym, days)
    close = pd.read_pickle(US / f"rawday_{sym}.pkl")["c"].reindex(days)
    c = t["c"][:, -1] * (1 if raw else t["f"])
    t["close"] = np.where(close.isna(), c, close)
    t["div"] = dividends(sym, days)
    t["first"] = int(np.flatnonzero(t["bars"] > 0)[0])
    return t


def price(sym):
    """引擎用：真实价 o、c、v、close、div、ratio（除权日股数乘几倍）。"""
    f = CK / f"px_{sym}.npz"
    if f.exists():
        return dict(np.load(f))
    days, _, _ = cal()
    if sym in PROXY:
        old, day = PROXY[sym]
        new, k0 = table(sym, True), int(days.get_loc(pd.Timestamp(day)))
        p = table(old, raw=old == "BIL")
        g = 1 / p["f"] if old == "BIL" else np.ones(len(days))  # BIL 并股前换成并股后的价
        k = new["close"][k0] / (p["close"][k0] * g[k0])
        z = {a: np.r_[p[a][:k0] * (g[:k0] * k)[:, None], new[a][k0:]] for a in "oc"}
        z["v"] = np.r_[p["v"][:k0], new["v"][k0:]]
        z["close"], z["div"] = np.r_[p["close"][:k0] * g[:k0] * k, new["close"][k0:]], np.r_[p["div"][:k0] * g[:k0] * k, new["div"][k0:]]
        # 当天第一笔之前的估值价：上一天最后的价
        z["c"] = pd.Series(np.where(np.isnan(z["c"]), np.nan, z["c"]).ravel()).ffill().to_numpy().reshape(-1, 390)
        z["ratio"] = np.ones(len(days))
    else:
        t = table(sym)
        z = {a: t[a] * t["f"][:, None] for a in "oc"} | {"v": t["v"] / t["f"][:, None], "close": t["close"], "div": t["div"], "ratio": np.r_[1, t["f"][:-1] / t["f"][1:]]}
    CK.mkdir(exist_ok=True)
    np.savez(f, **z)
    return z


class Swing(V1.Swing):
    """波段规则一字不改；普通 ETF 没有 2016 年前的指数可接，从自己第一天算起。"""
    def __init__(self, mk, when=380):
        q = pd.Series(mk.close, mk.days)
        self.c, self.live = q, q.where(~mk.full, mk.c[:, when])
        self.days, self.k, self.memo = mk.days, 0, {}


class Sig(ev.Sig):
    def __init__(self, sym, tab=None):
        days, half, qbars = cal()
        t = tab or table(sym)
        a = t["first"]
        o = pd.DataFrame(t["o"]).bfill(axis=1).to_numpy().copy()
        o[np.isnan(o)] = t["c"][np.isnan(o)]
        prev = np.c_[t["c"][:, :1], t["c"][:, :-1]]
        h, l = (np.where(np.isnan(t[k]), prev, t[k]) for k in "hl")
        first10 = ~np.isnan(t["o"][:, :10]).all(1)
        bars = np.where((qbars > 380) & first10, 390, 0)  # 机械适配：QQQ 当天完整且自己开盘 10 分钟内有成交
        r = {k: v[a:] for k, v in {"o": o, "h": h, "l": l, "c": t["c"], "v": t["v"], "days": days, "bars": bars, "half": half}.items()}
        self.mk = mk = V1.Market(r, sym)
        day = V1.Market(r, sym)
        day.close = (t["close"] / t["f"])[a:]
        self.sw = Swing(day, ev.SW)
        self.days, self.n, self.full, self.a = mk.days, mk.n, mk.full, a
        self.size = np.nan_to_num(np.minimum(.02 / mk.vol(14), 2.0))
        last, at, nxt = mk.close[mk.ix], np.searchsorted(mk.ix, np.arange(mk.n)), np.full(mk.n, np.nan)
        for i in range(mk.n):
            if at[i] >= 14:
                p = np.r_[last[at[i] - 14:at[i]], mk.c[i, ev.SW]]
                nxt[i] = np.std(p[1:] / p[:-1] - 1, ddof=1)
        self.nxt = np.nan_to_num(np.minimum(.02 / nxt, 2.0))
        v = np.where(~np.isnan(t["o"][a:]), np.arange(390.0), np.nan)
        self.stale = ~(np.arange(390) - pd.DataFrame(v).ffill(axis=1).to_numpy() <= 5) & self.full[:, None]


def signals(sym):
    """→ dict：base 每个判断时刻的方向，size、nxt、规则四列、stale、o0。都对齐到 QQQ 交易日历。"""
    f = CK / f"sig_{sym}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    days, half, _ = cal()
    n = len(days)
    if sym == "QQQ":
        s = ev.Sig()
        v = np.where(ev.data()["QQQ"]["v"] > 0, np.arange(390.0), np.nan)
        stale, a = ~(np.arange(390) - pd.DataFrame(v).ffill(axis=1).to_numpy() <= 5) & s.full[:, None], 0
        cut = s.sw.cut
    else:
        s = Sig(sym)
        stale, a, cut = s.stale, s.a, s.sw.cut
    pad = lambda x: np.concatenate([np.zeros((a,) + x.shape[1:]), x])
    out = {"base": pad(s.tranche()), "size": pad(s.size), "nxt": pad(s.nxt), "stale": pad(stale[:, DEC] * 1.0) > 0, "stale380": pad(stale[:, 380] * 1.0) > 0, "first": a,
           "rules": pad(np.stack([cut(s.sw.oversold()), cut(s.sw.drops()), cut(s.sw.macd()), cut(s.sw.above())], 1))}
    f.write_bytes(pickle.dumps(out, 4))
    return out


def way(base, every=6):
    c = np.cumsum(np.c_[np.zeros(len(base)), base], 1)
    j = np.arange(1, base.shape[1] + 1)
    return (c[:, j] - c[:, np.maximum(j - every, 0)]) / every


@lru_cache(None)
def riskfree():
    days = cal()[0]
    rf = pd.to_numeric(pd.read_csv(ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
    return rf.reindex(days, method="ffill").shift().bfill() / 100 / 252


def start_of(sym):
    """这只 ETF 从哪天起能公平比较。"""
    if sym == "QQQ":
        return START
    a = signals(sym)["first"]
    days = cal()[0]
    return max(CFG["cross_start"], str(days[a + 60].date()))
