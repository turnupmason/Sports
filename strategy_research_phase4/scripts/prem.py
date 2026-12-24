"""预注册里的 11 条主规则，各给出一条扣成本后的日超额收益（按满仓名义金额）。规则和成本逐条照 预注册.md，不在这里调。"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C, P4 = ROOT / "cache", ROOT / "cache/us/p4"
BP = dict(SPY=1, IEF=1, TLT=1, GLD=1, SLV=3, USO=3, USMV=3, QUAL=3, MTUM=3, VLUE=3, FXE=3, FXY=3, FXB=3, FXA=3, DBA=8, CORN=8, WEAT=8, SOYB=8, CPER=8, DBB=8, UNG=8, USL=15, UNL=15, IWM=1, QQQ=1)
GOODS = {"SLV", "USO", "UNG", "USL", "UNL", "DBA", "CORN", "WEAT", "SOYB", "CPER", "DBB"}  # 做空付 3%
SEG = {  # 类: (挑选段, 封存段, 更早的旁证段)
    "A 月末国债": (("1990", "2018"), ("2019", "2026"), ("1962", "1989")), "B 跟养老金再平衡反着站": (("1997", "2023"), ("2024", "2026"), ("1963", "1996")),
    "C 国债拍卖": (("2009", "2018"), ("2019", "2026"), None), "D 分红月": (("2017", "2021"), ("2022", "2026"), None), "E 财报前后": (("2017", "2021"), ("2022", "2026"), None),
    "F 杠杆基金尾盘": (("2022-08", "2024"), ("2025", "2026"), None), "G 商品远近月": (("2016", "2021"), ("2022", "2026"), None), "H 多品种顺势": (("2017", "2021"), ("2022", "2026"), None),
    "K 因子对冲": (("2016", "2021"), ("2022", "2026"), None), "Q 国债利差加顺势": (("1963", "2001"), ("2002", "2026"), None), "S 分拆新公司": (("2016", "2021"), ("2022", "2026"), None)}


def fred(name):
    x = [pd.to_numeric(pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna() for p in (C / f"long/{name}.csv", C / f"fred/{name}.csv") if p.exists()]
    return max(x, key=len)


@lru_cache(None)
def etf():
    """各基金含分红收盘价。"""
    t = pd.read_parquet(P4 / "etf_all.parquet")
    return t.assign(d=t.t.dt.tz_localize(None).dt.normalize()).pivot(index="d", columns="s", values="c")


@lru_cache(None)
def base():
    """日期、国库券、股票超额、10 年国债超额。2016 年起换成 SPY、IEF 真实收益。"""
    f = pd.read_csv(C / "french/F-F_Research_Data_Factors_daily.csv", skiprows=5, index_col=0, names=["m", "smb", "hml", "rf"], dtype=str)
    f = f[f.index.str.strip().str.fullmatch(r"\d{8}")].astype(float)
    f.index = pd.to_datetime(f.index.str.strip())
    p = etf()
    days = f.index[(f.index >= "1962-01-02") & (f.index < "2016-01-04")].append(p.index[p.SPY.notna()])
    y3, y = fred("DGS3MO"), fred("DGS10").reindex(days, method="ffill") / 100
    rf = f.rf.reindex(days) / 100
    rf = rf.fillna(y3.reindex(days, method="ffill").shift() / 100 / 252)
    c, n = y.shift() / 2, 20
    v = 1 / (1 + y / 2)
    bond = c * (1 - v ** n) / (y / 2) + v ** n - 1 + y.shift() * pd.Series(days, days).diff().dt.days / 365  # 昨天平价发行的 10 年债，按今天的收益率重估
    stock = (f.m / 100).reindex(days)
    r = p.pct_change(fill_method=None)
    real = days >= "2016-01-05"
    stock[real] = (r.SPY.reindex(days) - rf)[real]
    b = bond - rf
    b[real] = (r.IEF.reindex(days) - rf)[real]
    return pd.DataFrame({"rf": rf, "stock": stock, "bond": b, "synth": bond - rf, "y10": y, "y3": (y3.reindex(days, method="ffill") / 100).fillna(rf.rolling(21).mean() * 252)}).iloc[1:]  # 1981 年以前没有 3 个月期，用法马法兰西的一个月国库券


def left(ix):
    """离月末还有几个交易日，最后一天是 1。"""
    # shortcut: 最后一个月没走完（2026-12-22），按 12-31 前还有 6 个交易日补（12-23、24、28、29、30、31）
    k = pd.Series(1, ix).groupby([ix.year, ix.month]).cumsum()
    n = k.groupby([ix.year, ix.month]).transform("max")
    n[(ix.year == ix[-1].year) & (ix.month == ix[-1].month)] += 6
    return n - k + 1


def charge(w, bp, ix=None):
    """换手成本。w：收盘定的仓位，第二天生效。"""
    b = np.where(w.index < "1990", np.maximum(bp, 3), bp) if np.isscalar(bp) else bp
    return w.diff().abs().fillna(w.abs()) * b * 1e-4


def A(k=5, sym="bond"):
    d = base()
    held = (left(d.index) <= k) * 1.0  # 这天的收益拿不拿
    w = held.shift(-1).fillna(0)
    return held * d[sym] - charge(w, 1)


def drift(d, band):
    """带宽 band 的 60/40：返回每天收盘、归位前的股票偏离。band=None：每月末归位。"""
    s, b, m = (1 + d.stock + d.rf).to_numpy(), (1 + d.bond + d.rf).to_numpy(), left(d.index).to_numpy()
    out, w = np.zeros(len(d)), .6
    for i in range(len(d)):
        w = w * s[i] / (w * s[i] + (1 - w) * b[i])
        out[i] = w - .6
        if (m[i] == 1) if band is None else abs(w - .6) > band:
            w = .6
    return pd.Series(out, d.index)


def B(which="both", lag=0):
    d = base()
    pos = lambda s, on=1: -(s / s.rolling(252).std()).clip(-1, 1).fillna(0) * on
    thr = pos(pd.concat([drift(d, x) for x in (0, .005, .01, .015, .02, .025)], axis=1).mean(axis=1))
    k = left(d.index)
    cal = pos(drift(d, None), ((k <= 6) & (k >= 2)) * 1.0)
    w = {"both": (thr + cal) / 2, "thr": thr, "cal": cal}[which].shift(lag).fillna(0)
    return w.shift().fillna(0) * (d.stock - d.bond) - charge(w, 2)


def auctions(ix):
    """每月第二个星期三；休市就用前一个交易日。返回在 ix 里的位置。"""
    w = [pd.Timestamp(y, m, 1) + pd.Timedelta(days=(2 - pd.Timestamp(y, m, 1).weekday()) % 7 + 7) for y in range(ix[0].year, ix[-1].year + 1) for m in range(1, 13)]
    return [ix.searchsorted(x, "right") - 1 for x in w if ix[0] < x <= ix[-1]]


def C_(sym="bond"):
    d = base()
    held = np.zeros(len(d))
    for i in auctions(d.index):
        held[max(i - 4, 0):i + 1] = -1
        held[i + 1:i + 6] = 1
    held = pd.Series(held, d.index)
    return held * d[sym] - charge(held.shift(-1).fillna(0), 1) - (held < 0) * .01 / 252


def book(w, lag=0):
    """w：日期×基金的目标仓位（收盘定）。返回扣成本、借券费后的超额收益。"""
    p, rf = etf().reindex(w.index), base().rf.reindex(w.index)
    r = p[w.columns].pct_change(fill_method=None).sub(rf, axis=0)
    w = w.shift(lag).fillna(0)
    cost = (w.diff().abs().fillna(w.abs()) * pd.Series({s: BP[s] for s in w}) * 1e-4).sum(axis=1)
    fee = (w.clip(upper=0).abs() * pd.Series({s: .03 if s in GOODS else .01 for s in w}) / 252).sum(axis=1)
    return (w.shift() * r).sum(axis=1) - cost - fee.shift().fillna(0)


def weekly(w):
    """每周最后一个交易日才调。"""
    k = w.index.to_period("W")
    last = pd.Series(k, w.index).ne(pd.Series(k, w.index).shift(-1))
    return w[last.to_numpy()].reindex(w.index).ffill().fillna(0)


def G(which="UNL-UNG USL-USO", lag=0):
    p = etf()
    r = p.pct_change(fill_method=None)
    w = pd.DataFrame(0.0, p.index, ["UNL", "UNG", "USL", "USO"])
    for pair in which.split():
        a, b = pair.split("-")
        beta = r[a].rolling(60).cov(r[b]) / r[b].rolling(60).var()
        size = .1 / ((r[a] - beta.shift() * r[b]).rolling(60).std() * 252 ** .5)
        w[a] += size.clip(upper=2) / 2
        w[b] -= (size.clip(upper=2) * beta) / 2
    return book(weekly(w), lag)


TREND = "TLT IEF GLD SLV USO UNG DBA CORN WEAT SOYB CPER DBB FXE FXY FXB FXA".split()


def H(lag=0, short=True, names=TREND):
    p, rf = etf()[names], base().rf.reindex(etf().index).fillna(0)
    r = p.pct_change(fill_method=None)
    x = r.sub(rf, axis=0)
    sig = sum(np.sign(x.rolling(n).sum()) for n in (21, 63, 252)) / 3
    sig = sig if short else sig.clip(lower=0)
    w = sig * .1 / (r.rolling(60).std() * 252 ** .5) / len(names)
    raw = (w.shift() * x).sum(axis=1)
    k = (.1 / (raw.rolling(120, min_periods=60).std() * 252 ** .5)).clip(upper=6)
    return book(weekly(w.mul(k, axis=0)), lag)


def K(lag=0, names=("USMV", "QUAL", "MTUM", "VLUE")):
    p = etf()
    r = p.pct_change(fill_method=None)
    m = r[list(names)].mean(axis=1)
    w = pd.DataFrame(1 / len(names), p.index, list(names))
    w["SPY"] = -(m.rolling(60).cov(r.SPY) / r.SPY.rolling(60).var())
    return book(weekly(w.where(w.SPY.notna())), lag)


def Q(lag=0, which="both"):
    d = base()
    t, c = np.sign(d.bond.rolling(252).sum()), np.sign(d.y10 - d.y3)
    w = {"both": (t + c) / 2, "顺势": t, "利差": c}[which]
    w = w.where(left(d.index) == 1).ffill().fillna(0).shift(lag).fillna(0)
    return w.shift().fillna(0) * d.bond - charge(w, 1) - (w.shift() < 0) * w.shift().abs() * .01 / 252


# ---------- 统计 ----------
def nw(x, lags=21):
    """Newey-West t。"""
    e = (x - x.mean()).to_numpy()
    v = e @ e / len(e) + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / len(e) for k in range(1, lags + 1))
    return x.mean() / (max(v, 1e-30) / len(e)) ** .5


def boot(x, block=21, n=4000, seed=20261225):
    """整块重抽，均值为零时抽到这么大的双侧概率。"""
    rng = np.random.default_rng(seed)
    e = (x - x.mean()).to_numpy()
    k = int(np.ceil(len(e) / block))
    s = np.r_[0, np.cumsum(np.r_[e, e[:block]])]
    i = rng.integers(0, len(e), (n, k))
    m = (s[i + block] - s[i]).sum(1) / (k * block)
    return float((1 + (abs(m) >= abs(x.mean())).sum()) / (n + 1))


def line(x):
    """一段日超额收益的年化均值、夏普、t、p、回撤。空仓日也算在内。"""
    from scipy.stats import norm
    x = x.dropna()
    t = nw(x)
    e = x.cumsum()
    return {"年化超额": x.mean() * 252, "波动": x.std() * 252 ** .5, "夏普": x.mean() / x.std() * 252 ** .5, "t": t, "p": max(2 * norm.sf(abs(t)), boot(x)), "回撤": (e.cummax().clip(lower=0) - e).max(), "天数": len(x)}


if __name__ == "__main__":
    d = base()
    z = d["2016-02":]
    print("折算的 10 年债对 IEF：相关", round(z.synth.corr(z.bond), 3), "贝塔", round(z.synth.cov(z.bond) / z.synth.var(), 3), "年差", round((z.synth - z.bond).mean() * 252, 4))
    print(json.dumps({f"{a}s": round(d.synth[str(a):str(a + 9)].mean() * 252, 4) for a in range(1962, 2026, 10)}))
    print(left(d.index).tail(3).to_dict(), d.index[0], d.index[-1], d.isna().sum().to_dict())
