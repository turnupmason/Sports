"""各种改法的信号。全部只用第 m 分钟收盘以前的数据。返回 天×71 次的目标方向。"""
import numba as nb
import numpy as np
import pandas as pd

from ev import DEC


class Feat:
    """每天每分钟当时就知道的特征。"""
    def __init__(self, sig):
        mk = self.mk = sig.mk
        self.sig = sig
        c, o0 = mk.c, mk.o0[:, None]
        n = mk.n
        b = np.where(np.isnan(mk.before), mk.o0, mk.before)[:, None]
        self.b = b
        nz = mk.noise(14).astype(float)
        self.noise, self.hi, self.lo = nz, np.maximum(o0, b), np.minimum(o0, b)
        self.vol = mk.vol(14)[:, None]  # 昨天以前 14 天日波动
        side = np.sign(c - mk.vwap)
        s = pd.DataFrame(side).replace(0, np.nan).ffill(axis=1).fillna(0).to_numpy()
        self.cross = np.cumsum(np.c_[np.zeros(n), (s[:, 1:] * s[:, :-1] < 0)], 1)  # 已穿越均价线次数
        r = np.diff(np.log(np.c_[mk.o0, c]), axis=1)
        self.r = r
        path = np.cumsum(np.abs(r), 1)
        self.er = np.abs(np.log(c / o0)) / np.maximum(path, 1e-9)  # 当天到现在的趋势效率
        self.rv = np.sqrt(np.cumsum(r ** 2, 1) * 390 / np.arange(1, 391))  # 折成一天的已实现波动
        cv = np.cumsum(mk.v, 1)
        x = pd.DataFrame(cv[mk.ix]).rolling(14).mean().to_numpy()
        at = np.searchsorted(mk.ix, np.arange(n)) - 1
        base = np.where((at >= 0)[:, None], x[np.maximum(at, 0)], np.nan)
        self.rvol = cv / base


def tranche2(F, h=1.0, away=0.0, away_vol=0.0):
    """进场要超出突破线 away（比例）和 away_vol 个日波动；离场线是噪音线的 h 倍（h=None：只看均价线）。h=1、away=0 就是原版。
    按“一份半小时看一次”走：第 j 次判断属于第 j%6 份，持仓延续只在同一份里。"""
    mk = F.mk
    at = DEC
    c, vw, nz = mk.c[:, at], mk.vwap[:, at], F.noise[:, at]
    gap = away + away_vol * F.vol
    top, low = np.maximum(F.hi * (1 + nz), vw), np.minimum(F.lo * (1 - nz), vw)
    ex_t = vw if h is None else np.maximum(F.hi * (1 + nz * h), vw)
    ex_l = vw if h is None else np.minimum(F.lo * (1 - nz * h), vw)
    with np.errstate(invalid="ignore"):
        up, dn = (c > top) & (c > top * (1 + gap)), (c < low) & (c < low * (1 - gap))
        keep_u, keep_d = c > ex_t, c < ex_l
    s = np.zeros(c.shape)
    for j in range(c.shape[1]):
        p = s[:, j - 6] if j >= 6 else 0
        s[:, j] = np.where(up[:, j], 1, np.where(dn[:, j], -1, np.where((p == 1) & keep_u[:, j], 1, np.where((p == -1) & keep_d[:, j], -1, 0))))
    s[~mk.full] = 0
    return s


@nb.njit(cache=True)
def gate(s, open_ok, cool=0, most=99, nofast=0, oneway=False, lanes=6):
    """对原信号 s 加限制，按份走。open_ok[天,次]：这一刻许不许新开（已有的仓照原规则拿和走）。
    cool：离场后这一份停几次；most：一份一天最多进几次；nofast：离场后几次内不许反方向；oneway：一份一天只做一个方向。"""
    n, K = s.shape
    out = np.zeros((n, K))
    for i in range(n):
        for a in range(lanes):
            p, last, lastj, cnt, day = 0.0, 0.0, -999, 0, 0.0
            for j in range(a, K, lanes):
                x = s[i, j]
                if x != p:
                    if p != 0:
                        last, lastj = p, j
                    if x != 0:
                        w = (j - lastj) // lanes
                        ok = open_ok[i, j] and cnt < most and (lastj < 0 or w >= cool or cool == 0) and not (nofast > 0 and lastj >= 0 and x == -last and w < nofast) and not (oneway and day != 0 and x != day)
                        if ok:
                            cnt += 1
                            day = x if day == 0 else day
                        else:
                            x = 0.0
                    p = x
                out[i, j] = p
    return out


def confirm(s, k):
    """新开仓要连续 k 次（5 分钟一次）方向一致；离场照旧。"""
    ok = np.ones(s.shape, bool)
    for a in range(1, k):
        ok[:, a:] &= s[:, a:] == s[:, :-a]
        ok[:, :a] = False
    return ok


@nb.njit(cache=True)
def fade(c, vw, hi, lo, nz, allow, at, k, longonly):
    """均值回归：价在噪音区里、离均价线超过 k 个噪音宽就反着做；回到均价线、或走出噪音区、或 15:59 走。返回 天×次。"""
    n, K = c.shape[0], len(at)
    out = np.zeros((n, K))
    for i in range(n):
        p = 0.0
        for j in range(K):
            m = at[j]
            z = nz[i, m]
            if not z > 0:
                continue
            x, top, low = c[i, m], hi[i] * (1 + z), lo[i] * (1 - z)
            inside = x < top and x > low
            if p != 0 and (not inside or p * (x - vw[i, m]) >= 0):
                p = 0.0
            if p == 0 and inside and allow[i, j] and abs(x / vw[i, m] - 1) > k * z:
                p = -np.sign(x - vw[i, m])
                if longonly and p < 0:
                    p = 0.0
            out[i, j] = p
    return out
