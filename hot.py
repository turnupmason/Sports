"""当天热门股的日内策略：论文的 5 分钟开盘突破，加两本书（Warrior Trading 入门指南、BearBull Traders 策略手册）里能写成程序的形态。
股票池含退市股。每只每天每个形态最多做一次，15:59 前全平。做空把价格取负数，用同一套规则。
同一分钟里先算止损，再算止盈（往坏处算）。滑点每边取 1 美分和万分之五里大的，佣金每股 0.0035 美元。
python hot.py           2016–2021
python hot.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd
from numba import njit

import fx

FOLDER = fx.CACHE / "us"
SEALED = pd.Timestamp("2022-01-01")
RISK, SLOTS, LEVER = 0.002, 20, 4.0  # 每笔最多亏本金 0.2%，同时最多 20 笔，总仓位最多 4 倍
FEE = 0.0035
END = 388


@njit(cache=True)
def leave(o, h, l, c, m, entry, stop, first, last, slip, inside, limit):
    """m 分钟以 entry 进场后怎么走。先在 first 平一半，止损挪到成本；剩下的到 last 或收盘。inside：进场在这一分钟中间，止盈下一分钟才算。返回平均离场价。"""
    half, got = False, 0.0
    for i in range(m, min(END, limit) + 1):
        if l[i] <= stop:
            out = (stop if i == m and inside else min(stop, o[i])) - slip
            return (got + out) / 2 if half else out
        if i == m and inside:
            continue
        if not half and h[i] > first:
            half, got, stop = True, max(first, o[i]), entry
        if half and h[i] > last:
            return (got + max(last, o[i])) / 2
    out = c[min(END, limit)] - slip
    return (got + out) / 2 if half else out


@njit(cache=True)
def ema(c, n):
    out, a = np.empty(len(c)), 2 / (n + 1)
    out[0] = c[0]
    for i in range(1, len(c)):
        out[i] = out[i - 1] + a * (c[i] - out[i - 1])
    return out


@njit(cache=True)
def signal(kind, o, h, l, c, v, w, atr, pc, top, fast, slow, mid):
    """返回 (哪一分钟, 进场价, 止损, 第一目标, 第二目标, 是否突破单, 最晚离场)；-1 表示没有机会。top：盘前最高价。都是做多的写法。"""
    far = 1e18
    none = (-1, 0.0, 0.0, 0.0, 0.0, True, END)
    if kind <= 5:  # 开盘突破：0 5 分钟止损 10% ATR（论文）；1 15 分钟；2 30 分钟；3 5 分钟止损在另一头；4 5 分钟止损在均价线，2 倍、4 倍风险止盈；5 5 分钟止损 10% ATR，2 倍、10 倍止盈
        k = (5, 15, 30, 5, 5, 5)[kind]
        if c[k - 1] <= o[0]:
            return none
        level = h[:k].max()
        for m in range(k, END):
            if h[m] >= level:
                p = max(level, o[m])
                stop = p - 0.1 * atr if kind in (0, 1, 2, 5) else l[:k].min() if kind == 3 else min(w[m - 1], p - 0.05 * atr)
                r = p - stop
                if kind < 4:
                    return m, p, stop, far, far, True, END
                return m, p, stop, p + 2 * r, p + (4 if kind == 4 else 10) * r, True, END
        return none
    if kind == 6:  # Warrior：突破盘前最高
        for m in range(1, 120):
            if h[m] >= top and o[0] < top:
                p = max(top, o[m])
                r = max(p - l[max(m - 5, 0):m].min(), 0.05 * atr)
                return m, p, p - r, p + 2 * r, p + 4 * r, True, END
        return none
    peak, base = 0, 0  # 到上一分钟为止的当天最高、最高之前的最低
    for m in range(1, 360):
        if h[m - 1] > h[peak]:
            peak = m - 1
        low = l[:peak + 1].min()
        rise = h[peak] - low
        if kind == 7 and 5 <= m < 120 and 2 <= m - 1 - peak <= 8 and rise > 0.3 * atr:  # 牛旗：缩量小回调后突破前一根的高点
            back = l[peak + 1:m].min()
            if h[peak] - back < 0.5 * rise and v[peak + 1:m].mean() < 0.7 * v[max(peak - 4, 0):peak + 1].mean() and h[m] > h[m - 1] and h[m - 1] < h[peak]:
                p = max(h[m - 1], o[m])
                r = max(p - back, 0.05 * atr)
                return m, p, p - r, p + 2 * r, p + 4 * r, True, END
        if kind == 8 and m >= 10 and m - 1 - peak >= 5 and rise > 0.3 * atr:  # ABCD：回调四到七成后创新高
            back = l[peak + 1:m].min()
            if 0.4 * rise <= h[peak] - back <= 0.7 * rise and h[m] > h[peak]:
                p = max(h[peak], o[m])
                r = max(p - l[max(m - 5, 0):m].min(), 0.05 * atr)
                return m, p, p - r, p + 2 * r, p + 4 * r, True, END
        if kind == 9 and 10 <= m < 90 and c[m - 1] > w[m - 1] and c[m] > c[m - 1] and c[m] > w[m]:  # 闪电：上穿均价线、缩回、再上穿
            a = m - 1
            if c[a - 1] <= w[a - 1]:
                before = [i for i in range(max(a - 20, 1), a - 1) if c[i] > w[i]]
                if len(before) >= 1 and c[max(before[0] - 1, 0)] <= w[max(before[0] - 1, 0)]:
                    p, turn = o[m + 1], l[before[-1]:m + 1].min()
                    r = p - turn
                    if r > 0.05 * atr:
                        return m + 1, p, p - r, max(h[before[0]:a].max(), p + r), p + 3 * r, False, END
        if kind in (10, 11) and m >= 30 and m % 5 == 0:  # 5 分钟图
            bars = m // 5
            C, O = np.array([c[5 * i + 4] for i in range(bars)]), np.array([o[5 * i] for i in range(bars)])
            n5 = l[m - 5:m].min()
            if kind == 10:  # 反转：连续 5 根以上阴线、RSI 低于 10、当天新低，反弹过前一分钟高点就买
                run = 0
                while run < bars and C[bars - 1 - run] < O[bars - 1 - run]:
                    run += 1
                d = np.diff(C)[-14:]
                down = -d[d < 0].sum()
                rsi = 100 * d[d > 0].sum() / (np.abs(d).sum() + 1e-9)
                fire = run >= 5 and rsi < 10 and n5 <= l[:m].min()
            else:  # 离 5 分钟 9 均线太远，往回做
                fire = C[-1] < ema(C, 9)[-1] - 0.5 * atr and n5 <= l[:m].min()
            if fire:
                for j in range(m, min(m + 5, END)):
                    if h[j] > h[j - 1]:
                        p = max(h[j - 1], o[j])
                        r = max(p - l[m - 5:j].min(), 0.05 * atr)
                        goal = max(ema(C, 9)[-1], p + r)
                        return j, p, p - r, goal, goal if kind == 11 else max(goal, p + 3 * r), True, END
        if kind == 12 and 60 <= m < 270 and slow[m] < c[m] and slow[m - 1] >= c[m - 1]:  # 山口：双底以后上穿 50 均线
            one = int(np.argmin(l[:m - 5]))
            if m - one > 15 and c[one] < w[one] - 0.3 * atr:
                two = one + 8 + int(np.argmin(l[one + 8:m]))
                bounce = h[one:two + 1].max() - l[one]
                if two < m and l[two] > l[one] and l[two] - l[one] < 0.3 * bounce and bounce > 0.2 * atr:
                    p = o[m + 1]
                    r = p - l[one]
                    return m + 1, p, l[one], max(w[m], p + r), p + 2 * r, False, END
        if kind == 13 and m >= 150 and fast[m] > slow[m] and fast[m - 1] <= slow[m - 1] and mid[m] > slow[m] - 0.02 * atr:  # 下午均线反转，至少 3 倍风险
            p = o[m + 1]
            r = max(p - l[m - 30:m + 1].min(), 0.05 * atr)
            return m + 1, p, p - r, p + 3 * r, p + 3 * r, False, END
        if kind == 14 and 10 <= m < 120 and 100 <= abs(c[0]) <= 400:  # 整数关口：当天最高贴着整数，回落 1 美元以上再突破
            whole = np.floor(h[peak] + 0.5)
            if abs(h[peak] - whole) <= 0.15 and h[peak] - l[peak:m].min() >= 1 and h[m] >= max(whole, h[peak]):
                p = max(whole, h[peak], o[m])
                return m, p, p - 0.51, p + 0.5, p + 1.0, True, m + 30
        if kind == 15 and 2 <= m <= 15 and o[0] > pc * (1.1 if pc > 0 else 0.9):  # 堕落天使：跳空一成以上，开盘回踩不过半，回头就跟
            back = l[:m].min()
            if 0.1 * (o[0] - pc) < o[0] - back < 0.5 * (o[0] - pc) and h[m] > h[m - 1] and c[m - 1] < o[0]:
                p = max(h[m - 1], o[m])
                r = max(p - back, 0.05 * atr)
                return m, p, p - r, p + 2 * r, p + 4 * r, True, END
    return none


NAMES = ["开盘突破5分（论文）", "开盘突破15分", "开盘突破30分", "开盘突破5分，止损在另一头", "开盘突破5分，止损在均价线", "开盘突破5分，2倍10倍止盈", "突破盘前最高", "牛旗", "ABCD",
         "闪电（均价线二次上穿）", "连阴加RSI反转", "离均线太远往回做", "山口（双顶双底）", "下午均线反转", "整数关口突破", "堕落天使（跳空回踩）"]


@njit(cache=True)
def play(kind, side, O, H, L, C, V, W, atr, pc, hi, lo, cents, pct, fee, late=False):
    """每行做一次。返回 (单位名义金额的净收益, 止损占价格的比例, 进场分钟)。side 为 -1 时价格取负。"""
    n = len(O)
    out = np.full((n, 3), np.nan)
    for i in range(n):
        if side > 0:
            o, h, l, c, w, last, top = O[i], H[i], L[i], C[i], W[i], pc[i], hi[i]
        else:
            o, h, l, c, w, last, top = -O[i], -L[i], -H[i], -C[i], -W[i], -pc[i], -lo[i]
        m, p, stop, first, second, inside, limit = signal(kind, o, h, l, c, V[i], w, atr[i], last, top, ema(c, 9), ema(c, 50), ema(c, 20))
        if m < 0:
            continue
        if late and inside:  # 慢一拍：突破以后下一分钟开盘才成交，止损止盈的价位不变
            m, p, inside = m + 1, o[m + 1], False
            if p <= stop:
                continue
        slip = max(cents, abs(p) * pct)
        entry = p + slip
        got = leave(o, h, l, c, m, entry, stop, first, second, slip, inside, limit)
        out[i, 0], out[i, 1], out[i, 2] = (got - entry - 2 * fee) / abs(p), max(entry - stop, 1e-4 * abs(p)) / abs(p), m
    return out


def load():
    z = np.load(FOLDER / "hot.npz")
    info = pd.read_parquet(FOLDER / "hot.parquet")
    O, H, L, C, V = (z[k].astype(np.float64) for k in "ohlcv")
    typical = (H + L + C) / 3
    total = np.cumsum(V, 1)
    W = np.where(total > 0, np.cumsum(typical * V, 1) / np.maximum(total, 1), C)
    return info, (O, H, L, C, V, W)


def daily(x, days):
    """每天的本金收益：每笔按止损距离定大小，最多 1/20 的总杠杆。"""
    size = np.minimum(RISK / x.risk, LEVER / SLOTS)
    return (size * x.net).groupby(x.t).sum().reindex(days, fill_value=0.0)


def run(first, last, cents=0.01, pct=5e-4, fee=FEE, kinds=range(len(NAMES)), late=False):
    info, bars = load()
    keep = ((info.t >= first) & (info.t < last)).to_numpy()
    info, bars = info[keep].reset_index(drop=True), [b[keep] for b in bars]
    days, rows, trades = pd.DatetimeIndex(sorted(info.t.unique())), {}, {}
    for k in kinds:
        for side in (1, -1):
            r = play(k, side, *bars, *(info[c].to_numpy(np.float64) for c in ("atr", "pc", "hi", "lo")), cents, pct, fee, late)
            x = info.assign(net=r[:, 0], risk=r[:, 1], m=r[:, 2]).dropna(subset=["net"])
            for pool, ok in (("热门", x.hot), ("跳空", x.jump & (np.sign(x.gap) == side)), ("跳空反着", x.jump & (np.sign(x.gap) == -side))):
                y = x[ok]
                if len(y) < 100:
                    continue
                name = f"{NAMES[k]} {'多' if side > 0 else '空'} {pool}"
                trades[name], rows[name] = y, daily(y, days)
    return rows, trades


def show(rows, trades):
    out = {}
    for k, x in rows.items():
        s = x.mean() / x.std() * 252 ** 0.5 if x.std() > 0 else 0
        y, half = trades[k], len(x) // 2
        out[k] = {"夏普": s, "t": s * (len(x) / 252) ** 0.5, "年化": x.mean() * 252, "前半": x[:half].mean() * 252, "后半": x[half:].mean() * 252, "每笔R": (y.net / y.risk).mean(), "每笔%": 100 * y.net.mean(),
                  "胜率": (y.net > 0).mean(), "笔数": len(y)}
    return pd.DataFrame(out).T.sort_values("夏普", ascending=False).round(3)


if __name__ == "__main__":
    rows, trades = run(pd.Timestamp("2016-01-01"), SEALED)
    t = show(rows, trades)
    print(f"{len(t)} 条，2016–2021，净赚的 {(t.夏普 > 0).sum()} 条")
    print(t.head(30).to_string())
    if "--final" in sys.argv:
        good = list(t.index[(t.t > 3) & (t.前半 > 0) & (t.后半 > 0)])
        rows, trades = run(SEALED, pd.Timestamp("2027-01-01"))
        print("\n2022 年以后\n" + show(rows, trades).loc[good].to_string())
