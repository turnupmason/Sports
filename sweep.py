"""指标大网：所有常见技术指标、K 线形态、日历规律 × 参数 × 顺势逆势 × 只多只空多空 × 5 分钟到日线。
收线定信号，下一根开盘成交（日线按当天收盘成交），分钟级每天收盘前全平。每边成本 0.5bp，日线 1bp，日线算的是扣掉跟着大盘涨跌以后的部分。
试几千条，纯运气也会冒出好看的，所以：2016–2021 里 t 超过 3 且前后两半都赚才算过关，2022 年以后只开一次。
python sweep.py QQQ 5       某个品种某个周期；日线写 1d
python sweep.py --all       全部跑一遍并存盘
python sweep.py --report    2016–2021 的结果；加 --final 再看 2022 年以后"""
import sys

import numpy as np
import pandas as pd
from numba import njit

import day
import fx

FOLDER = fx.CACHE / "sweep"
SEALED = pd.Timestamp("2022-01-01")
DAILY = "SPY QQQ IWM DIA EFA EEM TLT IEF HYG GLD SLV USO UNG XLE XLF XLK XLV XLU XLP XLI XLB XLY SMH VNQ UUP FXE FXY BTC/USD ETH/USD".split()


@njit(cache=True)
def sar(h, l, step=0.02, top=0.2):
    out, up, ep, af, s = np.ones(len(h)), True, h[0], step, l[0]
    for i in range(1, len(h)):
        s += af * (ep - s)
        if up and l[i] < s or not up and h[i] > s:
            up, s, ep, af = not up, ep, (l[i] if up else h[i]), step
        elif up and h[i] > ep or not up and l[i] < ep:
            ep, af = (h[i] if up else l[i]), min(af + step, top)
        out[i] = 1 if up else -1
    return out


@njit(cache=True)
def supertrend(c, mid, r):
    out, up, dn, way = np.ones(len(c)), mid[0] - r[0], mid[0] + r[0], 1
    for i in range(1, len(c)):
        a, b = mid[i] - r[i], mid[i] + r[i]
        up = max(a, up) if c[i - 1] > up else a
        dn = min(b, dn) if c[i - 1] < dn else b
        way = 1 if way < 0 and c[i] > dn else -1 if way > 0 and c[i] < up else way
        out[i] = way
    return out


@njit(cache=True)
def kama(c, n):
    out = c.copy()
    for i in range(n, len(c)):
        noise = 0.0
        for j in range(i - n + 1, i + 1):
            noise += abs(c[j] - c[j - 1])
        k = (abs(c[i] - c[i - n]) / noise if noise else 0) * (2 / 3 - 2 / 31) + 2 / 31
        out[i] = out[i - 1] + k * k * (c[i] - out[i - 1])
    return out


@njit(cache=True)
def swing(x, low, high, calm):
    """x 低于 low 买、高于 high 空，回到 calm 离场。"""
    out, now = np.zeros(len(x)), 0
    for i in range(len(x)):
        if x[i] < low:
            now = 1
        elif x[i] > high:
            now = -1
        elif now > 0 and x[i] >= calm or now < 0 and x[i] <= calm:
            now = 0
        out[i] = now
    return out


def indicators(o, h, l, c, v):
    """{名字: 仓位方向 -1/0/1}，都按“涨就做多”的意思写；反着做由外面取负。"""
    s, sign = {}, np.sign
    sma = {n: c.rolling(n).mean() for n in (5, 10, 20, 30, 50, 100, 200)}
    e = lambda x, n: x.ewm(span=n, adjust=False).mean()
    w = lambda x, n: x.ewm(alpha=1 / n, adjust=False).mean()
    wma = lambda x, n: 2 * e(x, n) - e(e(x, n), n)  # 双重指数均线
    typ, d, rng = (h + l + c) / 3, c.diff(), h - l
    tr = np.maximum(h, c.shift()) - np.minimum(l, c.shift())
    for n in (5, 10, 20, 50, 100, 200):
        s[f"价在 SMA{n} 上"], s[f"价在 EMA{n} 上"] = sign(c - sma[n]), sign(c - e(c, n))
    for n in (10, 20, 50):
        s[f"双重 EMA{n}"], s[f"KAMA{n}"] = sign(c - wma(c, n)), sign(c - kama(c.to_numpy(), n))
        half = 2 * e(c, n // 2) - e(c, n)
        s[f"HMA{n} 斜率"] = sign(e(half, int(n ** .5)).diff())
        s[f"回归斜率 {n}"] = sign(c - c.shift(n) + sma.get(n, c) - sma.get(n, c).shift(n // 2))
    for a, b in ((5, 13), (5, 20), (8, 21), (9, 20), (10, 30), (10, 50), (20, 50), (20, 100), (50, 200)):
        s[f"EMA {a}/{b}"], s[f"SMA {a}/{b}"] = sign(e(c, a) - e(c, b)), sign(c.rolling(a).mean() - c.rolling(b).mean())
    s["三线多头 5/8/13"] = ((e(c, 5) > e(c, 8)) & (e(c, 8) > e(c, 13))) * 1.0 - ((e(c, 5) < e(c, 8)) & (e(c, 8) < e(c, 13)))
    for a, b, k in ((12, 26, 9), (5, 35, 5), (3, 10, 16)):
        m = e(c, a) - e(c, b)
        s[f"MACD {a}/{b} 零轴"], s[f"MACD {a}/{b} 信号线"], s[f"MACD {a}/{b} 柱转向"] = sign(m), sign(m - e(m, k)), sign((m - e(m, k)).diff())
    up, dn = h.diff(), -l.diff()
    for n in (7, 14, 28):
        p, q, a = w(up.where((up > dn) & (up > 0), 0), n), w(dn.where((dn > up) & (dn > 0), 0), n), w(tr, n)
        adx = w(100 * (p - q).abs() / (p + q), n)
        s[f"DMI {n}"] = sign(p - q)
        for cut in (20, 25, 35):
            s[f"DMI {n} 且 ADX>{cut}"] = sign(p - q).where(adx > cut, 0)
        s[f"涡旋 {n}"] = sign((h - l.shift()).abs().rolling(n).sum() - (l - h.shift()).abs().rolling(n).sum())
        for k in (1.5, 2, 3):
            s[f"超级趋势 {n}/{k}"] = supertrend(c.to_numpy(), ((h + l) / 2).to_numpy(), (k * a).bfill().to_numpy())
            mid = e(c, 20)
            s[f"肯特纳突破 {n}/{k}"] = -swing(((c - mid) / a).fillna(0).to_numpy(), -k, k, 0.0)
        r = 100 * w(d.clip(lower=0), n) / w(d.abs(), n)
        s[f"RSI{n} 过 50"] = sign(r - 50)
        for cut in (10, 20, 30):
            s[f"RSI{n} {cut}/{100 - cut} 顺着"] = -swing(r.fillna(50).to_numpy(), cut, 100 - cut, 50)
        lo, hi = l.rolling(n).min(), h.rolling(n).max()
        k_ = (100 * (c - lo) / (hi - lo)).fillna(50)
        s[f"随机指标 {n} K/D"] = sign(k_.rolling(3).mean() - k_.rolling(3).mean().rolling(3).mean())
        for cut in (10, 20):
            s[f"威廉/随机 {n} {cut}/{100 - cut} 顺着"] = -swing(k_.to_numpy(), cut, 100 - cut, 50)
        rl, rh = r.rolling(n).min(), r.rolling(n).max()
        s[f"随机 RSI {n} 顺着"] = -swing((100 * (r - rl) / (rh - rl)).fillna(50).to_numpy(), 10, 90, 50)
        cci = (typ - typ.rolling(n).mean()) / (.015 * (typ - typ.rolling(n).mean()).abs().rolling(n).mean())
        s[f"CCI{n} 零轴"], s[f"CCI{n} ±100 顺着"], s[f"CCI{n} ±200 顺着"] = sign(cci), -swing(cci.fillna(0).to_numpy(), -100, 100, 0), -swing(cci.fillna(0).to_numpy(), -200, 200, 0)
        flow = (typ * v).where(typ.diff() > 0, 0).rolling(n).sum() / (typ * v).rolling(n).sum() * 100
        s[f"MFI{n} 过 50"], s[f"MFI{n} 20/80 顺着"] = sign(flow - 50), -swing(flow.fillna(50).to_numpy(), 20, 80, 50)
        cmf = ((2 * c - h - l) / rng.where(rng > 0) * v).fillna(0).rolling(n).sum()
        s[f"蔡金资金流 {n}"], s[f"强力指数 {n}"] = sign(cmf), sign(e(d * v, n))
        s[f"简易波动 {n}"] = sign(((h + l).diff() * rng / v.where(v > 0)).fillna(0).rolling(n).mean())
        s[f"CMO{n}"] = sign(d.rolling(n).sum())
        aro = h.rolling(n + 1).apply(np.argmax, raw=True) - l.rolling(n + 1).apply(np.argmin, raw=True)
        s[f"阿隆 {n}"] = sign(aro)
        x = (.66 * ((c - lo) / (hi - lo) - .5)).fillna(0).ewm(alpha=.33).mean().mul(2).clip(-.999, .999)
        fish = np.log((1 + x) / (1 - x)) / 2
        s[f"费舍尔变换 {n}"] = sign(fish.diff())
        s[f"埃尔德力度 {n}"] = sign(h - e(c, n)) * (sign(h - e(c, n)) == sign(l - e(c, n)))
    s["抛物线 SAR"], s["抛物线 SAR 慢"] = sar(h.to_numpy(), l.to_numpy()), sar(h.to_numpy(), l.to_numpy(), .01, .1)
    for n in (10, 20, 50, 100):
        mid, wide = c.rolling(n).mean(), c.rolling(n).std()
        for k in (1, 2, 2.5):
            s[f"布林 {n}/{k} 突破"] = -swing(((c - mid) / wide).fillna(0).to_numpy(), -k, k, 0.0)
        hi, lo = h.shift().rolling(n).max(), l.shift().rolling(n).min()
        s[f"唐奇安 {n}"] = pd.Series(np.where(c > hi, 1.0, np.where(c < lo, -1.0, np.nan)), c.index).ffill()
        s[f"动量 {n}"] = sign(c - c.shift(n))
        tight = (wide / mid) < (wide / mid).rolling(5 * n).quantile(.2)
        s[f"收口后突破 {n}"] = pd.Series(np.where(tight.shift() & (c > hi), 1.0, np.where(tight.shift() & (c < lo), -1.0, np.where((c - mid) * (c.shift() - mid) < 0, 0.0, np.nan))), c.index).ffill()
        s[f"均线带量 {n}"] = sign(c - (c * v).rolling(n).sum() / v.rolling(n).sum())
        obv = (sign(d) * v).cumsum()
        s[f"OBV 对均线 {n}"] = sign(obv - obv.rolling(n).mean())
        ad = ((2 * c - h - l) / rng.where(rng > 0) * v).fillna(0).cumsum()
        s[f"累积派发对均线 {n}"] = sign(ad - ad.rolling(n).mean())
        fib = (c - lo) / (hi - lo)
        s[f"斐波那契回踩 {n}"] = ((fib.between(.38, .62) & (c > c.shift(3 * n))) * 1.0 - (fib.between(.38, .62) & (c < c.shift(3 * n))))
    conv, base = (h.rolling(9).max() + l.rolling(9).min()) / 2, (h.rolling(26).max() + l.rolling(26).min()) / 2
    a, b = ((conv + base) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    s["一目 云上云下"], s["一目 转换基准"] = (c > np.maximum(a, b)) * 1.0 - (c < np.minimum(a, b)), sign(conv - base)
    s["TRIX 15"], s["TSI"] = sign(e(e(e(c, 15), 15), 15).diff()), sign(e(e(d, 25), 13))
    s["AO 动量"] = sign(((h + l) / 2).rolling(5).mean() - ((h + l) / 2).rolling(34).mean())
    bp = c - np.minimum(l, c.shift())
    uo = 100 * sum(k * bp.rolling(n).sum() / tr.rolling(n).sum() for n, k in ((7, 4), (14, 2), (28, 1))) / 7
    s["终极振荡 过 50"], s["终极振荡 30/70 顺着"] = sign(uo - 50), -swing(uo.fillna(50).to_numpy(), 30, 70, 50)
    s["KST"] = sign(sum(k * c.pct_change(n).rolling(10).mean() for n, k in ((10, 1), (15, 2), (20, 3), (30, 4))))
    ha = (o + h + l + c) / 4
    s["平均 K 线颜色"] = sign(ha - ha.shift().ewm(alpha=.5).mean())
    chop = np.log10(tr.rolling(14).sum() / (h.rolling(14).max() - l.rolling(14).min())) / np.log10(14)
    s["震荡指数低时顺势"] = sign(c - c.shift(14)).where(chop < .45, 0)
    # K 线形态：出现后拿 5 根
    body, top, tail, up1 = (c - o).abs(), h - np.maximum(c, o), np.minimum(c, o) - l, c > o
    big = body > body.rolling(20).mean() * 1.5
    shape = {
        "吞没": (up1 & ~up1.shift(fill_value=False) & (c > o.shift()) & (o <= c.shift()), ~up1 & up1.shift(fill_value=False) & (c < o.shift()) & (o >= c.shift())),
        "锤子/流星": ((tail > 2 * body) & (top < body) & (c < c.shift(5)), (top > 2 * body) & (tail < body) & (c > c.shift(5))),
        "十字星": ((body < .1 * rng) & (c < c.shift(5)), (body < .1 * rng) & (c > c.shift(5))),
        "三兵三鸦": (up1.rolling(3).sum() == 3, up1.rolling(3).sum() == 0),
        "孕线": ((np.maximum(o, c) < np.maximum(o, c).shift()) & (np.minimum(o, c) > np.minimum(o, c).shift()) & up1, (np.maximum(o, c) < np.maximum(o, c).shift()) & (np.minimum(o, c) > np.minimum(o, c).shift()) & ~up1),
        "晨星/昏星": (big.shift(2, fill_value=False) & ~up1.shift(2, fill_value=False) & (body.shift() < .5 * body.shift(2)) & up1 & big, big.shift(2, fill_value=False) & up1.shift(2, fill_value=False) & (body.shift() < .5 * body.shift(2)) & ~up1 & big),
        "大阳大阴": (big & up1, big & ~up1),
        "内包线突破": ((h.shift() < h.shift(2)) & (l.shift() > l.shift(2)) & (c > h.shift()), (h.shift() < h.shift(2)) & (l.shift() > l.shift(2)) & (c < l.shift())),
        "NR7 突破": ((rng.shift() <= rng.shift().rolling(7).min()) & (c > h.shift()), (rng.shift() <= rng.shift().rolling(7).min()) & (c < l.shift())),
        "连涨连跌 4 根": ((d > 0).rolling(4).sum() == 4, (d < 0).rolling(4).sum() == 4),
        "放量大涨大跌": ((d > 0) & (v > 2 * v.rolling(20).mean()) & big, (d < 0) & (v > 2 * v.rolling(20).mean()) & big),
        "双底双顶": ((l.rolling(5).min() - l.shift(10).rolling(20).min()).abs().lt(.15 * tr.rolling(20).mean()) & (c > h.shift()), (h.rolling(5).max() - h.shift(10).rolling(20).max()).abs().lt(.15 * tr.rolling(20).mean()) & (c < l.shift())),
    }
    for name, (x, y) in shape.items():
        for n in (3, 10):
            s[f"{name} 拿{n}根"] = pd.Series(np.where(x, 1.0, np.where(y, -1.0, np.nan)), c.index).ffill(limit=n - 1).fillna(0)
    return {k: np.nan_to_num(np.asarray(x, float)) for k, x in s.items()}


def calendar(days):
    """日历规律，做多为正；反着做同样由外面取负。只用当天开盘前就知道的日子。"""
    t, s = pd.DatetimeIndex(days), {}
    for i, n in enumerate("一二三四五"):
        s[f"星期{n}"] = t.weekday == i
    month = pd.Series(range(len(t)), t).groupby([t.year, t.month])
    first, left = month.cumcount().to_numpy(), month.cumcount(ascending=False).to_numpy()
    s["月初 3 天"], s["月末 4 天"], s["月底到月初"] = first < 3, left < 4, (first < 3) | (left < 1)
    s["月中"], s["11 月到 4 月"], s["9 月"] = (first >= 8) & (first < 13), (t.month >= 11) | (t.month <= 4), t.month == 9
    s["期权到期周"] = (t.day >= 15 - 0) & (t.day <= 21)
    s["圣诞行情"] = ((t.month == 12) & (t.day >= 24)) | ((t.month == 1) & (t.day <= 4))
    return {f"日历 {k}": np.asarray(x, float) for k, x in s.items()}


def expand(s):
    """每条变成：多空、只多、只空，各有顺着和反着。"""
    for k, x in s.items():
        for sign, tag in ((1, "顺"), (-1, "反")):
            y = x * sign
            yield f"{k}|{tag}|多空", y
            yield f"{k}|{tag}|只多", np.maximum(y, 0)
            yield f"{k}|{tag}|只空", np.minimum(y, 0)


def minutes(name, k):
    d = day.Day(name, "2016-01-04", "2027-01-01")
    n, b = len(d.c), 390 // k
    cut = lambda x: x.reshape(n, b, k)
    o, h, l, c, v = (pd.Series(x.ravel()) for x in (cut(d.o)[:, :, 0], cut(d.h).max(2), cut(d.l).min(2), cut(d.c)[:, :, -1], cut(d.v).sum(2)))
    s = indicators(o, h, l, c, v)
    O, C = o.to_numpy().reshape(n, b), c.to_numpy().reshape(n, b)
    step = np.c_[O[:, 1:], C[:, -1]] / O - 1
    at = np.arange(b)
    whole = lambda x: np.repeat(np.asarray(x, float)[:, None], b, 1)
    past = np.r_[np.nan, C[:-1, -1]]
    for m in (max(30 // k, 1), 60 // k):  # 开盘动量、尾盘动量
        way = np.sign(C[:, m - 1] / past - 1)
        s[f"开盘 {m * k} 分方向 拿到收盘"] = (whole(way) * (at >= m - 1)).ravel()
        s[f"开盘 {m * k} 分方向 只做尾盘"] = (whole(way) * (at >= b - m - 1)).ravel()
        s[f"到尾盘前的方向 做最后 {m * k} 分"] = (whole(np.sign(C[:, b - m - 1] / past - 1)) * (at >= b - m - 1)).ravel()
    s["跳空方向"] = (whole(np.sign(O[:, 0] / past - 1))).ravel()
    s["昨天方向"] = whole(np.r_[0, np.sign(C[:-1, -1] / O[:-1, 0] - 1)]).ravel()
    s |= {a: whole(x).ravel() for a, x in calendar(d.days).items()}
    keep = {}
    for a, x in expand(s):
        x = x.reshape(n, b)
        held = np.c_[np.zeros(n), x[:, :-1]]  # 上一根收线的信号，这一根开盘成交
        turn = np.abs(np.diff(np.c_[np.zeros(n), held, np.zeros(n)], axis=1)).sum(1)
        keep[a] = (held * step).sum(1) - turn * 0.5e-4
    return pd.DataFrame(keep, d.days, dtype="float32")


def daily(name):
    x = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").query("s == @name").set_index("t").astype({k: float for k in "ohlcv"})
    s = indicators(*(x[k] for k in "ohlcv")) | {a: np.r_[y[1:], 0] for a, y in calendar(x.index).items()}  # 日历：前一天收盘买
    move, keep = x.c.pct_change().to_numpy(), {}
    cost = 1e-4 if "/" not in name else 25e-4  # 加密货币手续费高
    for a, w in expand(s):
        net = np.r_[0, w[:-1]] * move - np.r_[0, np.abs(np.diff(np.r_[0, w]))[:-1]] * cost
        keep[a] = np.nan_to_num(net)
    night, noon = np.nan_to_num(x.o / x.c.shift() - 1), np.nan_to_num(x.c / x.o - 1)
    keep |= {"隔夜 收盘买开盘卖": night - 2 * cost, "白天 开盘买收盘卖": noon - 2 * cost, "隔夜多白天空": night - noon - 4 * cost}
    keep["一直拿着"] = np.nan_to_num(move)
    return pd.DataFrame(keep, x.index, dtype="float32")


def verdict(x, hold=None):
    """每条的夏普和 t；hold 给了就先扣掉跟着它涨跌的部分。"""
    if hold is not None:
        b = (x.sub(x.mean()).mul(hold - hold.mean(), axis=0)).mean() / hold.var()
        x = x - pd.DataFrame(np.outer(hold, b), x.index, x.columns)
    s = x.mean() / x.std().replace(0, np.nan) * 252 ** .5
    n = len(x)
    return pd.DataFrame({"夏普": s, "t": s * (n / 252) ** .5, "年化": x.mean() * 252, "前半": x[:n // 2].mean() * 252, "后半": x[n // 2:].mean() * 252})


def save(name, k):
    x = daily(name) if k == "1d" else minutes(name, int(k))
    x.to_parquet(FOLDER / f"{name.replace('/', '')}_{k}.parquet")
    print(name, k, x.shape, flush=True)


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    jobs = [(a, str(k)) for a in ("QQQ", "SPY", "IWM", "DIA") for k in (5, 15, 30)] + [(a, "1d") for a in DAILY]
    if "--all" in sys.argv:
        from multiprocessing import Pool
        with Pool(4) as p:
            p.starmap(save, jobs, chunksize=1)
    elif "--report" in sys.argv:
        final, rows = "--final" in sys.argv, []
        for a, k in jobs:
            f = FOLDER / f"{a.replace('/', '')}_{k}.parquet"
            x = pd.read_parquet(f)
            hold = x.pop("一直拿着") if k == "1d" else None
            old, new = x.index < SEALED, x.index >= SEALED
            t = verdict(x[old], None if hold is None else hold[old]).assign(哪个=f"{a} {k}")
            if final:
                t = t.join(verdict(x[new], None if hold is None else hold[new])[["夏普", "t", "年化"]], rsuffix="·后")
            rows.append(t)
        t = pd.concat(rows).set_index("哪个", append=True)
        good = t[(t.t > 3) & (t.前半 > 0) & (t.后半 > 0)].sort_values("t", ascending=False)
        print(f"{len(t)} 条，净赚 {(t.t > 0).sum()}，t 超过 3 的 {(t.t > 3).sum()}，过关 {len(good)}")
        print(good.head(60).round(3).to_string())
    else:
        save(sys.argv[1], sys.argv[2])
