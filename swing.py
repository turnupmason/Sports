"""全市场日线选股：几千只美股，含退市的，2016 年起。每天收盘后打分，第二天开盘买卖，持有几天，重叠着换。
只在当天成交额最大的 500 只（价格 5 美元以上）里选。成本每边 5bp，做空另付每年 1% 借券费。
python swing.py           2017–2021
python swing.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import fx

FOLDER = fx.CACHE / "us"
COST, BORROW, POOL = 5e-4, 0.01, 500


def load():
    read = lambda f, cols: pd.read_parquet(FOLDER / f"daily_{f}.parquet", columns=["s", "t", *cols])
    wide = lambda x, k: x.pivot(index="t", columns="s", values=k).astype("float32")
    b = read("raw", "cv")
    raw = wide(b, "c")
    money = (raw * wide(b, "v")).rolling(20).mean()
    ok = (raw >= 5) & (money.where(raw >= 5).rank(axis=1, ascending=False) <= POOL)
    ok = ok.loc[:, ok.any()]  # 从没进过前 500 的不用留，省内存
    ok.columns = ok.columns.astype(str)
    del b, raw, money
    a = read("split", "ohlcv")
    a = a[a.s.isin(ok.columns)].astype({"s": str})
    return {k: wide(a, k).reindex(index=ok.index, columns=ok.columns) for k in "ohlcv"}, ok


def scores(p):
    """打分越高越想买，越低越想空；NaN 不参与。事件类只有 ±1。"""
    o, h, l, c, v = (p[k] for k in "ohlcv")
    day, s = c.pct_change(fill_method=None), {}
    body, size = (c - o).abs(), (h - l)
    top, tail = h - np.maximum(c, o), np.minimum(c, o) - l
    vol, busy = day.rolling(20).std(), v / v.rolling(20).mean()
    only = lambda up, down: pd.DataFrame(np.where(up, 1.0, np.where(down, -1.0, np.nan)), c.index, c.columns)
    s["昨天跌多的反弹"], s["5 天跌多的反弹"], s["20 天跌多的反弹"] = -day, -c.pct_change(5, fill_method=None), -c.pct_change(20, fill_method=None)
    s["12 减 1 个月动量"], s["6 个月动量"] = c.shift(21) / c.shift(252) - 1, c.shift(5) / c.shift(126) - 1
    s["离 52 周高点近"], s["低波动"] = c / h.rolling(252).max(), -day.rolling(60).std()
    s["隔夜涨得多的"], s["白天涨得多的"] = (o / c.shift() - 1).rolling(20).sum(), (c / o - 1).rolling(20).sum()
    gap = o / c.shift() - 1
    s["放量跳空后追"] = only((gap > .04) & (busy > 2.5) & (c > o), (gap < -.04) & (busy > 2.5) & (c < o))
    s["放量大涨大跌后追"] = only((day > 3 * vol.shift()) & (busy > 2.5), (day < -3 * vol.shift()) & (busy > 2.5))
    s["缩量大涨大跌后反着"] = only((day < -2 * vol.shift()) & (busy < 1.2), (day > 2 * vol.shift()) & (busy < 1.2))
    s["放量突破 55 日高低"] = only((c > h.shift().rolling(55).max()) & (busy > 1.5), (c < l.shift().rolling(55).min()) & (busy > 1.5))
    s["放量突破 20 日高低"] = only((c > h.shift().rolling(20).max()) & (busy > 1.5), (c < l.shift().rolling(20).min()) & (busy > 1.5))
    width = (h.rolling(20).max() - l.rolling(20).min()) / c
    tight = width.shift() < width.shift().rolling(252, min_periods=120).quantile(.1)
    s["收窄（三角形）后突破"] = only(tight & (c > h.shift().rolling(20).max()), tight & (c < l.shift().rolling(20).min()))
    fall, rise = c < c.shift(5) * .97, c > c.shift(5) * 1.03
    s["pin bar 反转"] = only((tail > 2.5 * body) & (top < .3 * tail) & fall & (size > 0), (top > 2.5 * body) & (tail < .3 * top) & rise & (size > 0))
    s["十字星反转"] = only((body < .1 * size) & fall, (body < .1 * size) & rise)
    s["吞没反转"] = only((c > o.shift()) & (o < c.shift()) & (c.shift() < o.shift()) & fall.shift(), (c < o.shift()) & (o > c.shift()) & (c.shift() > o.shift()) & rise.shift())
    d = c.diff()
    up2, down2 = d.clip(lower=0).ewm(alpha=.5).mean(), (-d).clip(lower=0).ewm(alpha=.5).mean()
    r2, a200, a50 = 100 * up2 / (up2 + down2), c.rolling(200).mean(), c.rolling(50).mean()
    s["RSI2 超跌，200 日线上"] = only((r2 < 5) & (c > a200), (r2 > 95) & (c < a200))
    mid, wide = c.rolling(20).mean(), c.rolling(20).std()
    s["布林带外反着"] = only(c < mid - 2 * wide, c > mid + 2 * wide)
    s["50/200 金叉死叉当天"] = only((a50 > a200) & (a50.shift() <= a200.shift()), (a50 < a200) & (a50.shift() >= a200.shift()))
    e = lambda n: c.ewm(span=n, adjust=False).mean()
    macd = e(12) - e(26)
    line = macd.ewm(span=9, adjust=False).mean()
    s["MACD 金叉死叉当天"] = only((macd > line) & (macd.shift() <= line.shift()), (macd < line) & (macd.shift() >= line.shift()))
    s["回踩 20 日线（顺势）"] = only((c > a50) & (a50 > a200) & (l <= mid) & (c > mid), (c < a50) & (a50 < a200) & (h >= mid) & (c < mid))
    return s


def weights(s, ok, n):
    """事件类：等权；打分类：最高 50 只、最低 50 只。摊到 n 天。"""
    s = s.where(ok)
    if set(np.unique(s.to_numpy()[np.isfinite(s.to_numpy())])) <= {-1.0, 1.0}:
        long, short = s == 1, s == -1
    else:
        long, short = s.rank(axis=1, ascending=False) <= 50, s.rank(axis=1) <= 50
    out = []
    for x in (long, short):
        w = x.astype("float32")
        w = w.div(np.maximum(w.sum(axis=1), 20), axis=0)  # 机会少的那天每只也不超过 5%
        out.append(w.rolling(n, min_periods=1).mean())
    return out


def run(p, ok, first, last):
    o = p["o"].ffill(limit=5)
    step = (o.shift(-1) / o - 1).clip(-.95, 3).fillna(0)  # 今天开盘到明天开盘
    pool = ok.shift().astype("float32")
    market = (pool.div(pool.sum(axis=1), axis=0) * step).sum(axis=1)
    inside = (step.index >= first) & (step.index < last)
    rows, keep = {}, {}
    for name, s in scores(p).items():
        for n in (1, 5, 20):
            a, b = weights(s, ok, n)
            net = []
            for w in (a, b):
                w = w.shift()  # 昨天收盘打的分，今天开盘成交
                turn = w.diff().abs().sum(axis=1)
                net.append(((w * step).sum(axis=1), turn * COST, w.sum(axis=1)))
            long = net[0][0] - net[0][1] - net[0][2] * market
            both = net[0][0] - net[1][0] - net[0][1] - net[1][1] - net[1][2] * BORROW / 252 - (net[0][2] - net[1][2]) * market
            for kind, x in (("只做多，减大盘", long), ("多空", both)):
                x = x[inside]
                sharpe = x.mean() / x.std() * 252 ** .5
                rows[f"{name} {n}天 {kind}"] = {"夏普": sharpe, "t": sharpe * (len(x) / 252) ** .5, "年化": x.mean() * 252, "前半": x[:len(x) // 2].mean() * 252, "后半": x[len(x) // 2:].mean() * 252, "换手/天": (net[0][1] / COST)[inside].mean()}
                keep[f"{name} {n}天 {kind}"] = x
    return pd.DataFrame(rows).T.sort_values("夏普", ascending=False).round(3), keep


if __name__ == "__main__":
    p, ok = load()
    t, _ = run(p, ok, "2017-01-01", "2022-01-01")
    good = t.index[(t.t > 2.5) & (t.前半 > 0) & (t.后半 > 0)]
    print(f"{len(t)} 条，2017–2021，净赚 {(t.夏普 > 0).sum()} 条，过关 {len(good)} 条\n", t.head(25).to_string())
    if "--final" in sys.argv:
        print("\n2022 年以后\n", run(p, ok, "2022-01-01", "2027-01-01")[0].loc[good].to_string())
