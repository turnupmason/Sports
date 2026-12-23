"""书里日线图上的老办法（均线金叉、5-8-13、ADX、MACD、RSI、布林带、唐奇安突破、支撑阻力、逆势、动量），在纳指 100 上从 1986 年测到现在。
收盘前定信号，按当天收盘价成交，每次换手成本 1bp；空仓时拿三个月国债利息。只有收盘价，所以 ADX 用收盘价近似。
python chart.py           1986–2010
python chart.py --final   2011 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd

from options import series, stats

COST = 1e-4


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def rsi(x, n):
    d = x.diff()
    up, down = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * up / (up + down)


def hold(enter, leave):
    """enter 为真进场，leave 为真离场，其余不变。"""
    return pd.Series(np.where(enter, 1.0, np.where(leave, 0.0, np.nan)), enter.index).ffill().fillna(0)


def signals(c):
    s, a = {}, {n: c.rolling(n).mean() for n in (5, 10, 20, 50, 100, 200)}
    up = c > a[200]
    s["金叉死叉 50/200"] = (a[50] > a[200]) * 1.0
    s["站上 50 日线"], s["站上 200 日线"] = (c > a[50]) * 1.0, up * 1.0
    s["10/50 日均线"], s["9/20 指数均线"] = (a[10] > a[50]) * 1.0, (ema(c, 9) > ema(c, 20)) * 1.0
    s["5-8-13 均线"] = (ema(c, 5) > ema(c, 13)) * 1.0
    s["5-8-13 三线散开"] = ((ema(c, 5) > ema(c, 8)) & (ema(c, 8) > ema(c, 13))) * 1.0
    macd = ema(c, 12) - ema(c, 26)
    s["MACD 上零轴"], s["MACD 上信号线"] = (macd > 0) * 1.0, (macd > ema(macd, 9)) * 1.0
    d = c.diff()
    plus, minus, size = (ema(x, 27) for x in (d.clip(lower=0), (-d).clip(lower=0), d.abs()))
    adx = ema(((plus - minus).abs() / size) * 100, 27)
    s["ADX>25 顺势"] = ((adx > 25) & (plus > minus)) * 1.0
    s["ADX>20 顺势"] = ((adx > 20) & (plus > minus)) * 1.0
    s["RSI14 低买高卖 30/70"] = hold(rsi(c, 14) < 30, rsi(c, 14) > 70)
    s["RSI2<10 买，过 5 日线卖"] = hold(rsi(c, 2) < 10, c > a[5])
    s["RSI2<10 买，只在 200 日线上"] = hold((rsi(c, 2) < 10) & up, c > a[5])
    wide = c.rolling(20).std()
    s["布林下轨买，中轨卖"] = hold(c < a[20] - 2 * wide, c > a[20])
    s["布林上轨突破"] = hold(c > a[20] + 2 * wide, c < a[20])
    s["布林收口后突破"] = hold((c > a[20] + 2 * wide) & (wide / a[20] < (wide / a[20]).rolling(120).quantile(.3)), c < a[20])
    for n, m in ((20, 10), (55, 20)):
        s[f"唐奇安突破 {n}/{m}"] = hold(c >= c.rolling(n).max(), c <= c.rolling(m).min())
    s["支撑买阻力卖 20 日"] = hold(c <= c.rolling(20).min(), c >= c.rolling(20).max())
    s["逆势：连跌 3 天买"] = hold((d < 0).rolling(3).sum() == 3, d > 0)
    s["逆势：连跌 3 天买，200 日线上"] = hold(((d < 0).rolling(3).sum() == 3) & up, d > 0)
    s["斐波那契回撤 38–62%"] = hold((c.rolling(60).max() - c).div(c.rolling(60).max() - c.rolling(60).min()).between(.38, .62) & up, (c >= c.rolling(60).max()) | ~up)
    s["12 个月动量"], s["6 个月动量"] = (c > c.shift(252)) * 1.0, (c > c.shift(126)) * 1.0
    return s


CHOSEN = ["RSI2<10 买，过 5 日线卖", "逆势：连跌 3 天买", "MACD 上零轴", "站上 50 日线"]  # 1987–2010 里 α 的 t 超过 1.9 的全部


def test(c, cash, first, last):
    day = c.pct_change()
    inside = (c.index >= first) & (c.index < last)
    rows = {"一直拿着": stats((day - cash)[inside], (day - cash)[inside], 0, 252)}
    every = signals(c)
    every["过线四条平均"] = sum(every[k] for k in CHOSEN) / len(CHOSEN)
    for name, w in every.items():
        net = w.shift() * (day - cash) - w.diff().abs().shift().fillna(0) * COST
        late = w.shift(2) * (day - cash) - w.diff().abs().shift(2).fillna(0) * COST
        rows[name] = stats(net[inside], (day - cash)[inside], 0, 252) | {"晚一天夏普": late[inside].mean() / late[inside].std() * 252 ** .5, "持仓": w[inside].mean()}
    return pd.DataFrame(rows).T.sort_values("夏普", ascending=False).drop(columns=["期数", "胜率", "最惨一期"]).round(3)


if __name__ == "__main__":
    price = series("NASDAQ100")
    cash = series("DGS3MO").reindex(price.index, method="ffill").fillna(5) / 100 / 252
    print("年化都是超过国债的部分\n", test(price, cash, *(("2011-01-01", "2027-01-01") if "--final" in sys.argv else ("1987-01-01", "2011-01-01"))).to_string())
