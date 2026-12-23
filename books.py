"""四本书里的分钟图做法，直接用在 QQQ、SPY 上：hot.py 的 16 种形态，加上 5/15 分钟图的 pin bar、MACD、ADX、5-8-13、RSI、枢轴点、收窄突破。
python books.py           2016–2021
python books.py --final   2022 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import day
import hot
from chart import ema, rsi


def framed(d, k):
    """把每天的 1 分钟线并成 k 分钟，跨天接起来，指标用 pandas 直接算。"""
    n = len(d.c)
    shape = lambda x: x.reshape(n, 390 // k, k)
    return (pd.Series(x.ravel()) for x in (shape(d.o)[:, :, 0], shape(d.h).max(2), shape(d.l).min(2), shape(d.c)[:, :, -1]))


def spread(x, k):
    """k 分钟线收线时的仓位铺回 1 分钟：收线那一分钟才知道。"""
    x = np.nan_to_num(np.asarray(x, float)).reshape(-1, 390 // k)
    return np.c_[np.zeros((len(x), k - 1)), np.repeat(x, k, axis=1)][:, :390]


def state(enter, leave):
    """enter 非零进场，leave 为真离场，每天开盘清零由调用方处理。"""
    return pd.Series(np.where(enter != 0, enter, np.where(leave, 0.0, np.nan)))


def rules(d):
    out, n = {}, len(d.c)
    for k in (5, 15):
        o, h, l, c = framed(d, k)
        first = np.arange(len(c)) % (390 // k) == 0
        a, b = ema(c, 10), ema(c, 21)
        body, top, tail = (c - o).abs(), h - np.maximum(c, o), np.minimum(c, o) - l
        run = np.sign(c - o)
        fall, rise = (run.shift().rolling(3).sum() <= -3), (run.shift().rolling(3).sum() >= 3)
        pin = np.where((tail > 2.5 * body) & (top < .3 * tail) & (c < np.minimum(a, b)) & fall, 1.0, np.where((top > 2.5 * body) & (tail < .3 * top) & (c > np.maximum(a, b)) & rise, -1.0, 0.0))
        low, high = l.where(pin > 0).ffill(), h.where(pin < 0).ffill()
        for name, goal in (("pin bar 到均线", True), ("pin bar 拿到收盘", False)):
            pos = pd.Series(np.where(pin != 0, pin, np.nan))
            side = pos.ffill()
            quit_ = ((side > 0) & ((c < low) | (goal & (c >= a)))) | ((side < 0) & ((c > high) | (goal & (c <= a))))
            out[f"{name} {k}分"] = spread(state(pin, quit_ | first).ffill(), k)
        macd = ema(c, 12) - ema(c, 26)
        out[f"MACD 信号线 {k}分"] = spread(np.sign(macd - ema(macd, 9)), k)
        out[f"MACD 零轴 {k}分"] = spread(np.sign(macd), k)
        up, down = h.diff().clip(lower=0), (-l.diff()).clip(lower=0)
        plus, minus = ema(up.where(up > down, 0), 27), ema(down.where(down > up, 0), 27)
        adx = ema(100 * (plus - minus).abs() / (plus + minus), 27)
        out[f"ADX>25 {k}分"] = spread(np.where(adx > 25, np.sign(plus - minus), 0), k)
        x5, x8, x13 = ema(c, 5), ema(c, 8), ema(c, 13)
        out[f"5-8-13 {k}分"] = spread(np.where((x5 > x8) & (x8 > x13), 1, np.where((x5 < x8) & (x8 < x13), -1, 0)), k)
        r = rsi(c, 14)
        out[f"RSI 30/70 {k}分"] = spread(state(np.where(r < 30, 1.0, np.where(r > 70, -1.0, 0.0)), (r.between(45, 55)) | first).ffill(), k)
        width = h.rolling(6).max() - l.rolling(6).min()
        tight = width.shift() < width.shift().rolling(390 // k * 2).quantile(.15)
        go = np.where(tight & (c > h.shift().rolling(6).max()), 1.0, np.where(tight & (c < l.shift().rolling(6).min()), -1.0, 0.0))
        out[f"收窄（三角形）突破 {k}分"] = spread(state(go, first).ffill(), k)
    hi, lo, last = (np.r_[np.nan, x[:-1]][:, None] for x in (d.h.max(1), d.l.min(1), d.c[:, -1]))
    p = (hi + lo + last) / 3
    r1, s1 = 2 * p - lo, 2 * p - hi
    five = lambda x: day.every(np.nan_to_num(x), 5)
    out["枢轴点 突破 R1/S1"] = five(np.where(d.c > r1, 1.0, np.where(d.c < s1, -1.0, 0.0)))
    out["枢轴点 碰 R1/S1 反着做"] = -out["枢轴点 突破 R1/S1"]
    out["枢轴点 上多下空"] = five(np.sign(d.c - p))
    return out


def table(name, first, last):
    d = day.Day(name, first, last)
    rows = {}
    for k, w in rules(d).items():
        x, times = d.result(w)
        rows[k] = x, times
    pc, atr = d.before, pd.Series(d.h.max(1) - d.l.min(1)).rolling(14).mean().shift().to_numpy()
    top, low = d.h[:, :5].max(1), d.l[:, :5].min(1)  # 没有盘前数据，“盘前最高”用开盘 5 分钟代替，那条不算数
    for k, label in enumerate(hot.NAMES):
        if k == 6:
            continue
        both = [np.nan_to_num(hot.play(k, s, d.o, d.h, d.l, d.c, d.v, d.vwap, np.nan_to_num(atr, nan=1e9), np.nan_to_num(pc, nan=1.0), top, low, 0.01, day.COST, 0.0)[:, 0]) for s in (1, -1)]
        rows[label] = pd.Series(both[0] + both[1], d.days), np.mean([(b != 0).mean() for b in both]) * 2
    out = {}
    for k, (x, times) in rows.items():
        x = x[20:]
        s = x.mean() / x.std() * 252 ** .5 if x.std() else 0
        out[k] = {"夏普": s, "t": s * (len(x) / 252) ** .5, "年化": x.mean() * 252, "前半": x[:len(x) // 2].mean() * 252, "后半": x[len(x) // 2:].mean() * 252, "一天几次": times}
    return pd.DataFrame(out).T


if __name__ == "__main__":
    span = ("2022-01-01", "2027-01-01") if "--final" in sys.argv else ("2015-12-01", "2022-01-01")
    a, b = table("QQQ", *span), table("SPY", *span)
    print(a.join(b[["夏普", "t", "年化"]], rsuffix="·SPY").sort_values("夏普", ascending=False).round(3).to_string())
