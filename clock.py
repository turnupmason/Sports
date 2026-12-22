"""一天里什么时候美元涨、什么时候跌。文献说美元在东京 9:55、欧洲央行 14:15、伦敦 16:00 定盘前走强、之后走弱。
把每天按纽约时间切成半小时，逐个窗口检验；进出都按真实买卖价。"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import minute
from hourly import SLIP

USD = [p for p in minute.PAIRS if minute.usd(p)]


def grid(job):
    """每个交易日、每个半小时格点的买价和卖价。分别按伦敦、东京时间取，夏令时自动对齐。"""
    name, years = job
    d = minute.load(name, years)
    out = {}
    for zone, clock in (("ldn", d.ldn), ("tky", d.tky)):
        x = d[(clock % 30 < 5)]
        slot = clock[x.index] // 30
        day = x.index.tz_convert({"ldn": "Europe/London", "tky": "Asia/Tokyo"}[zone]).normalize().tz_localize(None)
        first = x.groupby([day, slot.to_numpy()])[["bo", "ao"]].first()
        out[zone] = first.bo.unstack(), first.ao.unstack()
    return name, out


def window(g, names, zone, a, b, way, days=None):
    """每天 a 格进、b 格出，way=1 买美元。返回 (每日净收益, 每日毛收益)，各品种平均，按波动调整到日波动 1%。"""
    net, gross = [], []
    for n in names:
        bid, ask = g[n][zone]
        w = way * minute.usd(n)
        r = (bid[b] / ask[a] - 1) if w > 0 else (1 - ask[b] / bid[a])
        m = w * ((bid[b] + ask[b]) / (bid[a] + ask[a]) - 1)
        mid = (bid[a] + ask[a]) / 2
        unit = (0.01 / mid.pct_change().ewm(halflife=60, min_periods=20).std().shift()).clip(upper=5)
        net.append((r - 2 * SLIP) * unit)
        gross.append(m * unit)
    net, gross = (pd.concat(x, axis=1).mean(axis=1).dropna() for x in (net, gross))
    return (net[net.index.isin(days)], gross[gross.index.isin(days)]) if days is not None else (net, gross)


def t(x):
    return x.mean() / x.std() * len(x) ** 0.5 if len(x) > 30 else 0.0


def load(years):
    with ProcessPoolExecutor(4) as pool:
        return dict(pool.map(grid, [(n, years) for n in USD]))


if __name__ == "__main__":
    g = load(range(2012, minute.SEALED))
    rows = []
    for zone in ("ldn", "tky"):
        for a in range(48):
            for length in (1, 2, 4, 8, 12):
                b = a + length
                if b >= 48:
                    continue
                for way in (1, -1):
                    net, gross = window(g, USD, zone, a, b, way)
                    if len(net) > 1000:
                        rows.append([zone, f"{a // 2:02d}:{a % 2 * 30:02d}", f"{b // 2:02d}:{b % 2 * 30:02d}", "买美元" if way > 0 else "卖美元", len(net), 100 * net.mean(), 100 * gross.mean(),
                                     t(net) / (len(net) / 252) ** .5, t(net), t(gross), t(net[:len(net) // 2]), t(net[len(net) // 2:])])
    d = pd.DataFrame(rows, columns=["时区", "进", "出", "方向", "天数", "净", "毛", "净夏普", "净t", "毛t", "前半t", "后半t"])
    print(len(d), "个窗口")
    print(d.sort_values("净t", ascending=False).head(20).round(2).to_string(index=False))
    print(d.sort_values("毛t", ascending=False).head(14).round(2).to_string(index=False))
