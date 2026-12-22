"""夜盘剥头皮，按真实 EA 的做法用挂单进场：价格真的打到挂单价才算成交。只在换日点差高峰过去以后交易。"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import hourly
from intraday import sharpe


def simulate(name, k, stop, start=18, last=1, close=2, fill=0.0, until=hourly.SEALED):
    """在均线上下 k 倍标准差挂单，回到均线止盈（挂单），stop 倍标准差止损，纽约 close 点市价平。fill 要求价格多穿过挂单价这么多才算成交。"""
    d = hourly.load(name)
    d = d[d.index < until] if until else d
    mean, sd = d.close.rolling(20).mean().shift().to_numpy(), d.close.rolling(20).std().shift().to_numpy()
    o, h, l, half, ny = (d[x].to_numpy() for x in ("open", "high", "low", "half", "ny"))
    vol = d.close.pct_change().ewm(halflife=480, min_periods=480).std().shift().to_numpy() * (24 * 252) ** 0.5
    gain, trades = np.zeros(len(d)), []
    way = 0
    for i in range(len(d)):
        spread = half[i] * o[i]
        if way:
            bid_lo, bid_hi, ask_lo, ask_hi = l[i] - spread, h[i] - spread, l[i] + spread, h[i] + spread
            out = None
            if ny[i] == close or not (ny[i] >= start or ny[i] < close):
                out = o[i] - way * spread - way * o[i] * hourly.SLIP
            elif (way > 0 and bid_lo <= cut) or (way < 0 and ask_hi >= cut):   # 同一根里先算止损，偏保守
                worst = min(cut, o[i] - spread) if way > 0 else max(cut, o[i] + spread)
                out = worst - way * o[i] * hourly.SLIP
            elif (way > 0 and bid_hi >= goal * (1 + fill)) or (way < 0 and ask_lo <= goal * (1 - fill)):
                out = goal - way * o[i] * 0.25e-4                              # 挂单止盈只付佣金
            if out is not None:
                r = way * (out / entry - 1) - 0.25e-4
                gain[i] += r * size
                trades.append(r)
                way = 0
                continue
        if not way and (ny[i] >= start or ny[i] < last) and sd[i] > 0 and vol[i] > 0:
            buy, sell = mean[i] - k * sd[i], mean[i] + k * sd[i]
            if l[i] + spread <= buy * (1 - fill):
                way, entry = 1, min(buy, o[i] + spread)
            elif h[i] - spread >= sell * (1 + fill):
                way, entry = -1, max(sell, o[i] - spread)
            if way:
                goal, cut, size = mean[i], entry - way * stop * sd[i], min(0.10 / vol[i], 5)
    return hourly.daily(d, pd.Series(gain, d.index)), trades


def group(names, **kw):
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(simulate, names, *[[v] * len(names) for v in (kw["k"], kw["stop"])], [18] * len(names), [1] * len(names),
                            [2] * len(names), [kw.get("fill", 0.0)] * len(names), [kw.get("until", hourly.SEALED)] * len(names)))
    x = pd.concat([g[0] for g in got], axis=1, sort=True).fillna(0).mean(axis=1)
    return x, [t for g in got for t in g[1]], dict(zip(names, got))


if __name__ == "__main__":
    for label in ("直盘", "交叉盘"):
        for k in (1.5, 2.0, 3.0):
            for stop in (2.0, 4.0):
                for fill in (0.0, 0.3e-4):
                    x, t, _ = group(hourly.GROUPS[label], k=k, stop=stop, fill=fill)
                    x = x[x.index < hourly.SEALED]
                    print(f"{label} {k}倍进场 {stop}倍止损 多穿{fill * 1e4:.1f}bp：{len(t)} 趟，每趟净 {1e4 * np.mean(t):+.2f}bp，胜率 {np.mean(np.array(t) > 0):.0%}，净夏普 {sharpe(x):+.2f}")
