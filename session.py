"""时段策略：每个品种按过去几年每半小时的平均涨跌，用动态规划算出扣掉换手成本后最划算的一天持仓路线，逐年向前。"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import minute
from hourly import SLIP, SWAP


def slots(job):
    """纽约时间半小时格：每格开始时的买价、卖价。返回 (日期 × 48) 的两张表，从 17 点开始排。"""
    name, years = job
    d = minute.load(name, years)
    x = d[d.ny % 30 < 5]
    k = ((x.ny + 7 * 60) % 1440 // 30).to_numpy()
    f = x.groupby([x.day, k])[["bo", "ao"]].first()
    bid, ask = f.bo.unstack().reindex(columns=range(48)), f.ao.unstack().reindex(columns=range(48))
    ok = bid.notna().sum(axis=1) > 40
    return name, (bid[ok].ffill(axis=1), ask[ok].ffill(axis=1))


def route(mean, cost):
    """mean[k]：第 k 格做多的预期收益；cost[k]：在第 k 格开始时变动一单位仓位的成本。首尾空仓。返回每格仓位。"""
    states = np.array([-1, 0, 1])
    value, back = np.full(3, -np.inf), []
    value[1] = 0
    for k in range(48):
        move = value[:, None] - np.abs(states[:, None] - states[None, :]) * cost[k]
        back.append(move.argmax(axis=0))
        value = move.max(axis=0) + states * mean[k]
    value = value - np.abs(states) * cost[47]
    s, out = value.argmax(), np.zeros(48)
    for k in range(47, -1, -1):
        out[k] = states[s]
        s = back[k][s]
    return out


def simulate(bid, ask, first, margin=1.0, shrink=0.5, window=None):
    """每年用以前的数据定路线，返回每日净收益和毛收益（比例）。"""
    mid = (bid + ask) / 2
    r = mid.shift(-1, axis=1) / mid - 1
    r[47] = 0.0  # 不过夜
    half = (ask - bid) / 2 / mid
    net, gross, plan = [], [], {}
    for y in range(first, bid.index.year.max() + 1):
        old = bid.index.year < y
        if window:
            old &= bid.index.year >= y - window
        cost = half[old].median().to_numpy() + SLIP
        w = route(shrink * r[old].clip(-0.01, 0.01).mean().to_numpy(), margin * cost)
        now = bid.index.year == y
        turn = np.abs(np.diff(np.r_[0, w]))
        g = (r[now] * w).sum(axis=1)
        close = np.abs(w[47]) * (half[now][47] + SLIP)
        gross.append(g)
        net.append(g - (half[now] * turn).sum(axis=1) - turn.sum() * SLIP - close)
        plan[y] = w
    return pd.concat(net), pd.concat(gross), plan


def load(years, names=minute.PAIRS):
    with ProcessPoolExecutor(4) as pool:
        return dict(pool.map(slots, [(n, years) for n in names]))


def book(g, first, **kw):
    """各品种按过去波动等风险合并。"""
    net, gross = {}, {}
    for n, (bid, ask) in g.items():
        a, b, _ = simulate(bid, ask, first, **kw)
        mid = (bid[0] + ask[0]) / 2
        unit = (0.01 / mid.pct_change().ewm(halflife=60, min_periods=20).std().shift()).clip(upper=5).reindex(a.index)
        net[n], gross[n] = a * unit, b * unit
    return pd.DataFrame(net), pd.DataFrame(gross)


def sharpe(x):
    return x.mean() / x.std() * 252 ** 0.5 if x.std() > 0 else 0.0


if __name__ == "__main__":
    g = load(range(2012, minute.SEALED))
    for shrink in (1.0, 0.7, 0.5):
        for margin in (1.0, 1.5):
            net, gross = book(g, 2015, shrink=shrink, margin=margin)
            x = net.fillna(0).mean(axis=1)
            print(f"收缩{shrink} 成本倍数{margin}：净夏普 {sharpe(x):+.2f}，毛 {sharpe(gross.fillna(0).mean(axis=1)):+.2f}，每年 "
                  + " ".join(f"{y}:{sharpe(v):+.1f}" for y, v in x.groupby(x.index.year)) + "｜" + " ".join(f"{n}:{sharpe(net[n]):+.1f}" for n in net))
    _, _, plan = simulate(*g["EURUSD"], 2019, shrink=0.7)
    print("EURUSD 2019 路线", plan[2019].astype(int).tolist())
