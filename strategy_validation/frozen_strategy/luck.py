"""日内策略的成绩有多少是运气。看盘时刻从半点往后错开 0–29 分钟，每只基金都算；规则和成本不变。
python luck.py"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

import day

COST = {"QQQ": 1e-4, "SPY": 1e-4, "IWM": 1e-4, "DIA": 1.5e-4, "XLK": 1.5e-4, "SMH": 1.5e-4}


def curve(name):
    d = day.Day(name, "2015-12-01", "2027-01-01")
    first, at = d.o[:, :1], np.arange(390)
    base = np.nan_to_num(d.before, nan=first[0, 0])[:, None]
    noise = pd.DataFrame(np.abs(d.c / first - 1)).rolling(14).mean().shift().to_numpy()
    top, low = np.maximum(np.maximum(first, base) * (1 + noise), d.vwap), np.minimum(np.minimum(first, base) * (1 - noise), d.vwap)
    state = np.where(d.c > top, 1.0, np.where(d.c < low, -1.0, 0.0))
    size, out = np.nan_to_num(np.minimum(.02 / d.vol, 2))[:, None], {}
    for s in range(30):
        look = ((at - s) % 30 == 29) & (at >= 29) & (at <= 384)
        w = pd.DataFrame(np.where(look, state, np.nan)).ffill(axis=1).fillna(0).to_numpy().copy()
        w[:, 388:] = 0
        out[s] = d.result(w * size, COST[name])[0]
    return name, pd.DataFrame(out)


if __name__ == "__main__":
    sh = lambda x: x.mean() / x.std() * 252 ** .5
    with Pool(4) as p:
        got = dict(p.map(curve, COST, chunksize=1))
    pd.to_pickle(got, "cache/us/luck.pkl")
    rows = {(n, t): sh(x[a:b]) for n, x in got.items() for t, (a, b) in {"前": ("2016", "2021"), "后": ("2022", "2026")}.items()}
    t = pd.DataFrame(rows)
    print(t.round(2).to_string())
    print("\n半点整在 30 个时刻里排第几：", {k: int((t[k] > t[k][0]).sum()) + 1 for k in t})
    print("平均", t.mean().round(2).to_dict())
