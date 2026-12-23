"""个股配对交易（距离法）：每半年用过去一年的走势，在成交最大的 300 只里找最像的 50 对，之后半年价差拉开 2 倍标准差就卖贵买便宜，回到 0 平仓。
价差用今天收盘判断，明天开盘成交。每边 5bp，做空每年 1% 借券费。含退市股。
python pairs.py           2017–2021
python pairs.py --final   2022 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import swing


def run(p, ok, first, last, near=50, enter=2.0, stop=np.inf):
    c, o = p["c"].ffill(limit=5), p["o"].ffill(limit=5)
    step = (o.shift(-1) / o - 1).clip(-.95, 3).fillna(0)
    out = []
    for t in pd.date_range(first, last, freq="6MS")[:-1]:
        old = c.index[(c.index < t) & (c.index >= t - pd.DateOffset(years=1))]
        new = c.index[(c.index >= t) & (c.index < t + pd.DateOffset(months=6))]
        if not len(new):
            continue
        busy = ok.loc[old].mean().nlargest(300).index
        x = np.log(c.loc[old, busy]).dropna(axis=1)
        z = (x - x.iloc[0]).to_numpy()
        square = (z ** 2).sum(0)
        gap = square[:, None] + square[None] - 2 * z.T @ z
        gap[np.tril_indices(len(gap))] = np.inf
        gap[gap < 1e-3 * len(old) * 1e-2] = np.inf  # 同一家公司的两种股票不算
        pnl = np.zeros(len(new))
        for k in np.argsort(gap, axis=None)[:near]:
            a, b = (x.columns[i] for i in np.unravel_index(k, gap.shape))
            s = np.log(c.loc[old.union(new), a] / c.loc[old.union(new), b])
            v = ((s - s[old].mean()) / s[old].std())[new].to_numpy()
            now, want = 0, np.zeros(len(new))
            for i, y in enumerate(v):
                if now == 0 and enter < abs(y) < stop:
                    now = -np.sign(y)
                elif now and (now * y >= 0 or abs(y) > stop or np.isnan(y)):
                    now = 0
                want[i] = now
            held = np.r_[0, want[:-1]]
            pnl += held * (step.loc[new, a] - step.loc[new, b]).to_numpy() - np.abs(np.diff(np.r_[held, 0])) * 2 * swing.COST - np.abs(held) * swing.BORROW / 252
        out.append(pd.Series(pnl / near, new))
    x = pd.concat(out)
    s = x.mean() / x.std() * 252 ** .5
    return {"夏普": s, "t": s * (len(x) / 252) ** .5, "年化（每边 1 倍）": x.mean() * 252, "回撤": (x.cumsum().cummax() - x.cumsum()).max()}


if __name__ == "__main__":
    p, ok = swing.load()
    span = ("2022-01-01", "2027-01-01") if "--final" in sys.argv else ("2017-01-01", "2022-01-01")
    print(pd.DataFrame({f"最像 {n} 对，{e} 倍进场，{s} 倍止损": run(p, ok, *span, n, e, s) for n in (20, 50) for e in (1.5, 2.0, 3.0) for s in (np.inf, 5)}).T.round(3).to_string())
