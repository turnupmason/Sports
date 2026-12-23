"""用全市场日线再做两件事。
一、把 swing.py 的全部打分交给模型合起来：每年年初只用以前的数据重新训练，预测之后 5 天谁强谁弱。线性和提升树各一个，再取平均。
二、市场宽度择时纳指和标普：涨跌家数、TRIN、新高新低、站上均线的比例、麦克莱伦。
python crowd.py           2021 年以前
python crowd.py --final   2022 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import chart
import fx
import swing
from options import stats

LATE = "--final" in sys.argv


def together(p, ok):
    o = p["o"].ffill(limit=5)
    ahead = (o.shift(-6) / o.shift(-1) - 1).where(ok).rank(axis=1, pct=True) - .5  # 明天开盘买，拿 5 天
    inside = ok.to_numpy()
    x = []
    for s in swing.scores(p).values():
        s = s.where(ok)
        event = s.abs().stack().isin([1.0]).all()
        x.append((s if event else s.rank(axis=1, pct=True) - .5).to_numpy("float32")[inside])
    x, y = np.nan_to_num(np.array(x).T), ahead.to_numpy("float32")[inside]
    row = np.nonzero(inside)[0]
    models = {"线性": lambda: Ridge(1000), "提升树": lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=.03, max_leaf_nodes=15, min_samples_leaf=2000, l2_regularization=10)}
    guess = {k: np.full(inside.shape, np.nan, "float32") for k in models}
    for year in range(2019, 2027 if LATE else 2022):
        at = ok.index.searchsorted(pd.Timestamp(f"{year}-01-01"))
        old, new = (row < at - 6) & np.isfinite(y), (row >= at) & (ok.index.year[row] == year)
        for k, make in models.items():
            where = np.nonzero(new)[0]
            full = np.full(len(row), np.nan, "float32")
            full[where] = make().fit(x[old], y[old]).predict(x[where])
            z = np.full(inside.shape, np.nan, "float32")
            z[inside] = full
            guess[k] = np.where(np.isfinite(z), z, guess[k])
    guess = {k: pd.DataFrame(v, ok.index, ok.columns) for k, v in guess.items()}
    guess["两个平均"] = sum(g.rank(axis=1, pct=True) for g in guess.values())
    return guess


def width(p):
    c, v = p["c"], p["v"]
    up, seen = c.diff() > 0, c.notna() & c.shift().notna()
    down = c.diff() < 0
    a, d = up.sum(axis=1), down.sum(axis=1)
    trin = (a / d) / (v.where(up).sum(axis=1) / v.where(down).sum(axis=1))
    e = lambda x, n: x.ewm(span=n, adjust=False).mean()
    net = (a - d) / seen.sum(axis=1)
    over = lambda n: (c > c.rolling(n).mean()).sum(axis=1) / c.rolling(n).mean().notna().sum(axis=1)
    high = ((c >= c.rolling(252).max()).sum(axis=1) - (c <= c.rolling(252).min()).sum(axis=1)).rolling(10).mean()
    mc, h = e(net, 19) - e(net, 39), chart.hold
    return {
        "TRIN 高于 2 买，拿 5 天": (trin > 2).rolling(5).max(), "TRIN 10 日均高于 1.2 买，回到 1 卖": h(trin.rolling(10).mean() > 1.2, trin.rolling(10).mean() < 1),
        "涨跌家数线在 50 日均上": (net.cumsum() > net.cumsum().rolling(50).mean()) * 1.0, "麦克莱伦大于 0": (mc > 0) * 1.0,
        "麦克莱伦超卖买，回到 0 卖": h(mc < -.07, mc > 0), "新高多于新低": (high > 0) * 1.0,
        "过半站上 200 日线": (over(200) > .5) * 1.0, "过半站上 50 日线": (over(50) > .5) * 1.0,
        "站上 50 日线的不到两成买，过半卖": h(over(50) < .2, over(50) > .5), "站上 20 日线的不到两成买，过半卖": h(over(20) < .2, over(20) > .5),
        "九成下跌日后买，拿 5 天": (net < -.7).rolling(5).max(), "九成上涨日后买，拿 20 天": (net > .7).rolling(20).max(),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    span = ("2022-01-01", "2027-01-01") if LATE else ("2019-01-01", "2022-01-01")
    if "--width" in sys.argv:
        etf = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").pivot(index="t", columns="s", values="c")
        w = width(swing.load()[0])
        for name in ("QQQ", "SPY"):
            r = etf[name].dropna().pct_change()
            cut = (r.index >= ("2022-01-01" if LATE else "2016-04-01")) & (r.index < ("2027-01-01" if LATE else "2022-01-01"))
            rows = {"一直拿着": r} | {k: v.reindex(r.index).fillna(0).shift() * r - v.reindex(r.index).fillna(0).diff().abs().shift() * 1e-4 for k, v in w.items()}
            print(f"\n{name}\n" + pd.DataFrame({k: stats(x[cut].fillna(0), r[cut], 0, 252) for k, x in rows.items()}).T.drop(columns=["期数", "胜率"]).astype(float).round(3).to_string())
    else:
        p, ok = swing.load()
        g = together(p, ok)
        swing.scores = lambda _: g
        print(swing.run(p, ok, *span)[0].to_string())
