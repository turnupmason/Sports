"""机器学习组合：把 intraday.py 的所有因子交给树模型，逐年向前训练，预测之后 8 小时的涨跌。
python learn.py          只看封存期以前
python learn.py --final  打开 2020 年以后，只应该看一次"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import hourly
import intraday

AHEAD = 8     # 预测未来几小时
EDGE = 2.5    # 预期收益超过来回成本的几倍才进场
FIRST = {"直盘": 2014, "黄金": 2008}
LAST = {"直盘": 2026, "黄金": 2025}  # 黄金数据到 2025 年 6 月


def features(d):
    f = {k: v[1] for k, v in intraday.library(d).items() if not k.startswith(("只做空", "一直"))}
    vol = d.close.pct_change().ewm(halflife=480, min_periods=480).std()
    for n in (1, 2, 4, 8, 24, 72, 240):
        f[f"涨跌 {n}小时"] = ((d.close / d.close.shift(n) - 1) / (vol * n ** 0.5)).clip(-4, 4)
    f["时刻1"], f["时刻2"] = np.sin(d.ny * np.pi / 12), np.cos(d.ny * np.pi / 12)
    return pd.DataFrame(f).astype("float32"), vol


def dataset(name, end):
    d = hourly.load(name)
    d = d[d.index < end] if end else d
    x, vol = features(d)
    # 下一根开盘时的点差，用过去 60 天同一小时的中位数估
    half = d.half.groupby(d.ny).transform(lambda s: s.shift().rolling(60, min_periods=20).median()).shift(-1)
    y = (d.open.shift(-1 - AHEAD) / d.open.shift(-1) - 1) / (vol * AHEAD ** 0.5)
    info = pd.DataFrame({"y": y.clip(-4, 4), "scale": vol * AHEAD ** 0.5, "cost": 2 * (half + hourly.SLIP), "name": name}, d.index)
    ok = x.notna().all(axis=1) & info.scale.notna()
    return x[ok], info[ok]


def model():
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=2000,
                                         l2_regularization=50, early_stopping=False, random_state=0)


def fit_year(job):
    group, year, end = job
    x, info = map(pd.concat, zip(*(dataset(n, end) for n in hourly.GROUPS[group])))
    old = np.flatnonzero((info.index < pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timedelta(days=5)) & info.y.notna())[::3]
    now = info.index.year == year
    return info[now].assign(p=model().fit(x.values[old], info.y.values[old]).predict(x.values[now]))


def positions(q):
    """预期收益够大才进场，预测反向就离场。"""
    e = (q.p * q.scale).to_numpy()
    go = np.where(np.abs(e) > EDGE * q.cost.to_numpy(), np.sign(e), 0)
    out, way = np.zeros(len(q)), 0
    for i in range(len(q)):
        way = go[i] if go[i] else 0 if way * e[i] < 0 else way
        out[i] = way
    return pd.Series(out, q.index)


def evaluate(group, end):
    last = 2019 if end else LAST[group]
    with ProcessPoolExecutor(4) as pool:
        info = pd.concat(pool.map(fit_year, [(group, y, end) for y in range(FIRST[group], last + 1)]))
    net = []
    for name, q in info.groupby("name"):
        d = hourly.load(name)
        d = d[d.index < end] if end else d
        net.append(hourly.daily(d, hourly.trade(d, positions(q).reindex(d.index).fillna(0))[1]))
    x = pd.concat(net, axis=1, sort=True).mean(axis=1)
    return x[x.index >= f"{FIRST[group]}"]


def friday(end, k="只做多 周五"):
    d = hourly.load("XAUUSD")
    d = d[d.index < end] if end else d
    pos = intraday.library(d)[k][1]
    return hourly.daily(d, hourly.trade(d, pos)[1])


def combine(parts):
    """各部分按过去波动等风险合并，整体 10% 波动。"""
    x = pd.concat(parts, axis=1, sort=True).fillna(0)
    scale = 0.10 / (x.ewm(halflife=60, min_periods=60).std() * 252 ** 0.5).shift(2)
    y = (x * scale.clip(upper=10)).fillna(0).mean(axis=1)
    return (y * (0.10 / (y.ewm(halflife=60, min_periods=60).std() * 252 ** 0.5).shift(2)).clip(upper=3)).fillna(0)


if __name__ == "__main__":
    import fx
    end = None if "--final" in sys.argv else hourly.SEALED
    s = {"机器学习 直盘": evaluate("直盘", end), "机器学习 黄金": evaluate("黄金", end), "黄金周五": friday(end), "黄金一直拿着": friday(end, "一直做多")}
    s["组合D 前三个合并"] = combine([s["机器学习 直盘"], s["机器学习 黄金"], s["黄金周五"]])
    for a, b in ((("2020", "2100"),) if end is None else (("2008", "2014"), ("2014", "2020"))):
        cut = {k: v[(v.index >= a) & (v.index < b)] for k, v in s.items()}
        print(f"\n{a}–{b}，已扣成本")
        print(pd.DataFrame({k: fx.stats(v) for k, v in cut.items() if len(v) > 300}).T.round(3).to_string())
        print(pd.DataFrame({k: 100 * v.groupby(v.index.year).sum() for k, v in cut.items()}).round(1).to_string())
