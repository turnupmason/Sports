"""快线：10 个货币对的 5 分钟线，用树模型预测之后 1、2、4、8 小时的涨跌，四个预测取平均，预期收益超过来回成本 2 倍才进场，预测反向就离场。
每年只用以前的数据训练。
python fast.py prepare          整理数据和特征
python fast.py fit 2015 2019    训练并预测这些年份
python fast.py report 2015 2019 成绩"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

import minute
from hourly import SLIP, SWAP

DIR = minute.CACHE / "fast"
AHEAD = (12, 24, 48, 96)   # 预测之后几根 5 分钟线
EDGE = 2.0
CURRENCIES = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]


def bars(job):
    name, years = job
    return name, five(minute.load(name, years))


def five(d):
    mid = (d.bc + d.ac) / 2
    g = d.groupby(d.index.floor("5min"))
    return pd.DataFrame({"mid": mid.groupby(d.index.floor("5min")).last(), "hi": (g.bh.max() + g.ah.max()) / 2, "lo": (g.bl.min() + g.al.min()) / 2, "bo": g.bo.first(), "ao": g.ao.first()})


def features(raw):
    """raw: {品种: 5 分钟线}。产出 (品种, 特征表, 交易信息表)。特征只用到这根线收盘为止。"""
    index = pd.DatetimeIndex([]).tz_localize("UTC")
    for x in raw.values():
        index = index.union(x.index)
    raw = {n: x.reindex(index) for n, x in raw.items()}
    mid = {n: x.mid.ffill(limit=6) for n, x in raw.items()}
    logs = pd.DataFrame({n: np.log(x) for n, x in mid.items()})
    # 由 10 个货币对反推 8 种货币各自的强弱
    split = np.linalg.pinv(np.array([[(n[:3] == c) - (n[3:] == c) + 0.0 for c in CURRENCIES] for n in logs]))
    power = {k: pd.DataFrame((logs - logs.shift(k)).fillna(0).to_numpy() @ split.T, index, CURRENCIES) for k in (1, 3, 12, 48, 288)}
    ny, ldn, tky = (index.tz_convert(z) for z in ("America/New_York", "Europe/London", "Asia/Tokyo"))
    day = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
    for q, (n, x) in enumerate(raw.items()):
        m = mid[n]
        s = np.log(m).diff()
        v = s.ewm(halflife=2000, min_periods=2000).std()
        f = {f"涨跌{k}": np.log(m / m.shift(k)) / (v * k ** 0.5) for k in (1, 2, 3, 6, 12, 24, 48, 96, 288, 1440)}
        for k, p in power.items():
            f[f"基础币{k}"], f[f"报价币{k}"] = p[n[:3]] / (v * k ** 0.5), p[n[3:]] / (v * k ** 0.5)
            f[f"偏离{k}"] = (logs[n] - logs[n].shift(k) - p[n[:3]] + p[n[3:]]) / (v * k ** 0.5)
        f |= {"纽约": ny.hour * 60 + ny.minute, "伦敦": ldn.hour * 60 + ldn.minute, "东京": tky.hour * 60 + tky.minute, "星期": ny.dayofweek}
        f |= {"波动1小时": s.rolling(12, min_periods=6).std() / v, "波动半天": s.rolling(144, min_periods=50).std() / v}
        hi, lo = x.hi.rolling(288, min_periods=100).max(), x.lo.rolling(288, min_periods=100).min()
        f |= {"区间位置": (m - lo) / (hi - lo), "点差": (x.ao - x.bo) / m / v, "美元方向": float(minute.usd(n)), "品种": float(q)}
        op = (x.bo + x.ao) / 2
        half = (x.ao - x.bo) / 2 / op
        clock = ny.hour * 60 + ny.minute
        info = pd.DataFrame({"pair": n, "v": v, "op": op, "half": half, "day": day, "ny": clock, "year": ny.year,
                             # 下一根的点差，用过去 60 天同一时刻的中位数估
                             "expect": half.groupby(clock).transform(lambda z: z.shift().rolling(60, min_periods=20).median()).shift(-1)}, index)
        later = op.bfill(limit=3)
        for h in AHEAD:
            info[f"y{h}"] = ((later.shift(-1 - h) / later.shift(-1) - 1) / (v * h ** 0.5)).clip(-4, 4)
        keep = x.mid.notna() & v.notna()
        yield n, pd.DataFrame(f, index).astype("float32")[keep], info[keep]


def prepare(last):
    DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        raw = dict(pool.map(bars, [(n, range(2012, last + 1)) for n in minute.PAIRS]))
    x, info = [], []
    for _, f, i in features(raw):
        x.append(f.to_numpy())
        info.append(i)
    np.save(DIR / "x.npy", np.concatenate(x))
    pd.concat(info).to_pickle(DIR / "info.pkl")


def model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=3000,
                                         l2_regularization=50, early_stopping=False, random_state=0)


def fit(job):
    year, h = job
    x, info = np.load(DIR / "x.npy", mmap_mode="r"), pd.read_pickle(DIR / "info.pkl")[["year", f"y{h}"]]
    y = info[f"y{h}"].to_numpy()
    old = np.flatnonzero((info.index < pd.Timestamp(f"{year - 1}-12-28", tz="UTC")) & np.isfinite(y))
    old = old[np.random.default_rng(0).random(len(old)) < 0.2]
    now = np.flatnonzero(info.year.to_numpy() == year)
    np.save(DIR / f"p_{year}_{h}.npy", model().fit(np.asarray(x[old]), y[old]).predict(np.asarray(x[now])).astype("float32"))


@njit(cache=True)
def path(e, cost, open_now):
    way, out = 0.0, np.zeros(len(e))
    for i in range(len(e)):
        if open_now[i] and abs(e[i]) > EDGE * cost[i]:
            way = np.sign(e[i])
        elif open_now[i] and way * e[i] < 0:
            way = 0.0
        out[i] = way
    return out


def book(info, p, slip=SLIP, delay=0, scale=0.01, cap=5):
    """info 和预测 p[h] 逐行对应。返回每个品种的每日净收益、毛收益和总趟数；仓位是 scale / 日波动，上限 cap 倍。"""
    net, gross, trips = {}, {}, 0
    for name, ix in info.groupby("pair", sort=False).indices.items():
        q = info.iloc[ix]
        v = q.v.to_numpy()
        e = np.mean([p[h][ix] for h in AHEAD], axis=0) * v * 24 ** 0.5
        cost = 2 * (q.expect.to_numpy() + slip)
        # 换日前后点差大，纽约 16:25–18:30 不动仓位
        pos = path(e.astype(float), np.nan_to_num(cost, nan=1.0), ((q.ny < 985) | (q.ny >= 1110)).to_numpy() & np.isfinite(cost))
        held = np.r_[np.zeros(1 + delay), pos[:len(pos) - 1 - delay]]
        op = q.op.ffill()
        step = (op.shift(-1) / op - 1).to_numpy().copy()
        step[np.append(np.diff(q.index.tz_localize(None).to_numpy()) > np.timedelta64(4, "D"), True)] = 0
        unit = np.minimum(scale / (v * 288 ** 0.5), cap)
        turn = np.abs(np.diff(np.r_[0, held]))
        night = (q.day != q.day.shift()).to_numpy() * q.day.diff().dt.days.clip(1, 3).fillna(0).to_numpy()
        g = np.nan_to_num(held * step * unit)
        half = q.half.fillna(q.expect).fillna(1e-4).to_numpy()
        x = g - turn * (half + slip) * unit - np.abs(held) * night * SWAP * unit
        net[name], gross[name] = (pd.Series(np.nan_to_num(z), q.day.to_numpy()).groupby(level=0).sum() for z in (x, g))
        trips += turn.sum() / 2
    return pd.DataFrame(net).fillna(0), pd.DataFrame(gross).fillna(0), trips


def predictions(first, last):
    info = pd.read_pickle(DIR / "info.pkl")
    p = {h: np.full(len(info), np.nan, "float32") for h in AHEAD}
    for y in range(first, last + 1):
        now = np.flatnonzero(info.year.to_numpy() == y)
        for h in AHEAD:
            p[h][now] = np.load(DIR / f"p_{y}_{h}.npy")
    ok = np.isfinite(p[AHEAD[0]])
    return info[ok], {h: z[ok] for h, z in p.items()}


def sharpe(x):
    return x.mean() / x.std() * 252 ** 0.5 if x.std() > 0 else 0.0


def report(first, last):
    info, p = predictions(first, last)
    for label, kw in (("正常成本", {}), ("晚 5 分钟成交", {"delay": 1}), ("佣金滑点 0.5bp", {"slip": 0.5e-4})):
        net, gross, trips = book(info, p, **kw)
        x = net.mean(axis=1)
        level = (x * 0.10 / (x.std() * 252 ** 0.5)).cumsum()
        print(f"{label}：净夏普 {sharpe(x):+.2f}（t={sharpe(x) * (len(x) / 252) ** 0.5:.1f}），毛 {sharpe(gross.mean(axis=1)):+.2f}，{trips:.0f} 趟，每趟净 {1e4 * net.sum().sum() / trips:+.2f}"
              f"，按 10% 波动最大回撤 {(level - level.cummax()).min():.0%}")
        print("   每年", " ".join(f"{y}:{sharpe(v):+.1f}" for y, v in x.groupby(x.index.year) if len(v) > 50), "｜", " ".join(f"{n}:{sharpe(net[n]):+.1f}" for n in net))


if __name__ == "__main__":
    what, *years = sys.argv[1:]
    years = list(map(int, years))
    if what == "prepare":
        prepare(*years)
    elif what == "fit":
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(fit, [(y, h) for y in range(years[0], years[1] + 1) for h in AHEAD]))
    else:
        report(*years)
