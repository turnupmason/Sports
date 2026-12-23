"""快线改成限价单进出，能不能省下点差。点差按 tastyfx 官网最低点差乘 1.3 估。
每根 5 分钟线收盘后，在买价（卖价）挂单，只挂一根线；对手价要打穿挂单价才算成交。
python limit.py 2015 2019    四种写法和市价单比；写法只看 2015–2019 年挑"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

import deep
import fast
import minute
from hourly import SWAP

# 点；官网 2026-12 的最低点差，EURJPY、GBPJPY 官网没列，是估的
SPREAD = {"EURUSD": 0.8, "GBPUSD": 1.0, "USDJPY": 0.8, "AUDUSD": 1.0, "USDCAD": 1.5, "USDCHF": 1.5, "NZDUSD": 1.6, "EURJPY": 1.5, "GBPJPY": 2.5, "EURGBP": 1.0}
WIDER, SLIP = 1.3, 0.1e-4
PATIENCE = 12  # 离场挂单 12 根线没成交就市价走


def tasty(info):
    """点差不低于 tastyfx 的估计值，给 fast.book 用，佣金填 0，滑点用 SLIP。"""
    unit = np.where(info.pair.str.endswith("JPY"), 0.01, 0.0001)
    floor = WIDER * info.pair.map(SPREAD).to_numpy() * unit / 2 / info.op.to_numpy()
    return info.assign(half=info.half.clip(lower=floor), expect=info.expect.clip(lower=floor))


@njit(cache=True)
def trade(e, cost, half, op, cl, hi, lo, free, gap, nights, unit, enter, leave, edge):
    """enter、leave：1 是限价，0 是市价。返回每根线的净收益和成交趟数。价格都是中间价，half 是点差的一半（比例）。"""
    n, way, size, wait, trips = len(e), 0.0, 0.0, 0, 0
    out = np.zeros(n)
    for i in range(n - 1):
        j = i + 1  # i 收盘定，j 这根线里成交；op[j] 到 op[j+1] 的盈亏记在 j
        if gap[i]:
            continue
        end = op[j] if j + 1 >= n or gap[j] else op[j + 1]
        half_i = half[i]
        was, fee, move = way, 0.0, way * (end / op[j] - 1)
        if way != 0:
            out[j] -= size * nights[j] * SWAP
        want = way
        if free[i] and abs(e[i]) > edge * cost[i]:
            want = np.sign(e[i])
        elif free[i] and way * e[i] < 0:
            want = 0.0
        wait = wait + 1 if want != way and way != 0 else 0
        if want != way and free[i]:
            side = want if way == 0 else -way  # 先平后开，反手的开仓等下一根线
            quote = cl[i] * (1 - side * half_i)
            limit = enter if way == 0 else leave and wait <= PATIENCE
            if limit:
                hit = lo[j] * (1 + half_i) < quote if side > 0 else hi[j] * (1 - half_i) > quote
                if hit:
                    paid = min(quote, op[j] * (1 + half_i)) if side > 0 else max(quote, op[j] * (1 - half_i))
            else:
                hit, paid = True, op[j] * (1 + side * (half_i + SLIP))
            if hit:
                if way == 0:
                    way, size, trips = want, unit[i], trips + 1
                    move = way * (end / paid - 1)
                else:
                    move, way = was * (paid / op[j] - 1), 0.0
                wait = 0
        out[j] += size * move
    return out, trips


def bars():
    f = fast.DIR / "bars.pkl"
    if not f.exists():
        with ProcessPoolExecutor(4) as pool:
            pd.to_pickle(dict(pool.map(fast.bars, [(n, range(2012, 2027)) for n in minute.PAIRS])), f)
    return pd.read_pickle(f)


def run(info, p, raw, enter, leave, edge):
    net, trips = {}, 0
    for name, ix in info.groupby("pair", sort=False).indices.items():
        q, r = info.iloc[ix], raw[name].reindex(info.index[ix])
        v, op = q.v.to_numpy(), q.op.fillna(r.mid).to_numpy()
        e = np.mean([p[h][ix] for h in fast.AHEAD], axis=0).astype(float) * v * 24 ** 0.5
        floor = WIDER * SPREAD[name] * (0.01 if name[3:] == "JPY" else 0.0001) / 2 / op
        half = np.maximum(q.expect.to_numpy(), floor)
        free = ((q.ny < 985) | (q.ny >= 1110)).to_numpy() & np.isfinite(half)
        gap = np.append(np.diff(q.index.tz_localize(None).to_numpy()) > np.timedelta64(4, "D"), True)
        nights = (q.day != q.day.shift()).to_numpy() * q.day.diff().dt.days.clip(1, 3).fillna(0).to_numpy()
        unit = np.minimum(0.002 / (v * 288 ** 0.5), 1.0)
        half = np.nan_to_num(half, nan=1e-3)
        x, k = trade(e, 2 * (half + SLIP), half, op, r.mid.to_numpy(), r.hi.to_numpy(), r.lo.to_numpy(), free, gap, nights.astype(float), unit, enter, leave, edge)
        net[name] = pd.Series(x, q.day.to_numpy()).groupby(level=0).sum()
        trips += k
    return pd.DataFrame(net).fillna(0), trips


if __name__ == "__main__":
    first, last = map(int, sys.argv[1:3])
    raw = bars()
    info, tree = fast.predictions(first, last)
    _, net_ = deep.predictions("表格", first, last)
    p = {h: (tree[h] + net_[h]) / 2 for h in tree}
    for label, a in (("市价进出", (0, 0, 2.0)), ("限价进、市价出", (1, 0, 2.0)), ("限价进出", (1, 1, 2.0)), ("限价进、市价出，门槛 1", (1, 0, 1.0)), ("限价进出，门槛 1", (1, 1, 1.0))):
        net, trips = run(info, p, raw, *a)
        x = net.sum(axis=1)
        print(f"{label}：夏普 {fast.sharpe(x):+.2f}，2 倍仓位年化 {2 * x.mean() * 252:+.1%}，{trips} 趟，每年", " ".join(f"{y}:{fast.sharpe(z):+.1f}" for y, z in x.groupby(x.index.year) if len(z) > 50), flush=True)
