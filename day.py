"""美股日内策略，SPY 和 QQQ 的 1 分钟线（Alpaca 全市场数据，2016 年起）。能做多也能做空，收盘前全平。
收盘价定信号，下一分钟开盘成交，每边成本 0.5bp（点差加滑点，没有佣金）。
python day.py           2016–2021 全部规则
python day.py --final   2022 年以后，只开挑选期过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import fx

COST = 0.5e-4
SEALED = "2022-01-01"
FRAMES = (1, 5, 10, 15, 30)


class Day:
    """每行一天，每列一分钟（390 列）。"""
    def __init__(self, name, start, end):
        d = pd.read_pickle(fx.CACHE / "us" / f"{name}.pkl")
        d = d[(d.index >= pd.Timestamp(start, tz="America/New_York")) & (d.index < pd.Timestamp(end, tz="America/New_York"))]
        day, minute = d.index.normalize(), d.index.hour * 60 + d.index.minute - 570
        t = {k: pd.Series(d[k].to_numpy(), [day, minute]).unstack().reindex(columns=range(390)) for k in "ohlcv"}
        full = t["c"].notna().sum(axis=1) > 380  # 半天市不做
        t = {k: v[full] for k, v in t.items()}
        self.c = t["c"].ffill(axis=1).bfill(axis=1).to_numpy()
        self.o, self.h, self.l = (t[k].to_numpy().copy() for k in "ohl")
        for x in (self.o, self.h, self.l):
            x[np.isnan(x)] = np.c_[self.c[:, :1], self.c[:, :-1]][np.isnan(x)]
        self.v = t["v"].fillna(0).to_numpy()
        self.days = t["c"].index.tz_localize(None)
        self.before = np.r_[np.nan, self.c[:-1, -1]]  # 昨收
        typical = (self.h + self.l + self.c) / 3
        self.vwap = np.cumsum(typical * self.v, 1) / np.maximum(np.cumsum(self.v, 1), 1)
        self.vol = pd.Series(self.c[:, -1]).pct_change().rolling(14).std().shift().to_numpy()

    def result(self, want, cost=COST):
        """want[天, 分]：这一分钟收盘时想要的仓位，下一分钟开盘成交，最后一分钟收盘平。返回每天的收益。"""
        held = np.c_[np.zeros(len(want)), np.nan_to_num(want[:, :-1])]
        step = np.c_[self.o[:, 1:], self.c[:, -1]] / self.o - 1
        turn = np.abs(np.diff(np.c_[np.zeros(len(held)), held, np.zeros(len(held))], axis=1)).sum(1)
        return pd.Series((held * step).sum(1) - turn * cost, self.days), turn.mean() / 2


def every(x, k):
    """只在每 k 分钟收线时更新，中间保持。"""
    x = x.copy()
    at = np.arange(x.shape[1]) // k * k - 1 + (np.arange(x.shape[1]) % k == k - 1) * k
    return np.where(at >= 0, x[:, np.maximum(at, 0)], 0)


def carry(enter, leave):
    """enter 非零就持有该方向，leave 为真就空仓，其余保持。"""
    out, now = np.zeros(enter.shape), np.zeros(len(enter))
    for m in range(enter.shape[1]):
        now = np.where(enter[:, m] != 0, enter[:, m], np.where(leave(m, now), 0, now))
        out[:, m] = now
    return out


def once(way, start, stop, d, target=None):
    """start 分钟起按 way 方向进场，只做一次；收盘价碰到 stop 或 target 就走。"""
    out, live = np.zeros(d.c.shape), way != 0
    for m in range(start, 390):
        c = d.c[:, m]
        live = live & ~(way * (c - stop) < 0)
        if target is not None:
            live = live & ~(way * (c - target) > 0)
        out[:, m] = way * live
    return out


def rules(d):
    n, m = d.c.shape
    first = d.o[:, :1]
    out = {}
    for k in FRAMES:
        hi, lo = d.h[:, :k].max(1), d.l[:, :k].min(1)
        way = np.sign(d.c[:, k - 1] - d.o[:, 0])
        stop = np.where(way > 0, lo, hi)
        out[f"开盘{k}分钟方向，止损在另一头"] = once(way, k - 1, stop, d)
        out[f"开盘{k}分钟方向，10 倍止盈"] = once(way, k - 1, stop, d, d.c[:, k - 1] + way * 10 * np.abs(d.c[:, k - 1] - stop))
        up, dn = d.c > hi[:, None], d.c < lo[:, None]
        up[:, :k], dn[:, :k] = False, False
        out[f"突破开盘{k}分钟高低点"] = carry(up * 1.0 - dn * 1.0, lambda i, now: np.zeros(n, bool))
        out[f"假突破开盘{k}分钟反着做"] = -out[f"突破开盘{k}分钟高低点"]
    for k in FRAMES:
        side = every(np.sign(d.c - d.vwap), k)
        out[f"均价线上多下空 {k}分"] = side
        out[f"均价线反着做 {k}分"] = -side
        p = pd.DataFrame(np.log(d.c).ravel())  # 指标跨天连续算
        fast, slow = (p.ewm(span=s * k).mean().to_numpy().reshape(n, m) for s in (9, 21))
        out[f"均线 9/21 {k}分"] = every(np.sign(fast - slow), k)
        z = ((p - p.rolling(20 * k).mean()) / p.rolling(20 * k).std()).to_numpy().reshape(n, m)
        out[f"布林带 2 倍反转 {k}分"] = every(carry(np.where(z > 2, -1.0, np.where(z < -2, 1.0, 0.0)), lambda i, now, z=z: now * z[:, i] > 0), k)
        out[f"布林带 2 倍追突破 {k}分"] = every(carry(np.where(z > 2, 1.0, np.where(z < -2, -1.0, 0.0)), lambda i, now, z=z: now * z[:, i] < 0), k)
    # 噪音区（Zarattini、Aziz、Barbon 2024）：离开盘的距离超过过去 14 天同一分钟的平均才顺势做，跌回均价线或边界就走
    noise = pd.DataFrame(np.abs(d.c / first - 1)).rolling(14).mean().shift().to_numpy()
    base = np.nan_to_num(d.before, nan=first[0, 0])[:, None]
    top, low = np.maximum(first, base) * (1 + noise), np.minimum(first, base) * (1 - noise)
    for k in (5, 15, 30):
        at = np.arange(m) % k == k - 1
        enter = np.where(at & (d.c > np.maximum(top, d.vwap)), 1.0, np.where(at & (d.c < np.minimum(low, d.vwap)), -1.0, 0.0))
        out[f"噪音区突破 {k}分"] = carry(enter, lambda i, now, at=at: at[i] & (((now > 0) & (d.c[:, i] < np.maximum(top, d.vwap)[:, i])) | ((now < 0) & (d.c[:, i] > np.minimum(low, d.vwap)[:, i]))))
    gap = np.nan_to_num((d.o[:, 0] / d.before - 1) / d.vol)
    none = np.full(n, np.nan)
    for g in (0.3, 0.7):
        big = np.where(np.abs(gap) > g, np.sign(gap), 0)
        out[f"缺口大于 {g} 倍波动，赌回补"] = once(-big, 0, none, d, d.before)
        out[f"缺口大于 {g} 倍波动，顺着追"] = once(big, 0, none, d)
    early = np.sign(d.c[:, 29] / np.nan_to_num(d.before, nan=1) - 1)
    out["头半小时定尾盘半小时"] = np.where(np.arange(m) >= 359, early[:, None], 0)
    out["全天方向定尾盘半小时"] = np.where(np.arange(m) >= 359, np.sign(d.c[:, 358] / np.nan_to_num(d.before, nan=1) - 1)[:, None], 0)
    out["白天一直持有（对照）"] = np.ones((n, m))
    return out


def hedge(a, b):
    """多空对冲：QQQ 比 SPY 今天多涨了就空 QQQ 多 SPY，反之亦然，各一半本金，回到零就平。"""
    days = a.days.intersection(b.days)
    ia, ib = a.days.get_indexer(days), b.days.get_indexer(days)
    apart = (b.c[ib] / b.o[ib][:, :1] - 1) - (a.c[ia] / a.o[ia][:, :1] - 1)
    noise = pd.DataFrame(np.abs(apart)).rolling(14).mean().shift().to_numpy()
    out = {}
    for k in (5, 15, 30):
        way = every(np.where(np.isnan(noise), 0, np.where(apart > 2 * noise, -1.0, np.where(apart < -2 * noise, 1.0, 0.0))), k)
        w = carry(way, lambda i, now: now * apart[:, i] > 0)
        for label, s in (("对冲：QQQ 和 SPY 差距收敛", 1), ("对冲：QQQ 和 SPY 差距扩大", -1)):
            parts = []
            for d, ix, side in ((b, ib, 0.5 * s), (a, ia, -0.5 * s)):
                full = np.zeros(d.c.shape)
                full[ix] = side * w
                parts.append(d.result(full))
            out[f"{label} {k}分"] = (parts[0][0].add(parts[1][0], fill_value=0), parts[0][1])
    return out


def sharpe(x):
    return x.mean() / x.std() * 252 ** 0.5 if x.std() > 0 else 0.0


def run(start, end):
    d = {k: Day(k, start, end) for k in ("SPY", "QQQ")}
    rows = {}
    for name, x in d.items():
        for k, want in rules(x).items():
            net, trips = x.result(want)
            rows[f"{name} {k}"] = (net, x.result(want, 0)[0], trips)
    for k, (net, trips) in hedge(d["SPY"], d["QQQ"]).items():
        rows[k] = (net, net + trips * 2 * COST, trips)
    return rows


def show(rows, only=None):
    t = pd.DataFrame({k: {"净夏普": sharpe(n), "毛夏普": sharpe(g), "年化": n.mean() * 252, "波动": n.std() * 252 ** 0.5, "每天趟数": trips, "t": sharpe(n) * (len(n) / 252) ** 0.5,
                          "前半": sharpe(n[:len(n) // 2]), "后半": sharpe(n[len(n) // 2:])} for k, (n, g, trips) in rows.items()}).T
    return (t.loc[only] if only else t.sort_values("净夏普", ascending=False)).round(3)


if __name__ == "__main__":
    t = show(run("2016-01-01", SEALED))
    print(f"{len(t)} 条规则，2016–2021，净夏普大于 0 的 {(t.净夏普 > 0).sum()} 条，毛夏普大于 0 的 {(t.毛夏普 > 0).sum()} 条")
    print(t.head(25).to_string())
    good = list(t.index[(t.t > 2) & (t.前半 > 0) & (t.后半 > 0)])
    if "--final" in sys.argv:
        print("\n2022 年以后\n" + show(run(SEALED, "2027-01-01"), good).to_string())
