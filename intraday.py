"""把市面上常见 EA 的思路逐个实现，用小时线检验。python intraday.py 只用封存期以前的数据。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np
import pandas as pd

import hourly


def hold(d, enter, leave):
    """enter 为 ±1 时进场，leave 为真时离场，其他时候保持。"""
    return enter.replace(0, np.nan).where(enter.ne(0), pd.Series(np.where(leave, 0.0, np.nan), d.index)).ffill().fillna(0)


def supertrend(d, atr, k=3):
    mid, hi, lo, c = ((d.high + d.low) / 2).to_numpy(), None, None, d.close.to_numpy()
    band, out = (k * atr).to_numpy(), np.zeros(len(d))
    up, dn, way = -np.inf, np.inf, 1
    for i in range(len(c)):
        if np.isnan(band[i]):
            continue
        up = max(up, mid[i] - band[i]) if way > 0 else mid[i] - band[i]
        dn = min(dn, mid[i] + band[i]) if way < 0 else mid[i] + band[i]
        way = -1 if way > 0 and c[i] < up else 1 if way < 0 and c[i] > dn else way
        out[i] = way
    return pd.Series(out, d.index)


def library(d):
    """{名字: (类别, 仓位)}。所有值只用到该 K 线收盘为止。"""
    c, h, l, out = d.close, d.high, d.low, {}
    ma, ema = lambda n: c.rolling(n).mean(), lambda x, n: x.ewm(span=n, min_periods=n).mean()
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, min_periods=14).mean()
    s = lambda x: np.sign(x).fillna(0)

    # 一、指标类
    for n in (14, 14 * 4):
        tag = "H1" if n == 14 else "H4"
        k = n // 14
        gain, loss = c.diff().clip(lower=0).ewm(alpha=1 / n).mean(), (-c.diff()).clip(lower=0).ewm(alpha=1 / n).mean()
        rsi = 100 * gain / (gain + loss)
        out[f"RSI 超买超卖 {tag}"] = "反转", hold(d, (rsi < 30) * 1.0 - (rsi > 70), (rsi - 50).abs() < 5)
        sto = ((c - l.rolling(n).min()) / (h.rolling(n).max() - l.rolling(n).min())).rolling(3 * k).mean()
        out[f"随机指标 20/80 {tag}"] = "反转", hold(d, (sto < .2) * 1.0 - (sto > .8), (sto - .5).abs() < .1)
        tp = (h + l + c) / 3
        cci = (tp - tp.rolling(n).mean()) / (0.015 * (tp - tp.rolling(n).mean()).abs().rolling(n).mean())
        out[f"CCI ±100 突破 {tag}"] = "趋势", hold(d, (cci > 100) * 1.0 - (cci < -100), cci.abs() < 20)
        z = (c - ma(20 * k)) / c.rolling(20 * k).std()
        out[f"布林带反转 {tag}"] = "反转", hold(d, (z < -2) * 1.0 - (z > 2), z.abs() < .2)
        out[f"布林带突破 {tag}"] = "趋势", hold(d, (z > 2) * 1.0 - (z < -2), z.abs() < .2)
        macd = ema(c, 12 * k) - ema(c, 26 * k)
        out[f"MACD 交叉 {tag}"] = "趋势", s(macd - macd.ewm(span=9 * k).mean())
        out[f"均线 10/30 {tag}"] = "趋势", s(ma(10 * k) - ma(30 * k))
        out[f"均线 50/200 {tag}"] = "趋势", s(ma(50 * k) - ma(200 * k))
        top, bot = lambda m: h.rolling(m).max(), lambda m: l.rolling(m).min()
        a, b = (top(9 * k) + bot(9 * k)) / 2, (top(26 * k) + bot(26 * k)) / 2
        cloud = pd.concat([(a + b) / 2, (top(52 * k) + bot(52 * k)) / 2], axis=1).shift(26 * k)
        out[f"一目均衡 {tag}"] = "趋势", ((c > cloud.max(axis=1)) & (a > b)) * 1.0 - ((c < cloud.min(axis=1)) & (a < b)) * 1.0
        out[f"突破 20 根 {tag}"] = "趋势", hold(d, (c > top(20 * k).shift()) * 1.0 - (c < bot(20 * k).shift()), pd.Series(False, d.index))
        out[f"超级趋势 {tag}"] = "趋势", supertrend(d, atr * k ** 0.5)
    for n in (24 * 5, 24 * 20, 24 * 60):
        out[f"动量 {n // 24}日"] = "趋势", s(c - c.shift(n))
    body, up, dn = (c - d.open).abs(), h - pd.concat([c, d.open], axis=1).max(axis=1), pd.concat([c, d.open], axis=1).min(axis=1) - l
    pin = ((dn > 2.5 * body) & (dn > 2 * up) & (h - l > atr)) * 1.0 - ((up > 2.5 * body) & (up > 2 * dn) & (h - l > atr)) * 1.0
    fade = lambda x, n: x.replace(0, np.nan).ffill(limit=n - 1).fillna(0)
    out["锤子线 持有8小时"] = "形态", fade(pin, 8)
    jump = (c - d.open) / atr.shift()
    out["暴涨暴跌后反做 6小时"] = "形态", fade((jump < -3) * 1.0 - (jump > 3), 6)
    out["暴涨暴跌后追 6小时"] = "形态", fade((jump > 3) * 1.0 - (jump < -3), 6)

    # 二、时段类
    day = d.groupby("day")
    inside = lambda hour, a, b: (hour >= a) & (hour < b) if a < b else (hour >= a) | (hour < b)
    span = lambda x, mask, f: x.where(mask).groupby(d.day).transform(f)  # 只在时段结束后使用
    asia = inside(d.ny, 19, 2) | (d.ny == 2)
    ahi, alo = span(h, asia, "max"), span(l, asia, "min")
    for name, a, b, end in (("伦敦开盘突破", 3, 7, 16), ("纽约开盘突破", 8, 11, 16)):
        late = inside(d.ny, a, b)
        go = ((c > ahi) & late) * 1.0 - ((c < alo) & late) * 1.0
        busy = inside(d.ny, a, end)
        first = go.replace(0, np.nan).groupby(d.day).ffill()  # 当天只跟第一次方向之后的最新突破
        out[f"{name} 破亚洲区间"] = "时段", first.where(busy, 0).fillna(0)
        out[f"{name} 反做"] = "时段", -first.where(busy, 0).fillna(0)
    prev = day.agg(hi=("high", "max"), lo=("low", "min"), op=("open", "first"), cl=("close", "last")).shift(1)
    yhi, ylo = d.day.map(prev.hi), d.day.map(prev.lo)
    go = (c > yhi) * 1.0 - (c < ylo) * 1.0
    today = ~inside(d.ny, 16, 17)
    out["破昨日高低点 收盘平"] = "时段", go.replace(0, np.nan).groupby(d.day).ffill().where(today, 0).fillna(0)
    out["破昨日高低点 反做"] = "时段", -out["破昨日高低点 收盘平"][1]
    for a, b in ((17, 2), (18, 1)):
        night = inside(d.ny, a, b)
        for k in (1.0, 2.0):
            z = (c - ma(20)) / c.rolling(20).std()
            out[f"夜盘剥头皮 {a}-{b}点 {k:.0f}倍"] = "夜盘", hold(d, ((z < -k) * 1.0 - (z > k)).where(night, 0), (z.abs() < .2) | ~night).where(night, 0)
        out[f"夜盘反做白天涨跌 {a}-{b}点"] = "夜盘", -s(c - c.shift(12)).where(d.ny == a).ffill().where(night, 0).fillna(0)
    opened = day.open.transform("first")
    for a, b in ((10, 16), (12, 16), (14, 16)):
        lead = s(c - opened).where(d.ny == a - 1).groupby(d.day).ffill()
        out[f"日内动量 {a}-{b}点跟随"] = "时段", lead.where(inside(d.ny, a - 1, b - 1), 0).fillna(0)
    fix = s(c - c.shift(2)).where(d.ldn == 15).ffill(limit=6)
    out["伦敦定盘后反做"] = "时段", -fix.where(inside(d.ldn, 15, 20), 0).fillna(0)
    for name, a, b in (("亚洲", 18, 2), ("伦敦上午", 2, 7), ("纽约", 7, 12), ("纽约下午", 12, 16)):
        # 收盘时持仓，下一根开盘成交，所以提前一小时
        flat = pd.Series(np.where(inside(d.ny, a, b), 1.0, 0.0), d.index)
        out[f"只做多 {name}时段"] = "时段漂移", flat
        out[f"只做空 {name}时段"] = "时段漂移", -flat
    for i, name in enumerate(("周一", "周二", "周三", "周四", "周五")):
        flat = (d.day.dt.dayofweek == i) * 1.0
        out[f"只做多 {name}"] = "时段漂移", flat
    out["一直做多"] = "基准", pd.Series(1.0, d.index)
    return out


def run(name, start=None, end=hourly.SEALED):
    d = hourly.load(name)
    d = d[d.index < end] if end else d
    rows = {}
    for key, (kind, pos) in library(d).items():
        gross, net, held = hourly.trade(d, pos)
        turns = held.diff().abs()
        rows[key] = kind, hourly.daily(d, gross), hourly.daily(d, net), turns.sum() / 2, gross.sum()
    return name, rows


def study(end=hourly.SEALED, start="2005-01-01"):
    names = [n for g in hourly.GROUPS.values() for n in g]
    with ProcessPoolExecutor(4) as pool:
        got = dict(pool.map(run, names, [None] * len(names), [end] * len(names)))
    return got


def sharpe(x):
    x = x[x.ne(0).cumsum() > 0]
    return x.mean() / x.std() * 252 ** 0.5 if len(x) > 60 and x.std() else 0.0


def summary(got, since, until):
    rows, series = [], {}
    for group, names in hourly.GROUPS.items():
        for key in got[names[0]]:
            cut = lambda k: pd.concat([got[n][key][k] for n in names], axis=1, sort=True).mean(axis=1)[lambda x: (x.index >= since) & (x.index < until)]
            g, n = cut(1), cut(2)
            series[group, key] = n
            t = sharpe(n) * (len(n) / 252) ** 0.5
            years = [sharpe(x) for _, x in n.groupby(n.index.year) if len(x) > 60]
            rows.append([group, key, got[names[0]][key][0], sharpe(n), sharpe(g),
                         1e4 * sum(got[x][key][4] for x in names) / max(sum(got[x][key][3] for x in names), 1),
                         np.mean([y > 0 for y in years]), t, 2 * NormalDist().cdf(-abs(t))])
    d = pd.DataFrame(rows, columns=["市场", "策略", "类别", "净夏普", "毛夏普", "每趟毛利bp", "盈利年份", "t", "p"])
    order = d.p.rank(method="first")
    good = d.p <= 0.10 * order / len(d)
    d["过FDR"] = (order <= order[good].max()) if good.any() else False
    return d, series


if __name__ == "__main__":
    got = study()
    d, _ = summary(got, "2005-01-01", hourly.SEALED)
    d.to_pickle(hourly.CACHE / "intraday.pkl")
    print(f"{len(d)} 项检验，2019 年以前，已扣真实点差、佣金和隔夜")
    print("扣成本后最好的 25 项\n" + d.sort_values("净夏普", ascending=False).head(25).round(3).to_string(index=False))
    print("\n不算成本时最好的 25 项\n" + d.sort_values("毛夏普", ascending=False).head(25).round(3).to_string(index=False))
