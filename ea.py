"""EA 用的规则，和 MultiStrategy.mq5 逐行对应。python ea.py 回测两种模式。"""

import numpy as np
import pandas as pd

import deep
import fast
import fx
import hourly
import portfolio

BARS, HALF = 253, 30
DECAY = 0.5 ** (np.arange(BARS - 1)[::-1] / HALF)
DECAY /= DECAY.sum()
SHARE = 3 ** -0.5  # 三条腿互不相关，各占目标波动的 1/√3，合起来就是目标波动
# 快线每个货币对的仓位 = 方向 × 0.002 / 日波动，上限 1 倍本金。倍数按 2015–2019 年的波动定，之后不改
FAST_DAY, FAST_CAP = 0.002, 1.0
EM = {"MXN": ("DEXMXUS", True, "IR3TIB01MXM156N", 8.0), "ZAR": ("DEXSFUS", True, "IR3TIB01ZAM156N", 12.0)}


def risk(w, r):
    return np.sqrt(DECAY @ (r @ w) ** 2)


def targets(close, carry, is_fx, hold=False):
    """close: 最近 253 根日线收盘（行=天）。carry: 每个品种做多一年净收的利息，只有外汇用。返回占本金的目标仓位，不含快线。"""
    r = np.diff(np.log(close), axis=0)
    vol = np.sqrt(DECAY @ r ** 2)
    n = max(is_fx.sum(), 1)
    rank = np.array([(carry[is_fx] < c).sum() + ((carry[is_fx] == c).sum() + 1) / 2 for c in carry])
    lend = ((rank - (n + 1) / 2) / (n / 2) + np.clip(carry * 50, -2, 2) / 2) / 2
    total = np.zeros(len(carry))
    for signal in (np.where(is_fx, 0 if hold else lend, 0), np.where(is_fx, 0, 1.0)):  # 外汇利差；做多股指和黄金
        w = signal / vol
        if risk(w, r) > 0:
            total += w * fx.TARGET_VOL / fx.DAYS ** 0.5 / risk(w, r) * (1 if hold else SHARE)
    return total * min(1, fx.MAX_GROSS / np.abs(total).sum())


def panel(hold=False, gold=None):
    if gold is None:
        gold = hourly.load("XAUUSD")
        gold = gold[gold.ny == 11].close  # 纽约中午价，和汇率同一时刻
        gold.index = gold.index.tz_convert("America/New_York").normalize().tz_localize(None)
    price = pd.DataFrame({c: fx.fred(s).dropna().reindex(gold.index, method="ffill") for c, (s, *_) in portfolio.INDEX.items()} | {"黄金": gold})
    fx.PAIRS |= EM
    fx.LONG_RATE |= dict.fromkeys(EM, "IRLTLT01USM156N")
    pair, carry, _ = fx.load()
    if not hold:
        price = pd.concat([pair.reindex(gold.index, method="ffill"), price], axis=1)
    return price.dropna(), carry.reindex(gold.index, method="ffill")


def backtest(swap_markup, index_markup, hold_only=False, gold=None):
    """不含快线的部分。"""
    price, carry = panel(hold_only, gold)
    carry = carry.reindex(price.index)
    is_fx = np.array([c in carry for c in price])
    c = carry.reindex(columns=price.columns).fillna(0).to_numpy()
    p, w, now = price.to_numpy(), np.zeros(price.shape), np.zeros(price.shape[1])
    for i in range(BARS - 1, len(p)):
        if i % 5 == 0:
            t = targets(p[i - BARS + 1:i + 1], c[i], is_fx, hold_only)
            now = np.where(np.abs(t - now) > fx.BUFFER * np.abs(t).mean(), t, now)
        w[i] = now
    held = pd.DataFrame(w, price.index, price.columns).shift(2).fillna(0)
    gap = pd.Series(price.index, price.index).diff().dt.days / 365
    jpy = carry["JPY"] + fx.fred(fx.USD_RATE).shift(1, freq="MS").reindex(price.index, method="ffill") / 100
    usd = jpy - carry["JPY"]
    hold = carry.assign(**{"纳指": 0.008 - usd, "日经": 0.018 - jpy, "黄金": -usd})[price.columns]
    markup = np.where(is_fx, swap_markup, index_markup)
    round_trip = {k: v[3] for k, v in (fx.PAIRS | portfolio.INDEX).items()} | {"黄金": 3.0}
    fee = np.array([round_trip[k] / 2e4 for k in price])
    x = (held * price.pct_change()).sum(axis=1) + ((held * hold.shift(1)).sum(axis=1) - (held.abs() * markup).sum(axis=1)) * gap \
        - (held.diff().abs() * fee).sum(axis=1)
    return x.fillna(0), held


def quick(**kw):
    """快线（树和表格网络平均）按 EA 的固定仓位算的每日净收益，占本金。"""
    info, p = fast.predictions(2015, 2026)
    net = deep.predictions("表格", 2015, 2026)[1]
    p = {h: (p[h] + net[h]) / 2 for h in p}
    x = fast.book(info, p, scale=FAST_DAY, cap=FAST_CAP, **kw)[0].sum(axis=1)
    return x.groupby(x.index + pd.offsets.BusinessDay(0)).sum()


def halts(x, limit=portfolio.STOP):
    """从高点回撤超过 limit 的次数，每次都假设第二天从新高点重新开始。"""
    out, level, peak = [], 1.0, 1.0
    for day, r in x.items():
        level *= 1 + r
        peak = max(peak, level)
        if level < peak * (1 - limit):
            out.append(str(day.date()))
            peak = level
    return out


if __name__ == "__main__":
    for hold, periods in ((True, ((2005, 2011), (2012, 2018), (2019, 2025), (2005, 2025))), (False, ((2015, 2019), (2020, 2025), (2015, 2025)))):
        for name, a, b, kw in (("零售平台", fx.SWAP_MARKUP, portfolio.INDEX_MARKUP, {}), ("低成本平台", 0.003, 0.01, {}), ("零售平台，快线晚 5 分钟成交", fx.SWAP_MARKUP, portfolio.INDEX_MARKUP, {"delay": 1}),
                               ("零售平台，快线佣金滑点 0.5bp", fx.SWAP_MARKUP, portfolio.INDEX_MARKUP, {"slip": 0.5e-4}))[:2 if hold else 4]:
            x, held = backtest(a, b, hold)
            if not hold:
                x = pd.concat([x.loc["2015":], quick(**kw).loc[:x.index[-1]]], axis=1, sort=True).fillna(0).sum(axis=1)
            rows = {f"{s}–{e}": fx.stats(x[(x.index.year >= s) & (x.index.year <= e)]) for s, e in periods}
            print(f"\n{'持有模式' if hold else '三合一'}，{name}，慢线平均总敞口 {held.abs().sum(axis=1).loc[x.index[0]:].mean():.1f} 倍，15% 停机 {halts(x)}")
            print(pd.DataFrame(rows).T.round(3).to_string())
            if not hold:
                print("每年 %", (100 * x.groupby(x.index.year).sum()).round(1).to_dict())
