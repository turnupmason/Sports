"""EA 用的规则，和 MultiStrategy.mq5 逐行对应。python ea.py 回测两种模式。"""

import numpy as np
import pandas as pd

import fx
import hourly
import portfolio

BARS, HALF = 253, 30
DECAY = 0.5 ** (np.arange(BARS - 1)[::-1] / HALF)
DECAY /= DECAY.sum()


def risk(w, r):
    return np.sqrt(DECAY @ (r @ w) ** 2)


def targets(close, carry, is_fx, hold=False):
    """close: 最近 253 根日线收盘（行=天）。carry: 每个品种做多一年净收的利息，只有外汇用。返回占本金的目标仓位。"""
    p = np.log(close)
    r = np.diff(p, axis=0)
    vol = np.sqrt(DECAY @ r ** 2)
    trend = sum(np.clip((p[-1] - p[-1 - n]) / (vol * n ** 0.5), -2, 2) / 2 for n in (21, 63, 126, 252)) / 4
    if hold:  # 只做多股指和黄金
        trend, carry, is_fx = np.ones(len(carry)), np.zeros(len(carry)), np.zeros(len(carry), bool)
    n = max(is_fx.sum(), 1)
    rank = np.array([(carry[is_fx] < c).sum() + ((carry[is_fx] == c).sum() + 1) / 2 for c in carry])
    lend = ((rank - (n + 1) / 2) / (n / 2) + np.clip(carry * 50, -2, 2) / 2) / 2
    total = np.zeros(len(carry))
    for signal in (np.where(is_fx, trend, 0), np.where(is_fx, lend, 0), np.where(is_fx, 0, trend)):
        w = signal / vol
        if risk(w, r) > 0:
            total += w / risk(w, r)
    total *= fx.TARGET_VOL / fx.DAYS ** 0.5 / risk(total, r)
    return total * min(1, fx.MAX_GROSS / np.abs(total).sum())


def panel(hold=False):
    if hold:
        gold = hourly.load("XAUUSD")
        gold = gold[gold.ny == 11].close  # 纽约中午价，和汇率同一时刻
        gold.index = gold.index.tz_convert("America/New_York").normalize().tz_localize(None)
        price = pd.DataFrame({c: fx.fred(s).dropna().reindex(gold.index, method="ffill") for c, (s, *_) in portfolio.INDEX.items()} | {"黄金": gold})
        return price.dropna(), fx.load()[1].reindex(gold.index, method="ffill")
    price, carry, _ = fx.load()
    index = pd.DataFrame({c: fx.fred(s).dropna().reindex(price.index, method="ffill") for c, (s, *_) in portfolio.INDEX.items()})
    both = pd.concat([price, index], axis=1)
    return both[both.notna().all(axis=1)], carry


def backtest(swap_markup, index_markup, hold_only=False):
    price, carry = panel(hold_only)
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
    for hold, periods in ((True, ((2005, 2011), (2012, 2018), (2019, 2025), (2005, 2025))), (False, ((2000, 2008), (2009, 2018), (2019, 2026), (2000, 2026)))):
        for name, a, b in (("零售平台", fx.SWAP_MARKUP, portfolio.INDEX_MARKUP), ("低成本平台", 0.003, 0.01)):
            x, held = backtest(a, b, hold)
            rows = {f"{s}–{e}": fx.stats(x[(x.index.year >= s) & (x.index.year <= e)]) for s, e in periods}
            gross = held.abs().sum(axis=1)
            print(f"\n{'持有模式' if hold else '三策略组合'}，{name}，平均总敞口 {gross[gross > 0].mean():.1f} 倍，15% 停机 {halts(x)}")
            print(pd.DataFrame(rows).T.round(3).to_string())
