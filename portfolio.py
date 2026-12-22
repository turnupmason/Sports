"""组合：趋势和利差两个家族各占一半风险，家族内所有因子等权平均，不挑表现最好的那个。
python portfolio.py          只看 2018 年以前
python portfolio.py --final  打开封存的 2019 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import factors
import fx

# 股指: (序列, 每年持有收益减去融资加价前的股息, 融资利率, 来回成本万分之一)
INDEX = {"纳指": ("NASDAQCOM", 0.008, fx.USD_RATE, 2.0), "日经": ("NIKKEI225", 0.018, fx.PAIRS["JPY"][2], 3.0)}
INDEX_MARKUP = 0.025  # 股指 CFD 融资加价通常比外汇高
STOP = 0.15           # 从高点回撤到 15% 就全部平仓，停 60 个交易日


def family(library, name):
    """家族内等权平均成一个信号。"""
    signals = [s.fillna(0) for f, s, _ in library.values() if f == name]
    return sum(signals) / len(signals)


def sleeves(price, carry, macro):
    lib = factors.library(price, carry, macro)
    out = {name: fx.backtest(family(lib, name), price, carry, 5) for name in ("趋势", "利差", "反转")}
    return {k: v[0] for k, v in out.items()} | {"股指趋势": index_trend(price.index)[0], "股指一直持有": index_trend(price.index, True)[0]}


def index_trend(days, always=False):
    p = pd.DataFrame({c: fx.fred(s).dropna().reindex(days, method="ffill") for c, (s, *_) in INDEX.items()})
    log = np.log(p)
    vol = log.diff().ewm(halflife=30, min_periods=60).std()
    signal = sum(factors.unit((log - log.shift(n)) / (vol * n ** 0.5)) for n in (21, 63, 126, 252)) / 4
    if always:
        signal = signal.notna().astype(float).where(vol.notna(), 0)
    r = p.pct_change(fill_method=None)
    raw = (signal / fx.volatility(r)).fillna(0)
    raw = raw[np.arange(len(raw)) % 5 == 0].reindex(days, method="ffill")
    w = raw.mul(fx.TARGET_VOL / fx.volatility((raw.shift(1) * r).sum(axis=1)).replace(0, np.nan), axis=0)
    w = fx.buffered(w.mul((fx.MAX_GROSS / w.abs().sum(axis=1)).clip(upper=1), axis=0).fillna(0))
    # 股指收盘晚于外汇的纽约中午价，这里多等一天再成交
    held, gap = w.shift(2).fillna(0), pd.Series(days, days).diff().dt.days / 365
    rate = pd.DataFrame({c: fx.fred(s).shift(1, freq="MS").reindex(days, method="ffill").ffill() / 100 for c, (_, _, s, _) in INDEX.items()}).fillna(0.001)
    hold = pd.Series({c: v[1] for c, v in INDEX.items()}) - rate
    fee = pd.Series({c: v[3] / 2e4 for c, v in INDEX.items()})
    x = (held * r).sum(axis=1) + ((held * hold).sum(axis=1) - INDEX_MARKUP * held.abs().sum(axis=1)) * gap - (held.diff().abs() * fee).sum(axis=1)
    return x.fillna(0), w


def combine(parts):
    """等风险合并，再用过去的波动把整体调回 10%，最后加回撤熔断。"""
    x = pd.concat(parts, axis=1).mean(axis=1)
    x = x * (fx.TARGET_VOL / fx.volatility(x, 60)).shift(2).clip(upper=2).fillna(0)
    out, peak, level, wait = [], 1.0, 1.0, 0
    for r in x:
        if wait:
            wait -= 1
            out.append(0.0)
            if not wait:
                peak = level
            continue
        level *= 1 + r
        peak = max(peak, level)
        out.append(r)
        if level / peak - 1 < -STOP:
            wait = 60
    return pd.Series(out, x.index)


def table(s, start, end):
    rows = {"趋势": s["趋势"], "利差": s["利差"], "反转": s["反转"], "股指趋势": s["股指趋势"], "股指一直持有": s["股指一直持有"],
            "组合A 外汇趋势+利差": combine([s["趋势"], s["利差"]]),
            "组合B 三个外汇策略": combine([s["趋势"], s["利差"], s["反转"]]),
            "组合C A+股指趋势": combine([s["趋势"], s["利差"], s["股指趋势"]])}
    cut = {k: v[(v.index >= start) & (v.index < end)] for k, v in rows.items()}
    print(f"\n{start} 到 {end}，已扣成本")
    print(pd.DataFrame({k: fx.stats(v) for k, v in cut.items()}).T.round(3).to_string())
    return cut


if __name__ == "__main__":
    price, carry, macro = fx.load()
    if "--final" not in sys.argv:
        early = price.index < fx.SEALED
        price, carry, macro = price[early], carry[early], macro[early]
    s = sleeves(price, carry, macro)
    a = table(s, "1999-01-01", "2009-01-01"), table(s, "2009-01-01", fx.SEALED), table(s, "1999-01-01", fx.SEALED)
    print("\n相关性\n" + pd.DataFrame({k: a[2][k] for k in ("趋势", "利差", "反转", "股指趋势")}).corr().round(2).to_string())
    if "--final" in sys.argv:
        z = table(s, fx.SEALED, "2100-01-01")
        by = pd.DataFrame({k: v.groupby(v.index.year).sum() for k, v in z.items()})
        print("\n每年收益\n" + (100 * by).round(1).to_string())
