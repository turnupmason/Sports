"""外汇数据、成本和回测。汇率来自美联储 H.10（纽约中午价），利率是各国 3 个月同业利率，都从 FRED 下载。"""
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "cache"
# 货币: (汇率序列, 报价是否为 1 美元换多少外币, 利率序列, 来回一趟的点差加滑点，单位万分之一)
PAIRS = {"EUR": ("DEXUSEU", False, "IR3TIB01EZM156N", 1.5), "JPY": ("DEXJPUS", True, "IR3TIB01JPM156N", 1.7),
         "GBP": ("DEXUSUK", False, "IR3TIB01GBM156N", 2.0), "CHF": ("DEXSZUS", True, "IR3TIB01CHM156N", 2.5),
         "AUD": ("DEXUSAL", False, "IR3TIB01AUM156N", 2.5), "CAD": ("DEXCAUS", True, "IR3TIB01CAM156N", 2.5),
         "NZD": ("DEXUSNZ", False, "IR3TIB01NZM156N", 3.5), "NOK": ("DEXNOUS", True, "IR3TIB01NOM156N", 7.0),
         "SEK": ("DEXSDUS", True, "IR3TIB01SEM156N", 7.0)}
LONG_RATE = {c: f"IRLTLT01{k}M156N" for c, k in zip(PAIRS, ("DE", "JP", "GB", "CH", "AU", "CA", "NZ", "NO", "SE"))}
MACRO = {"VIX": "VIXCLS", "油价": "DCOILWTICO", "美债2年": "DGS2", "美股": "NASDAQCOM"}
USD_RATE = "IR3TIB01USM156N"
SWAP_MARKUP = 0.01  # 零售平台在隔夜利息上每年多收约 1%，多空两边都收
TARGET_VOL = 0.10
MAX_GROSS = 6.0     # 总敞口上限，本金的倍数
BUFFER = 0.25       # 目标仓位和现有仓位差不到平均仓位的 25% 就不动，省手续费
SEALED = "2019-01-01"
DAYS = 252


def fred(series):
    f = CACHE / "fred" / f"{series}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=30) as r:
            f.write_bytes(r.read())
        time.sleep(0.5)
    d = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(d, errors="coerce")


def load():
    """返回 (美元计价的外币价格, 年化利差, 宏观数据)。月度利率按次月才知道处理，日度宏观数据按次日。"""
    price = pd.DataFrame({c: (1 / fred(s) if inverse else fred(s)) for c, (s, inverse, _, _) in PAIRS.items()})
    price = price[price.index >= "1994-01-01"].dropna(how="all").ffill(limit=5)
    def known(s):
        x = fred(s).dropna()
        if s == PAIRS["EUR"][2]:  # 欧元这条停更了，之后用欧央行存款利率接上
            x = pd.concat([x, fred("ECBDFR").resample("MS").mean()[lambda y: y.index > x.index[-1]]])
        return x.shift(1, freq="MS").reindex(price.index, method="ffill") / 100

    rate = pd.DataFrame({c: known(r) for c, (_, _, r, _) in PAIRS.items()})
    # 日元利率 2002 年才有数据，之前接近零
    rate["JPY"] = rate["JPY"].fillna(0.001)
    macro = pd.DataFrame({k: fred(s).dropna().reindex(price.index, method="ffill").shift(1) for k, s in MACRO.items()})
    slope = pd.DataFrame({c: known(s) for c, s in LONG_RATE.items()}).sub(known("IRLTLT01USM156N"), axis=0)
    macro = pd.concat([macro, slope.add_prefix("长端 ")], axis=1)
    return price, rate.sub(known(USD_RATE), axis=0), macro


def volatility(returns, halflife=30):
    return returns.ewm(halflife=halflife, min_periods=60).std() * DAYS ** 0.5


def backtest(signal, price, carry, hold=1, lag=1, costs=1.0):
    """signal 是每个货币的方向和强弱（正数看涨外币）。按波动率配仓、整体瞄准 10% 波动，返回 (每日净收益, 仓位)。"""
    r = price.pct_change(fill_method=None)
    raw = (signal / volatility(r)).where(price.notna())
    if hold > 1:  # 慢信号每 hold 天才调一次仓
        raw = raw[np.arange(len(raw)) % hold == 0].reindex(raw.index, method="ffill", limit=hold)
    raw = raw.fillna(0)
    # 用当时已知的收益估组合波动，再缩放
    past = (raw.shift(1) * r).sum(axis=1)
    weight = raw.mul(TARGET_VOL / volatility(past).replace(0, np.nan), axis=0)
    gross = weight.abs().sum(axis=1)
    weight = buffered(weight.mul((MAX_GROSS / gross).clip(upper=1), axis=0).fillna(0))
    return net(weight, r, carry, lag, costs), weight


def buffered(target):
    t = target.to_numpy()
    band = BUFFER * np.abs(t).mean(axis=1)
    out, now = np.empty_like(t), np.zeros(t.shape[1])
    for i in range(len(t)):
        now = np.where((np.abs(t[i] - now) > band[i]) | (t[i] == 0), t[i], now)
        out[i] = now
    return pd.DataFrame(out, target.index, target.columns)


def net(weight, r, carry, lag=1, costs=1.0):
    held = weight.shift(lag).fillna(0)
    gap = pd.Series(r.index, r.index).diff().dt.days / 365
    fee = pd.Series({c: p[3] / 2e4 for c, p in PAIRS.items()}).reindex(weight.columns)
    swap = (held * carry.shift(1)).sum(axis=1) - costs * SWAP_MARKUP * held.abs().sum(axis=1)
    return ((held * r).sum(axis=1) + swap * gap - costs * (held.diff().abs() * fee).sum(axis=1)).fillna(0)


def stats(x):
    x = x[x.ne(0).cumsum() > 0]
    year, vol = x.mean() * DAYS, x.std() * DAYS ** 0.5
    curve = (1 + x).cumprod()
    return {"夏普": year / vol if vol else 0.0, "年化": year, "波动": vol, "最大回撤": (curve / curve.cummax() - 1).min(),
            "t": x.mean() / x.std() * len(x) ** 0.5 if vol else 0.0}
