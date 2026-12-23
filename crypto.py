"""加密货币。Alpaca 现货不能做空、不能加杠杆，吃单手续费每边 0.25%，再加价差，按 0.30% 算。
日线：chart.py 的全部规则加几条趋势规则，比特币 2015 年起、以太坊 2016 年起（Coinbase 价，FRED），每天 24 小时、全年无休。
小时线：sweep.py 的全部指标，Alpaca 2021 年起。基金：比特币现货基金 IBIT 当股票做日内，每边 1.5bp。
python crypto.py           日线看 2021 年以前，小时线看 2021–2023，IBIT 看 2025 年 6 月以前
python crypto.py --final   之后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import chart
import day
import fx
import sweep
from options import series, stats

FEE = 30e-4
CHOSEN = "唐奇安突破 20/10，波动目标 40%"  # 2021 年以前两个币都排第一；比特币、以太坊各一半


def trend(c):
    r, s = c.pct_change(), chart.signals(c)
    vol = r.rolling(30).std() * 365 ** .5
    for n in (10, 20, 30, 60, 90, 120):
        s[f"{n} 天动量"] = (c > c.shift(n)) * 1.0
    s["多档动量平均"] = sum(s[f"{n} 天动量"] for n in (10, 20, 30, 60, 90, 120)) / 6
    s["波段四条平均"] = sum(s[k] for k in chart.CHOSEN) / 4
    for k in ("多档动量平均", "站上 50 日线", "唐奇安突破 20/10"):
        s[f"{k}，波动目标 40%"] = s[k] * (.4 / vol).clip(upper=1)
    s["波动目标 40% 一直拿"] = (.4 / vol).clip(upper=1).fillna(0)
    s["只在周末拿"], s["只在平日拿"] = pd.Series((c.index.weekday >= 4) & (c.index.weekday <= 5), c.index) * 1.0, pd.Series((c.index.weekday <= 3) | (c.index.weekday == 6), c.index) * 1.0
    return s


def daily(first, last):
    cash = series("DGS3MO") / 100 / 365
    rows, legs = {}, {}
    for coin in ("BTC", "ETH"):
        c = series(f"CB{coin}USD").asfreq("D").ffill()
        rf = cash.reindex(c.index, method="ffill")
        x, keep = c.pct_change() - rf, (c.index >= first) & (c.index < last)
        for k, w in ({"一直拿着": c * 0 + 1} | trend(c)).items():
            net = (w.shift() * x - w.diff().abs().shift().fillna(0) * FEE)[keep]
            half = len(net) // 2
            rows[f"{coin} {k}"] = stats(net, x[keep], 0, 365) | {"前半": net[:half].mean() * 365, "后半": net[half:].mean() * 365, "一年换手": w[keep].diff().abs().mean() * 365}
            legs[f"{coin} {k}"] = net
    return pd.DataFrame(rows).T.drop(columns=["期数", "胜率"]).astype(float), legs


def hourly(coin, k, fee):
    """k 小时线的全部指标，只多（现货不能空）。返回每天收益。"""
    d = pd.read_parquet(fx.CACHE / "us" / f"crypto_{coin}.parquet").resample(f"{k}h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    step, out = (d.o.shift(-1) / d.o - 1).to_numpy(), {}
    for name, w in sweep.expand(sweep.indicators(*(d[x] for x in "ohlcv"))):
        if name.endswith("只多"):
            held = np.r_[0, w[:-1]]
            out[name] = held * step - np.abs(np.diff(np.r_[0, held])) * fee
    out["一直拿着"] = step
    return pd.DataFrame(out, d.index).fillna(0).resample("D").sum()


if __name__ == "__main__":
    final = "--final" in sys.argv
    pd.set_option("display.width", 220)
    t, _ = daily("2015-06-01", "2022-01-01")
    good = t.index[(t.αt > 2) & (t.前半 > 0) & (t.后半 > 0)]
    print(f"日线 {len(t)} 条，过关 {len(good)}\n" + (daily("2022-01-01", "2027-01-01")[0].loc[[*good, "BTC 一直拿着", "ETH 一直拿着"]] if final else t.sort_values("αt", ascending=False).head(22)).round(3).to_string())
    if final:
        x = daily("2022-01-01", "2027-01-01")[1]
        both = (x[f"BTC {CHOSEN}"] + x[f"ETH {CHOSEN}"]) / 2
        print("选定的一条，两个币各一半", {k: round(float(v), 3) for k, v in stats(both, (x["BTC 一直拿着"] + x["ETH 一直拿着"]) / 2, 0, 365).items()}, "\n每年", both.groupby(both.index.year).sum().round(3).to_dict())
    for coin in ("BTC", "ETH"):
        for k in (1, 4):
            for fee in (FEE, 0):
                x = hourly(coin, k, fee)
                b = x.pop("一直拿着")
                old, new = x.index < "2024-01-01", x.index >= "2024-01-01"
                v = sweep.verdict(x[old], b[old])
                ok = v[(v.t > 3) & (v.前半 > 0) & (v.后半 > 0)].sort_values("t", ascending=False)
                print(f"\n{coin} {k} 小时，手续费 {fee * 1e4:.0f}bp：{len(v)} 条，赢过一直拿着的 {(v.t > 0).sum()}，过关 {len(ok)}；最好 {v.t.idxmax()} t {v.t.max():.1f}")
                if final and len(ok):
                    print(ok.join(sweep.verdict(x[new], b[new])[["夏普", "t", "年化"]], rsuffix="·后").round(2).to_string())
    d = day.Day("IBIT", "2024-01-11", "2025-07-01")
    v = day.show({k: (*(d.result(w, c)[0] for c in (1.5e-4, 0)), np.nan) for k, w in day.rules(d).items()}).drop(columns="每天趟数")
    ok = list(v.index[(v.t > 2) & (v.前半 > 0) & (v.后半 > 0)])
    print(f"\nIBIT 日内 {len(v)} 条，过关 {len(ok)}\n" + v.head(6).to_string())
    if final and ok:
        d = day.Day("IBIT", "2025-06-01", "2027-01-01")
        print(day.show({k: (*(d.result(w, c)[0][20:] for c in (1.5e-4, 0)), np.nan) for k, w in day.rules(d).items() if k in ok}).drop(columns="每天趟数").to_string())
