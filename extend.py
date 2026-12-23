"""在用的两套规则一个字不改，搬到别的基金上，看哪些能加进综合策略。
python extend.py swing            波段四条，2016–2021
python extend.py day              日内噪音区，2016–2021，成本每边 = 2 倍真实半个价差（下面 HALF，按报价量的，至少 1bp）
两个都可加 --final 看 2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import chart
import combo
import day
import fx
from options import series, stats

LATE = "--final" in sys.argv
SPAN = ("2022-01-01", "2027-01-01") if LATE else ("2016-02-01", "2022-01-01")
HALF = {}  # bp


def swing():
    d = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").pivot(index="t", columns="s", values="c").drop(columns=["BTC/USD", "ETH/USD"]).dropna()
    cash = (series("DGS3MO") / 100 / 252).reindex(d.index, method="ffill")
    out = {}
    for s in d:
        g = chart.signals(d[s])
        w = sum(g[k] for k in chart.CHOSEN) / 4
        out[s] = (w.shift() * (d[s].pct_change() - cash) - w.diff().abs().shift() * 2e-4, d[s].pct_change() - cash)
    return out


def intraday():
    out = {}
    for f in sorted((fx.CACHE / "us").glob("*.pkl")):
        if f.stem not in HALF:
            continue
        d = day.Day(f.stem, "2016-01-04", "2027-01-01")
        size = np.nan_to_num(np.minimum(0.02 / d.vol, 2.0))[:, None]
        want = day.rules(d)["噪音区突破 30分"] * size
        out[f.stem] = (d.result(want, max(2 * HALF[f.stem], 1) * 1e-4)[0], pd.Series(d.c[:, -1] / d.o[:, 0] - 1, d.days))
    return out


if __name__ == "__main__":
    z = combo.legs(1)
    ours = (z.日内 + z.波段)[SPAN[0]:SPAN[1]]
    rows = {}
    for s, (x, base) in (swing() if "swing" in sys.argv else intraday()).items():
        x, base = x.reindex(ours.index).fillna(0), base.reindex(ours.index).fillna(0)
        n = len(x) // 2
        both = ours + x * ours.std() / x.std() / 2  # 按风险加进去，占我们的一半
        rows[s] = stats(x, base, 0, 252) | {"前半": x[:n].mean() * 252, "后半": x[n:].mean() * 252, "和我们相关": x.corr(ours), "对我们的αt": stats(x, ours, 0, 252)["αt"], "加进来夏普": both.mean() / both.std() * 252 ** .5}
    t = pd.DataFrame(rows).T.drop(columns=["期数", "胜率", "最惨一期"]).astype(float).sort_values("对我们的αt", ascending=False).round(3)
    print(f"我们自己的夏普 {ours.mean() / ours.std() * 252 ** .5:.2f}\n" + t.to_string())
