"""多少本金大概赚多少：波段 1.5 倍、两套合计最多 1.9 倍，整股取整、借款 6.75%、闲钱没利息、大单冲击、弗州加联邦 24% 税都算进去。python plan.py"""
import numpy as np
import pandas as pd

import chart
import combo
import day
import health
from options import series

QQQ, QQQM = 668.0, 276.0  # 2026-12-23 的价，只用来算整股取整差多少

if __name__ == "__main__":
    z, free = combo.legs(1), combo.legs(0)
    per_bp = free.日内 - z.日内  # 每 1bp 成本
    z["日内"] = pd.read_pickle("cache/us/luck.pkl")["QQQ"][[0, 5, 10, 15, 20, 25]].mean(axis=1).reindex(z.index).fillna(0)  # 六个时刻分批，先跑 luck.py
    q = series("NASDAQ100")
    pos = (sum(chart.signals(q)[k] for k in chart.CHOSEN) / 4).shift().reindex(z.index).fillna(0)
    d = day.Day("QQQ", "2016-01-04", "2027-01-01")
    size = pd.Series(np.nan_to_num(np.minimum(.02 / d.vol, 2)), d.days).reindex(z.index).fillna(0)
    recent = d.days >= pd.Timestamp("2024-01-01")
    volume, vol = np.median((d.c * d.v).sum(1)[recent]), .0125
    rows = {}
    for money in (3_000, 5_000, 10_000, 25_000, 50_000, 100_000):
        fit = np.minimum(size, (1.9 - 1.5 * pos).clip(lower=0))  # 两套合计最多 1.9 倍
        a = np.floor(money * fit / QQQ) * QQQ / money / size.replace(0, np.nan)
        w = np.floor(money * 1.5 * pos / QQQM) * QQQM / money
        hit = vol * 1e4 * (money * fit / volume) ** .5  # 平方根冲击公式，偏保守
        debt = np.maximum(w - 1, 0)
        rate = np.maximum(.0675 / 252 - z.现金, 0)
        swing = (w / pos.replace(0, np.nan)).fillna(0) * z.波段 + np.minimum(w, 1) * z.现金 - debt * rate
        x = (a.fillna(0) * (z.日内 - per_bp * hit * (money > 1e5)) + swing).fillna(0)
        n = len(x) / 252
        year = (1 + x).prod() ** (1 / n) - 1
        half = year / 2
        net = health.after_tax(x, .24 + .0575)
        y = (1 + x).groupby(x.index.year).prod() - 1
        k = health.deep(x, runs=1000)
        rows[f"{money:,}"] = {"年化": year, "税后": net, "一年税前赚": money * year, "一年税后赚": money * net, "打对折税前": money * half, "最差年": money * y.min(), "回测最大跌": money * combo.grade(x, z.现金)["最大回撤"], "打乱后最差5%跌": money * k["回撤最差5%"], "5年后税后": money * (1 + net) ** 5, "5年后打对折": money * (1 + net / 2) ** 5}
    t = pd.DataFrame(rows).T
    t.iloc[:, :2] = (t.iloc[:, :2] * 100).round(1)
    t.iloc[:, 2:] = t.iloc[:, 2:].round(0)
    print(t.to_string())

