"""一、波段四条规则换成邻近参数，成绩掉不掉（掉得多就是运气）。二、日历规律：1987–2010 挑，2011 年以后只对过关的开一次。
python cal.py           波段的运气 + 日历规律 1987–2010
python cal.py --final   过关的日历规律，2011 年以后"""
import sys

import numpy as np
import pandas as pd

import chart
from chart import ema, hold, rsi
from options import series, stats

if __name__ == "__main__":
    q = series("NASDAQ100")
    c = q["1986":]
    cash = series("DGS3MO").reindex(c.index, method="ffill") / 100 / 252
    r, d = c.pct_change() - cash, c.diff()
    a = {n: c.rolling(n).mean() for n in (3, 4, 5, 6, 7, 8, 10, 30, 40, 50, 60, 70, 80)}
    near = {
        "RSI2 超跌": [hold(rsi(c, n) < x, c > a[m]) for n in (2, 3) for x in (5, 10, 15, 20) for m in (3, 5, 7, 10)],
        "连跌": [hold((d < 0).rolling(n).sum() == n, (d > 0) if k == 0 else c > a[k]) for n in (2, 3, 4) for k in (0, 3, 5)],
        "MACD 零轴": [(ema(c, f) > ema(c, s)) * 1.0 for f in (8, 10, 12, 15, 18) for s in (20, 26, 32, 40)],
        "站上均线": [(c > a[n]) * 1.0 for n in (30, 40, 50, 60, 70, 80)]}
    s = chart.signals(c)
    net = lambda w: w.shift() * r - w.diff().abs().shift().fillna(0) * 1e-4
    mine = net(sum(s[k] for k in chart.CHOSEN) / 4)
    sh = lambda x: x.mean() / x.std() * 252 ** .5
    old, new = ("1987", "2010"), ("2011", "2026")
    print("波段：原版 vs 邻近参数（夏普）")
    for (k, ws), o in zip(near.items(), chart.CHOSEN):
        for t, (x, y) in {"1987–2010": old, "2011 起": new}.items():
            v = pd.Series([sh(net(w)[x:y]) for w in ws])
            print(f"  {k} {t}：原版 {sh(net(s[o])[x:y]):.2f}，{len(v)} 个邻近版本 最低 {v.min():.2f} 中位 {v.median():.2f} 最高 {v.max():.2f}，赚钱的 {(v > 0).mean():.0%}")
    allin = net(sum(sum(ws) / len(ws) for ws in near.values()) / 4)
    for t, (x, y) in {"1987–2010": old, "2011 起": new, "2016 起": ("2016", "2026")}.items():
        print(f"  合起来 {t}：原版 {sh(mine[x:y]):.2f}（年化 {mine[x:y].mean() * 252:.1%}），邻近全平均 {sh(allin[x:y]):.2f}（{allin[x:y].mean() * 252:.1%}）")
    # 日历：第 t 天拿着，用的都是事先知道的日子
    ix = c.index
    g = pd.Series(ix, ix).groupby([ix.year, ix.month])
    first, last = g.cumcount(), g.cumcount(ascending=False)
    gap = pd.Series((np.r_[ix[1:], ix[-1:]] - ix).days, ix)
    third = pd.Series([(x + pd.Timedelta(days=4 - x.weekday())).day for x in ix], ix).between(15, 21)
    days = {}
    for k in (1, 2, 4):
        for m in (1, 3, 5):
            days[f"月末 {k} 天加月初 {m} 天"] = (last < k) | (first < m)
    days |= {f"星期{n}": pd.Series(ix.weekday == i, ix) for i, n in enumerate("一二三四五")}
    days |= {"长假前一天": (gap > 3) | ((gap > 1) & (ix.weekday < 4)), "长假后一天": ((gap > 3) | ((gap > 1) & (ix.weekday < 4))).shift(fill_value=False), "期权到期周": third, "到期后一周": third.shift(5, fill_value=False),
             "11 月到 4 月": pd.Series(ix.month.isin([11, 12, 1, 2, 3, 4]), ix), "季末月": pd.Series(ix.month % 3 == 0, ix), "12 月下半到 1 月上旬": pd.Series(((ix.month == 12) & (ix.day > 15)) | ((ix.month == 1) & (ix.day < 6)), ix), "月中 10–20 日": pd.Series((ix.day >= 10) & (ix.day <= 20), ix)}
    days |= {"不在" + k: ~v for k, v in list(days.items())}
    def table(x, y, names):
        rows = {}
        for k in names:
            w = days[k].astype(float)
            v = (w * r - w.diff().abs().fillna(0) * 1e-4)[x:y]
            n = len(v) // 2
            m, h = stats(v, mine[x:y], 0, 252), stats(v, r[x:y], 0, 252)
            rows[k] = {"年化": m["年化"], "夏普": m["夏普"], "对波段 αt": m["αt"], "对纳指 αt": h["αt"], "前半": v[:n].mean() * 252, "后半": v[n:].mean() * 252}
        return pd.DataFrame(rows).T.astype(float)
    t = table(*old, days)
    good = [k for k in t.index if t["对波段 αt"][k] > 2.5 and t["对纳指 αt"][k] > 2.5 and min(t.前半[k], t.后半[k]) > 0]
    print(f"\n日历 {len(t)} 条，1987–2010；纳指夏普 {sh(r[old[0]:old[1]]):.2f}\n" + t.sort_values("对波段 αt", ascending=False).head(10).round(2).to_string() + f"\n过关：{good}")
    if "--final" in sys.argv and good:
        print(table(*new, good).round(2).to_string())
