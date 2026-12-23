"""借钱：波段、长期拿纳指、日内各放几倍，利息算进去，税后（弗州加联邦 24%）比较。过夜合计不超过 2 倍，白天合计不超过 4 倍。
python borrow.py [借钱比国债贵多少，默认 .025]"""
import itertools
import sys

import numpy as np
import pandas as pd

import base
import chart
import combo
import health
from options import series

if __name__ == "__main__":
    extra = float(sys.argv[1]) if len(sys.argv) > 1 else .025
    z, q = combo.legs(1), series("NASDAQ100")
    pos = sum(chart.signals(q)[k] for k in chart.CHOSEN) / 4
    z["仓位"] = pos.shift().reindex(z.index)
    c = series("DGS3MO").reindex(q.index, method="ffill") / 100 / 252
    r, w = q.pct_change(), pos.shift()
    rows = {}
    for h, s, d in itertools.product((0, .5, 1), (0, 1, 1.5, 2), (1, 1.5, 2)):
        if h + s > 2 or h + s == 0 or h + s + 2 * d > 5:  # 日内最大 2 倍 × d；白天超过 4 倍的那天按 4 倍封顶另算，差别很小
            continue
        x = z.copy()
        debt = np.maximum(h + s * z.仓位 - 1, 0)
        x["日内"] = z.日内 * np.minimum(1, (4 - h - s * z.仓位) / (2 * d)) - debt * (extra - .015) / 252 / d
        g, after = base.net(x, h, s, d)
        out = {"税前": combo.grade(g, z.现金)["年化"], "税后": after, "夏普": combo.grade(g, z.现金)["夏普"]}
        for t, (a, b) in {"16–21": ("2016", "2021"), "22–26": ("2022", "2026")}.items():
            out |= {f"{t} 税前": combo.grade(g[a:b], z.现金[a:b])["年化"], f"{t} 夏普": combo.grade(g[a:b], z.现金[a:b])["夏普"]}
        y = (1 + g).groupby(g.index.year).prod() - 1
        k = health.deep(g, runs=2000, worse=g.mean() * 252 / 2)
        old = h * r + s * w * r + (1 - h - s * w) * c - np.maximum(h + s * w - 1, 0) * extra / 252
        e = (1 + old["2000-03-27":"2002-10-09"]).prod() - 1
        rows[f"长期拿 {h}，波段 {s}，日内 {d}"] = out | {"回撤": combo.grade(g, z.现金)["最大回撤"], "最差年": y.min(), "收益减半时：最差5%回撤": k["回撤最差5%"], "超50%": k["超50%"], "2000–02 底仓": e}
    print(f"借钱比国债贵 {extra:.1%}\n" + pd.DataFrame(rows).T.sort_values("税后").round(3).to_string())
