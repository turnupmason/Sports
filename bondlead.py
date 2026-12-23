"""昨天国债涨（利率跌），今天就多拿纳指：lead.py 里唯一接近过线的。用挑它时没碰过的 1987–2015 验证。
python bondlead.py"""
import numpy as np
import pandas as pd

import chart
from options import series, stats

if __name__ == "__main__":
    q = series("NASDAQ100")
    r = q.pct_change() - series("DGS3MO").reindex(q.index, method="ffill") / 100 / 252
    s = chart.signals(q)
    swing = (sum(s[k] for k in chart.CHOSEN) / 4).shift() * r
    out = {}
    for b in ("DGS10", "DGS30"):
        up = -np.sign(series(b).reindex(q.index, method="ffill").diff())
        for k, w in (("只多", up.clip(lower=0).shift()), ("多空", up.shift())):
            x = w * r - w.diff().abs() * 1e-4
            for a, e in (("1987", "1999"), ("2000", "2007"), ("2008", "2015"), ("1987", "2015")):
                v = x[a:e].dropna()
                ours, hold = stats(v, swing.reindex(v.index), 0, 252), stats(v, r.reindex(v.index), 0, 252)
                out[b, k, f"{a}–{e}"] = {"年化": ours["年化"], "夏普": ours["夏普"], "对波段 αt": ours["αt"], "对纳指 αt": hold["αt"]}
    print(pd.DataFrame(out).T.astype(float).round(2).to_string())
