"""先把运气扣掉再比仓位：日内用 30 个看盘时刻的平均成绩（luck.py），波段用 67 个邻近参数的平均。两套合计最多 1.9 倍，借款 6.75%，闲钱按 --cash 的年利率（默认 0）。
python honest.py [--cash .035]"""
import sys

import numpy as np
import pandas as pd

import chart
import combo
import health
from calm import pain
from chart import ema, hold, rsi
from options import series

RATE = float(sys.argv[sys.argv.index("--cash") + 1]) if "--cash" in sys.argv else 0.0


def votes():
    """波段仓位：原版、邻近参数平均。"""
    c = series("NASDAQ100")
    d, a, s = c.diff(), {n: c.rolling(n).mean() for n in (3, 5, 7, 10, 30, 40, 50, 60, 70, 80)}, chart.signals(c)
    m = lambda ws: sum(ws) / len(ws)
    near = (m([hold(rsi(c, n) < x, c > a[k]) for n in (2, 3) for x in (5, 10, 15, 20) for k in (3, 5, 7, 10)]) + m([hold((d < 0).rolling(n).sum() == n, (d > 0) if k == 0 else c > a[k]) for n in (2, 3, 4) for k in (0, 3, 5)])
            + m([(ema(c, f) > ema(c, g)) * 1.0 for f in (8, 10, 12, 15, 18) for g in (20, 26, 32, 40)]) + m([(c > a[n]) * 1.0 for n in (30, 40, 50, 60, 70, 80)])) / 4
    return sum(s[k] for k in chart.CHOSEN) / 4, near


def book(z, day_, w, size, swing, most=1.9, risk=1.0):
    """每天收益：波段 swing 倍优先占额度，日内用剩下的。"""
    w = (w * swing).clip(upper=most)
    k = np.minimum(1, (most - w) / (size * risk).replace(0, np.nan)).fillna(0)
    held = w * (z.纳指) - w.diff().abs().fillna(0) * 1e-4
    return day_ * risk * k + held + np.minimum(w, 1) * z.现金 + (1 - w).clip(lower=0) * RATE / 252 - (w - 1).clip(lower=0) * (.0675 / 252 - z.现金).clip(lower=0)


if __name__ == "__main__":
    z = combo.legs(1)
    got = pd.read_pickle("cache/us/luck.pkl")["QQQ"].reindex(z.index).fillna(0)
    sd = series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index)
    size = (.02 / sd).clip(upper=2).fillna(0)
    mine, near = (v.shift().reindex(z.index).fillna(0) for v in votes())
    fair = got.mean(axis=1)
    rows = {"原版（带运气）波段 1.5": book(z, got[0], mine, size, 1.5)}
    for swing in (1, 1.5, 1.9, 2.5, 3):
        rows[f"扣运气，波段 {swing}"] = book(z, fair, near, size, swing)
    rows["扣运气，只做波段 1.9"] = book(z, fair * 0, near, size, 1.9)
    rows["扣运气，只做日内"] = book(z, fair, near * 0, size, 1)
    rows["一直拿纳指"] = z.纳指 + z.现金
    for tag, (a, b) in {"2016–2021": ("2016", "2021"), "2022 起": ("2022", "2026"), "全部": ("2016", "2026")}.items():
        t = pd.DataFrame({k: pain(x[a:b]) | {"税后": health.after_tax(x[a:b], .2975)} for k, x in rows.items()}).T
        print(f"\n{tag}\n" + t.round(3).to_string())
