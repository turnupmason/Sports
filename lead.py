"""别的品种能不能提前告诉我们纳指往哪走。
日线：27 只基金过去 1、5、20 天涨跌（顺着、反着）定明天 QQQ 仓位。盘中：17 只基金到 10:00、12:00、14:00、15:30 的当天涨跌，定 QQQ 从那时拿到收盘；
还有在用的日内规则加一道确认：那只基金当时也同向（或反向）才做。每边 1bp。
python lead.py           2016–2021
python lead.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import combo
import day
import fx
from options import stats

if __name__ == "__main__":
    z = combo.legs(1)
    ours, legs = z.日内 + z.波段, {}
    d = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").pivot(index="t", columns="s", values="c").drop(columns=["BTC/USD", "ETH/USD"]).dropna()
    r = d.QQQ.pct_change() - z.现金.reindex(d.index).fillna(0)
    for s in d:
        for n in (1, 5, 20):
            for k, sign in (("顺", 1), ("反", -1)):
                w = np.sign(d[s] / d[s].shift(n) - 1) * sign
                legs[f"日线 {s} {n}天 {k} 多空"] = w.shift() * r - w.diff().abs().shift() * 1e-4
                w = w.clip(lower=0)
                legs[f"日线 {s} {n}天 {k} 只多"] = w.shift() * r - w.diff().abs().shift() * 1e-4
    q = day.Day("QQQ", "2016-01-04", "2027-01-01")
    size, base = np.nan_to_num(np.minimum(.02 / q.vol, 2)), day.rules(q)["噪音区突破 30分"]
    for s in "SPY IWM DIA SMH XLK XLF XLE HYG TLT GLD SLV USO EEM FXI GDX".split():
        x = day.Day(s, "2016-01-04", "2027-01-01")
        at = x.days.get_indexer(q.days)
        have = at >= 0
        move = np.where(have[:, None], x.c[at] / np.nan_to_num(x.before[at], nan=1)[:, None] - 1, 0)
        move[np.isnan(x.before[at])] = 0
        for m in (29, 149, 269, 359):
            w = np.zeros(q.c.shape)
            w[:, m:] = (np.sign(move[:, m]) * size)[:, None]
            g = q.result(w, 0)[0]
            cost = 2e-4 * size * (move[:, m] != 0)
            legs[f"盘中 {s} {m // 60 + 9 + (m % 60 >= 30)}:{(m + 31) % 60:02d} 顺"], legs[f"盘中 {s} {m // 60 + 9 + (m % 60 >= 30)}:{(m + 31) % 60:02d} 反"] = g - cost, -g - cost
        for k, sign in (("同向", 1), ("反向", -1)):
            ok = day.every(np.sign(move) * sign, 30)
            legs[f"在用规则，{s} {k}才做"] = q.result(np.where(ok * base > 0, base, 0) * size[:, None], 1e-4)[0] + z.波段.reindex(q.days).fillna(0) - 0
    def table(a, b):
        rows = {}
        for k, x in legs.items():
            x = x.reindex(z.index).fillna(0)[a:b]
            n, o = len(x) // 2, ours[a:b]
            f = stats(x, o, 0, 252)
            rows[k] = {"年化": f["年化"], "夏普": f["夏普"], "t": f["夏普"] * (len(x) / 252) ** .5, "对我们的αt": f["αt"], "对纳指的αt": stats(x, z.纳指[a:b], 0, 252)["αt"], "前半": x[:n].mean() * 252, "后半": x[n:].mean() * 252}
        return pd.DataFrame(rows).T.astype(float)
    t = table("2016", "2021")
    me = ours[:"2021"].mean() / ours[:"2021"].std() * 252 ** .5
    new = [k for k in legs if not k.startswith("在用")]
    good = [k for k in new if t.对我们的αt[k] > 3 and t.对纳指的αt[k] > 3 and min(t.前半[k], t.后半[k]) > 0]
    better = [k for k in legs if k.startswith("在用") and t.夏普[k] > me + .2]
    print(f"新信号 {len(new)} 条，过关 {good}；t 最高\n" + t.loc[new].sort_values("对我们的αt", ascending=False).head(8).round(3).to_string())
    print(f"\n加确认（和波段合起来，原版夏普 {me:.2f}），过关 {better}\n" + t.loc[[k for k in legs if k.startswith("在用")]].sort_values("夏普", ascending=False).head(8).round(3).to_string())
    if "--final" in sys.argv and good + better:
        print(f"\n2022 年以后，原版夏普 {ours['2022':].mean() / ours['2022':].std() * 252 ** .5:.2f}\n" + table("2022", "2026").loc[good + better].round(3).to_string())
