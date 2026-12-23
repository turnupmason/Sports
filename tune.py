"""优化在用的日内策略：每次只动一个地方，再把有用的合起来。只看 2016–2021 挑；要求和波段合起来以后，夏普比原版高 0.1 以上、前后两半都不比原版差才留。
python tune.py           2016–2021
python tune.py --final   2022 年以后，只应该看一次（原版在这段早就开过，所以这里只能当参考，不算全新检验）"""
import sys

import numpy as np
import pandas as pd

import chart
import combo
import day
from options import series

COST = 1e-4
LATE = "--final" in sys.argv
D = day.Day("QQQ", "2015-12-01", "2027-01-01")
Z = combo.legs(1)
first, C = D.o[:, :1], D.c
base = np.nan_to_num(D.before, nan=first[0, 0])[:, None]
AT = np.arange(390)


def run(look=14, every=30, wide=1.0, vwap=True, start=29, stop=359, risk=.02, cap=2.0, vol=14, side=None, sticky=False, last=388, ramp=False):
    """原版就是默认值。wide：边界放宽倍数；side：每天允许的方向；sticky：进场后只看均价线离场；ramp：超出边界越多仓位越大。"""
    noise = pd.DataFrame(np.abs(C / first - 1)).rolling(look).mean().shift().to_numpy() * wide
    top, low = np.maximum(first, base) * (1 + noise), np.minimum(first, base) * (1 - noise)
    up, dn = (np.maximum(top, D.vwap), np.minimum(low, D.vwap)) if vwap else (top, low)
    state = np.where(C > up, 1.0, np.where(C < dn, -1.0, 0.0))
    if ramp:
        state = state * np.clip(np.abs(C / first - 1) / (2 * noise), .5, 1.5)
    look_at = (AT % every == every - 1) & (AT >= start) & (AT <= stop)
    if sticky:
        go = np.where(look_at, state, 0.0)
        want = day.carry(go, lambda i, now: look_at[i] & (now * (C[:, i] - D.vwap[:, i]) < 0))
    else:
        want = pd.DataFrame(np.where(look_at, state, np.nan)).ffill(axis=1).fillna(0).to_numpy().copy()
    want[:, last:] = 0
    if side is not None:
        want = np.where(want * side[:, None] < 0, 0, want)
    sd = pd.Series(C[:, -1]).pct_change().rolling(vol).std().shift().to_numpy()
    return D.result(want * np.nan_to_num(np.minimum(risk / sd, cap))[:, None], COST)[0].reindex(Z.index).fillna(0)


def variants():
    q = pd.Series(C[:, -1], D.days)
    trend = lambda n: np.sign(q - q.rolling(n).mean()).shift().fillna(0).to_numpy()
    long, vix = np.ones(len(C)), series("VIXCLS").shift().reindex(D.days, method="ffill")
    out = {"原版": run()}
    for k in (7, 10, 21, 30, 60):
        out[f"看过去 {k} 天"] = run(look=k)
    for k in (5, 10, 15, 60):
        out[f"每 {k} 分钟看"] = run(every=k)
    for k in (.6, .8, 1.2, 1.5, 2):
        out[f"边界 ×{k}"] = run(wide=k)
    out["不看均价线"], out["只用均价线离场"] = run(vwap=False), run(sticky=True)
    out |= {"11:00 起": run(start=89), "14:00 后不再动": run(stop=269), "15:30 平": run(last=359)}
    out |= {f"仓位按 {n} 天波动": run(vol=n) for n in (5, 30, 60)}
    out |= {"目标 3%，最多 2 倍": run(risk=.03), "目标 3%，最多 3 倍": run(risk=.03, cap=3), "目标 2%，最多 4 倍": run(cap=4), "超得越多仓位越大": run(ramp=True)}
    out |= {"只做多": run(side=long), "只做空": run(side=-long)}
    out |= {f"只顺 {n} 日线方向": run(side=trend(n)) for n in (5, 20, 50, 200)}
    out |= {f"只逆 {n} 日线方向": run(side=-trend(n)) for n in (5, 20, 50)}
    out |= {"VIX<15 不做": out["原版"] * (vix >= 15).reindex(Z.index).fillna(True), "VIX>30 不做": out["原版"] * (vix <= 30).reindex(Z.index).fillna(True), "VIX 只在 15–30 做": out["原版"] * vix.between(15, 30).reindex(Z.index).fillna(True)}
    gap = pd.Series(np.abs(np.nan_to_num(first[:, 0] / D.before - 1) / D.vol), D.days).reindex(Z.index).fillna(0)
    out |= {"大跳空日不做": out["原版"] * (gap < .7), "只做大跳空日": out["原版"] * (gap >= .7)}
    for i, n in enumerate("一二三四五"):
        out[f"星期{n}不做"] = out["原版"] * (Z.index.weekday != i)
    return out


if __name__ == "__main__":
    span = ("2022", "2026") if LATE else ("2016", "2021")
    s = lambda x: x.mean() / x.std() * 252 ** .5
    rows, legs = {}, variants()
    for k, x in legs.items():
        x, w = x[span[0]:span[1]], Z.波段[span[0]:span[1]]
        n, both = len(x) // 2, x + w
        rows[k] = {"日内年化": x.mean() * 252, "日内夏普": s(x), "合起来夏普": s(both), "合前半": s(both[:n]), "合后半": s(both[n:]), "合起来年化": both.mean() * 252, "合回撤": (both.cumsum().cummax() - both.cumsum()).max()}
    t = pd.DataFrame(rows).T.sort_values("合起来夏普", ascending=False).round(3)
    b = t.loc["原版"]
    print(t.to_string())
    print("过关：", [k for k in t.index if t.合起来夏普[k] > b.合起来夏普 + .1 and t.合前半[k] >= b.合前半 and t.合后半[k] >= b.合后半])
