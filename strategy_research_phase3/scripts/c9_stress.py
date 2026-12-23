"""阶段八：历史难关、去掉好年份、人为冲击。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SYMS  # noqa
from c6_portfolio import NAME, basic, play, weights  # noqa

R = pd.read_parquet(RAW / "versions_daily.parquet")
P = {"2018年四季度": ("2018-10-01", "2018-12-31"), "2020年疫情暴跌": ("2020-02-20", "2020-03-23"), "2020年反弹": ("2020-03-24", "2020-08-31"), "2021年": ("2021-01-01", "2021-12-31"), "2022年加息熊市": ("2022-01-01", "2022-12-31"), "2023年": ("2023-01-01", "2023-12-31"), "2024年": ("2024-01-01", "2024-12-31"), "2025年": ("2025-01-01", "2025-12-31"), "2025年2–4月急跌": ("2025-02-19", "2025-04-08"), "2026年到12-22": ("2026-01-01", "2026-12-22")}
a = []
for v in R:
    r = R[v].dropna()
    for k, (s, e) in P.items():
        x = r[s:e]
        if len(x):
            c = (1 + x).cumprod()
            a.append({"版本": v, "时段": k, "收益": c.iloc[-1] - 1, "期内最大回撤": (1 - c / c.cummax().clip(lower=1)).max()})
pd.DataFrame(a).to_csv(RAW / "c9_history.csv", index=False, encoding="utf-8-sig")
b = []
S = lambda x: {k: E.stats(x)[k] for k in ("年化", "回撤", "夏普")}
for v in R:
    r = R[v].dropna()
    y = (1 + r).groupby(r.index.year).prod().sort_values(ascending=False).index
    sets = {"完整": r, "去掉2018": r[r.index.year != 2018], "去掉2022": r[r.index.year != 2022], "去掉2018和2022": r[~r.index.year.isin([2018, 2022])], "去掉最好一年": r[r.index.year != y[0]], "去掉最好两年": r[~r.index.year.isin(y[:2])], "去掉最好10天": r.drop(r.nlargest(10).index), "去掉最好1%的日子": r.drop(r.nlargest(int(len(r) * .01)).index)}
    b += [{"版本": v, "做法": k, **S(x)} for k, x in sets.items()]
pd.DataFrame(b).to_csv(RAW / "c9_drop.csv", index=False, encoding="utf-8-sig")
# 引擎里重跑：成本放大、利率、借不到券、相互挤兑
one, m, c = basic(), E.measured(), []
SETS = {"P01": (["QQQ"], one)} | {p: weights(p) for p in ("P07", "P09", "P10", "P13", "P14")}
big = lambda k: {a: tuple(np.array(x) * k) for a, x in m.items()}
for p, (ss, F) in SETS.items():
    for k, o in {"照旧": {}, "价差×2": dict(bp=big(2)), "价差×5": dict(bp=big(5)), "价差×10": dict(bp=big(10)), "融资利率12%": dict(loan=.12), "全程借不到券（不能做空）": dict(side=1), "晚3分钟成交": dict(delay=3), "每分钟最多吃1%成交量": dict(part=.01)}.items():
        T, _ = play(ss, F, **o)
        c.append({"组合": f"{p} {NAME[p]}", "情景": k, **S(T.r), "2022年": (1 + T.r["2022"]).prod() - 1})
pd.DataFrame(c).to_csv(RAW / "c9_rerun.csv", index=False, encoding="utf-8-sig")
# 一夜之间：拿每天真实的过夜仓位去撞；再撞“15:59 平不掉”
EQ = [s for s in SYMS if GROUP[s] not in ("债券", "贵金属商品") and s != "UUP"]
SHOCK = {"股票全跌10%": lambda s: -.10 if s in EQ else 0, "股债同跌（股-10%，长债-4%，信用债-5%，其余债-1.5%）": lambda s: -.10 if s in EQ else {"TLT": -.04, "HYG": -.05, "LQD": -.05}.get(s, -.015) if GROUP[s] == "债券" else 0, "股债金一起跌（上面再加金银商品-7%）": lambda s: -.10 if s in EQ else -.07 if GROUP[s] == "贵金属商品" else {"TLT": -.04, "HYG": -.05, "LQD": -.05}.get(s, -.015), "1987 年那种（股票-20%）": lambda s: -.20 if s in EQ else 0}
d = []
days = M.cal()[0]
for p, (ss, F) in SETS.items():
    T, pn, L = play(ss, F, log=True)
    ix = days.get_indexer(T.index)
    pos = np.zeros((len(ss), len(T)))
    stuck = np.zeros(len(T))
    for j, s in enumerate(ss):
        leg = E.FIRST.get(s, (s, s, 1., 1.))
        x = L[(L.份 == j) & (L.腿 == 1)]
        q = x.groupby("日期").股数.sum().reindex(T.index).fillna(0).to_numpy()
        ra = E.px(leg[1])["ratio"][ix]
        h, cum = np.zeros(len(T)), 0.0
        for i in range(len(T)):
            cum = cum * np.nan_to_num(ra[i], nan=1.0) + q[i]
            h[i] = cum
        pos[j] = np.nan_to_num(h * E.px(leg[1])["close"][ix]) / T.nav.to_numpy()
        z = L[(L.份 == j) & (L.腿 == 0) & (L.成交分钟 == 389)]
        w = (z.原仓 * z.价 * leg[2]).groupby(z.日期).sum().reindex(T.index).fillna(0).to_numpy() / T.nav.to_numpy()
        stuck += w * np.array([1.0 if s in EQ else .0])
    d += [{"组合": f"{p} {NAME[p]}", "情景": k, "平均每天碰上亏": -(np.array([f(s) for s in ss]) @ pos).mean(), "最坏那天碰上亏": -(np.array([f(s) for s in ss]) @ pos).min()} for k, f in SHOCK.items()]
    d.append({"组合": f"{p} {NAME[p]}", "情景": "15:59 日内平不掉，第二天反向跳 5%", "平均每天碰上亏": np.abs(stuck).mean() * .05, "最坏那天碰上亏": np.abs(stuck).max() * .05})
    d.append({"组合": f"{p} {NAME[p]}", "情景": "隔夜等效仓位（倍）", "平均每天碰上亏": pos.sum(0).mean(), "最坏那天碰上亏": pos.sum(0).max()})
pd.DataFrame(d).to_csv(RAW / "c9_shock.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(a).pivot(index="时段", columns="版本", values="收益").reindex(P).round(3).to_string())
print(pd.DataFrame(b).pivot(index="版本", columns="做法", values="夏普").round(2).to_string())
print(pd.DataFrame(c).round(3).to_string())
print(pd.DataFrame(d).round(3).to_string())
