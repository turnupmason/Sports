"""阶段四：日内专项 15 问的数字、滚动窗口、衰减归因、TQQQ 对 QQQ。"""
import numpy as np
import pandas as pd

import ev
import trades
from ev import DEC, RAW
from judge import boot

desk = ev.Desk()
s, n, days, rf = desk.s, desk.s.n, desk.days, desk.rf
z0 = np.zeros(n)
T = desk.run(w=z0, bills=False)
F0 = desk.run(w=z0, bills=False, bp=0.0, fee=0.0)
sw = desk.run(intraday=False, bills=False).r
t = trades.intraday(desk, desk.run())
nav0 = T.nav.shift().fillna(1e4)
q = pd.Series(desk.D["QQQ"]["close"], days).pct_change()[T.index]
pos = t[t.方向 > 0].groupby("日期").净利占净值.sum().reindex(T.index).fillna(0)
neg = t[t.方向 < 0].groupby("日期").净利占净值.sum().reindex(T.index).fillna(0)
SR = lambda x: x.mean() / x.std() * 252 ** .5
beta = lambda x: np.cov(x, q)[0, 1] / q.var()
x = pd.DataFrame({"毛": F0.r, "净": T.r, "成本": (T.滑点 + T.规费) / nav0, "换手": T.日内成交额 / nav0, "多": pos, "空": neg, "波段": sw, "QQQ": q})
tt = t.groupby("日期").净利占净值.agg(赚=lambda v: v[v > 0].sum(), 亏=lambda v: v[v <= 0].sum(), 笔="size").reindex(T.index).fillna(0)
roll = {}
for m, w in ((3, 63), (6, 126), (12, 252), (24, 504), (36, 756)):
    r = x.rolling(w)
    bt = lambda c: x[c].rolling(w).cov(x.QQQ) / x.QQQ.rolling(w).var()
    o = pd.DataFrame({"毛阿尔法年": (x.毛.rolling(w).mean() - bt("毛") * x.QQQ.rolling(w).mean()) * 252, "净阿尔法年": (x.净.rolling(w).mean() - bt("净") * x.QQQ.rolling(w).mean()) * 252, "夏普": x.净.rolling(w).mean() / x.净.rolling(w).std() * 252 ** .5, "成本年": x.成本.rolling(w).mean() * 252, "换手年": x.换手.rolling(w).mean() * 252,
                      "盈亏比PF": tt.赚.rolling(w).sum() / -tt.亏.rolling(w).sum(), "每笔期望bp": (tt.赚 + tt.亏).rolling(w).sum() / tt.笔.rolling(w).sum() * 1e4, "多头年": x.多.rolling(w).mean() * 252, "空头年": x.空.rolling(w).mean() * 252, "和波段相关": x.净.rolling(w).corr(x.波段)}).dropna()
    o.to_parquet(RAW / f"s4_rolling_{m}m.parquet")
    roll[f"滚动 {m} 个月"] = {"最近": o.夏普.iloc[-1], "夏普中位": o.夏普.median(), "夏普最差": o.夏普.min(), "夏普为负的时间": (o.夏普 < 0).mean(), "净阿尔法中位": o.净阿尔法年.median(), "净阿尔法最近": o.净阿尔法年.iloc[-1], "净阿尔法最差": o.净阿尔法年.min(), "空头年中位": o.空头年.median(), "多头年中位": o.多头年.median(), "和波段相关中位": o.和波段相关.median()}
roll = pd.DataFrame(roll).T
roll.to_csv(RAW / "s4_rolling_summary.csv", encoding="utf-8-sig")
print(roll.round(3).to_string())

A = {}
# 1、14 多空
for lab, v in (("做多", t[t.方向 > 0]), ("做空", t[t.方向 < 0])):
    A[f"1 {lab}"] = {"算术年净%": v.净利占净值.sum() / len(T) * 25200, "算术年毛%": v.毛利占净值.sum() / len(T) * 25200, "成本%": v.成本占净值.sum() / len(T) * 25200, "笔数": len(v), "胜率": (v.净利 > 0).mean()}
# 3、4 时间段里的毛利（按持仓经过的时段分，不是按开仓时间）
o, P = desk.D["TQQQ"]["o"], T.日内满仓等效倍.reindex(days).fillna(0).to_numpy() / 3
k = np.isin(days, T.index)
w = desk.way
ret = np.diff(np.c_[o[:, DEC + 1], o[:, 389]], axis=1) / o[:, :1]
g = (w * ret * P[:, None])[k]
for lab, a, b_ in (("10:00–11:30", 29, 119), ("11:30–13:30", 119, 239), ("13:30–15:00", 239, 329), ("15:00–15:59", 329, 390)):
    m = (DEC >= a) & (DEC < b_)
    v = g[:, m].sum(1)
    A[f"3/4 持仓经过 {lab}"] = {"算术年毛%": v.mean() * 25200, "t": v.mean() / v.std() * len(v) ** .5, "前半段%": v[:len(v) // 2].mean() * 25200, "后半段%": v[len(v) // 2:].mean() * 25200}
am = (np.log(desk.D["QQQ"]["o"][:, 120] / desk.D["QQQ"]["o"][:, 0]))[k]
pm = (np.log(desk.D["QQQ"]["o"][:, 389] / desk.D["QQQ"]["o"][:, 120]))[k]
A["3/4 QQQ 上午和下午涨跌的相关"] = {"t": np.corrcoef(np.nan_to_num(am), np.nan_to_num(pm))[0, 1] * len(am) ** .5, "算术年毛%": np.corrcoef(np.nan_to_num(am), np.nan_to_num(pm))[0, 1]}
# 9 极端趋势日
d = T.r.sort_values(ascending=False)
for f in (.01, .02, .05, .10):
    m = int(len(d) * f)
    A[f"9 去掉最赚的 {f:.0%} 天（{m} 天）"] = {"算术年净%": d.iloc[m:].sum() / len(d) * 25200, "这些天占总净利": d.iloc[:m].sum() / d.sum()}
    A[f"9 去掉最赔的 {f:.0%} 天（{m} 天）"] = {"算术年净%": d.iloc[:-m].sum() / len(d) * 25200}
abs_ = abs(np.log(desk.D["QQQ"]["o"][:, 389] / desk.D["QQQ"]["o"][:, 0]))[k] / np.where(s.mk.vol(14) > 0, s.mk.vol(14), np.nan)[k]
c = pd.qcut(pd.Series(abs_, T.index), 5, labels=["最平的 1/5", "2", "3", "4", "趋势最强的 1/5"])
for lab, v in T.r.groupby(c, observed=True):
    A[f"9 当天开收涨跌幅（事后）：{lab}"] = {"日均净bp": v.mean() * 1e4, "算术年净%": v.sum() / len(d) * 25200, "胜率": (v > 0).mean()}
# 12 波动环境（事前）
vix = pd.to_numeric(pd.read_csv(ev.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(days, method="ffill").shift()[T.index]
for lab, v in T.r.groupby(pd.cut(vix, [0, 13, 16, 20, 25, 100], labels=["13 以下", "13–16", "16–20", "20–25", "25 以上"]), observed=True):
    A[f"12 昨天 VIX {lab}"] = {"日均净bp": v.mean() * 1e4, "天数": len(v), "t": v.mean() / v.std() * len(v) ** .5, "夏普": SR(v)}
# 13 TQQQ 对 QQQ：同一套信号，零成本、名义 1bp、实测口径
for lab, o_ in (("零成本", dict(bp=0.0, fee=0.0)), ("每边 1bp（按实际成交金额）", {}), ("每边 2bp", dict(bp=2.0, fee=6e-5))):
    a, b = desk.run(w=z0, bills=False, **o_).r, desk.run(w=z0, bills=False, trade="QQQ", **o_).r
    A[f"13 TQQQ，{lab}"] = {"年化": ev.stats(a)["年化"], "夏普": SR(a)}
    A[f"13 QQQ，{lab}"] = {"年化": ev.stats(b)["年化"], "夏普": SR(b)}
A["13 QQQ，每边 0.35bp（盘口实测）"] = {"年化": ev.stats(desk.run(w=z0, bills=False, trade="QQQ", bp=.35).r)["年化"]}
# 15 大跌保护
b_ = q
for lab, m in (("QQQ 跌超 2% 的天", b_ < -.02), ("其中 2016–2020", (b_ < -.02) & (b_.index < "2021")), ("其中 2021–2026", (b_ < -.02) & (b_.index >= "2021"))):
    v = T.r[m]
    A[f"15 {lab}"] = {"天数": len(v), "日均净bp": v.mean() * 1e4, "胜率": (v > 0).mean(), "t": v.mean() / v.std() * len(v) ** .5}
mo = (1 + pd.DataFrame({"日内": T.r, "QQQ": q})).resample("ME").prod() - 1
m = mo[mo.QQQ < -.05]
A["15 QQQ 单月跌超 5% 的月份"] = {"天数": len(m), "日均净bp": m.日内.mean() * 1e4, "胜率": (m.日内 > 0).mean()}
A = pd.DataFrame(A).T
A.to_csv(RAW / "s4_questions.csv", encoding="utf-8-sig")
print(A.round(3).to_string(na_rep=""))

# 10、11 2024-06 以后衰减：毛、净、成本；断点自己挑过，所以另做“任取断点里最大差”的检验
cut = T.index >= "2024-06-01"
D = {}
rng = np.random.default_rng(ev.SEED)
for lab, y in (("毛（零成本）", F0.r), ("净", T.r), ("毛，去掉仓位变化（1 倍口径）", (F0.r / T.日内满仓等效倍).fillna(0))):
    y = y.to_numpy()
    obs = SR(y[cut]) - SR(y[~cut])
    ix = boot(len(y), 4000, 21, ev.SEED)
    yy = y[ix]
    f = lambda a: a.mean(1) / a.std(1) * 252 ** .5
    dd = f(yy[:, cut]) - f(yy[:, ~cut])
    cs = lambda a: np.cumsum(np.c_[np.zeros(len(a)), a], 1)
    def scan(a):
        c1, N = cs(a), a.shape[1]
        j = np.arange(252, N - 252, 21)
        L_, R_ = c1[:, j] / j, (c1[:, [-1]] - c1[:, j]) / (N - j)
        return ((R_ - L_) / a.std(1)[:, None] / np.sqrt(1 / j + 1 / (N - j))).min(1)
    s0 = scan(y[None])[0]
    D[lab] = {"之前夏普": SR(y[~cut]), "之后夏普": SR(y[cut]), "差": obs, "单边 p（断点已指定）": (dd <= obs).mean(), "单边 p（断点是看过数据后挑的，校正后）": (scan(yy) <= s0).mean(), "之前年%": y[~cut].mean() * 25200, "之后年%": y[cut].mean() * 25200}
D = pd.DataFrame(D).T
D.loc["成本年%", ["之前年%", "之后年%"]] = [x.成本[~cut].mean() * 25200, x.成本[cut].mean() * 25200]
D.to_csv(RAW / "s4_decay.csv", encoding="utf-8-sig")
print(D.round(3).to_string())
# 6 份：各自单独和 1/2/3/6/30 份
rows = {}
tr = s.tranche()
for a in range(6):
    y = np.zeros(tr.shape)
    j = np.arange(a, 71)
    y[:, j] = tr[:, j - (j - a) % 6]
    r = desk.run(way=y, w=z0, bills=False)
    rows[f"只用第 {a + 1} 份（{(570 + 30 + 5 * a) // 60}:{(570 + 30 + 5 * a) % 60:02d} 起每半小时）"] = ev.stats(r.r, None, r) | {"r": r.r}
R = pd.DataFrame({k: v.pop("r") for k, v in rows.items()})
rows["六份一起"] = ev.stats(T.r, None, T)
rows = pd.DataFrame(rows).T
rows["和其余五份平均相关"] = pd.Series({c: R[c].corr(R.drop(columns=c).mean(axis=1)) for c in R})
rows.to_csv(RAW / "s4_tranches.csv", encoding="utf-8-sig")
print(rows.round(3).to_string())
