"""阶段六：波段四条规则 12 项；阶段七：同风险对照。"""
import numpy as np
import pandas as pd

import ev
import trades
from ev import RAW
from exp import EXP

desk = ev.Desk()
s, rf = desk.s, desk.rf
f = rf[ev.START:ev.END]
T0, L0 = desk.run(log=True)
q = (pd.Series(desk.D["QQQ"]["close"] + desk.D["QQQ"]["div"], desk.days) / pd.Series(desk.D["QQQ"]["close"], desk.days).shift() - 1)[f.index]
rule = {"RSI2 超跌": s.sw.cut(s.sw.oversold()), "连跌三天": s.sw.cut(s.sw.drops()), "MACD 零轴": s.sw.cut(s.sw.macd()), "站上 50 日线": s.sw.cut(s.sw.above())}
R = {k: desk.run(w=v, mult=1.0, band=.01, intraday=False, bills=False) for k, v in rule.items()}
D = pd.DataFrame({k: t.r for k, t in R.items()})
intr = desk.run(w=np.zeros(s.n), bills=False).r
vote = desk.run(intraday=False, bills=False).r
SR = lambda x: x.mean() / x.std() * 252 ** .5
tr = trades.swing(desk, T0)
# 事前可知的行情分段：昨收 vs 200 日线、过去 60 天涨跌
px = pd.Series(desk.D["QQQ"]["close"], desk.days)
long_ = s.sw.c
up = ((long_ / long_.rolling(200).mean() - 1).shift()).reindex(f.index)
state = pd.Series(np.where(up > .03, "牛市（高于200日线3%）", np.where(up < -.03, "熊市（低于200日线3%）", "震荡（200日线±3%）")), f.index)
w_real = {k: pd.Series(v, desk.days)[f.index] for k, v in rule.items()}
night = pd.Series(desk.D["QQQM"]["o"][:, 0], desk.days) / pd.Series(desk.D["QQQM"]["close"], desk.days).shift() - 1
mix = vote - 0
out = {}
for k in rule:
    r, t = D[k], tr[tr.规则 == k]
    on = w_real[k].shift().fillna(0) > 0
    ar = {}
    for lab in state.unique():
        m = state == lab
        ar[lab + " 日均bp"] = r[m].mean() * 1e4
    p = t.净利占净值.sort_values(ascending=False)
    x = r * .375
    out[k] = {"年化（1 倍）": ev.stats(r)["年化"], "回撤（1 倍）": ev.stats(r)["回撤"], "夏普": SR(r - f * on), "拿着的天": on.mean(), **ar, "笔数": len(t), "胜率": (t.净利 > 0).mean(), "持有天数中位": t.持有交易日.median(), "持有天数P90": t.持有交易日.quantile(.9), "最长持有": t.持有交易日.max(),
              "最赚 5 笔占净利": p.iloc[:5].sum() / p.sum(), "最差一夜跳空": night[f.index][on].min(), "隔夜部分年%": (night[f.index] * on).mean() * 25200, "白天部分年%": (r - night[f.index] * on).mean() * 25200, "占波段风险": np.cov(x, D.sum(axis=1) * .375)[0, 1] / (D.sum(axis=1) * .375).var(), "2022 年": (1 + r["2022"]).prod() - 1}
m = {"Q1": "RSI2 超跌", "Q2": "连跌三天", "Q3": "MACD 零轴", "Q4": "站上 50 日线"}
e6 = pd.read_csv(RAW / "exp_6.csv", index_col=0)
for a, k in m.items():
    out[k] |= {"删掉它：组合年化变化": e6.年化[a] - e6.年化["对照"], "删掉它：组合夏普变化": e6.夏普[a] - e6.夏普["对照"], "删掉它：回撤变化": e6.回撤[a] - e6.回撤["对照"], "删掉它：2022 变化": e6["2022年"][a] - e6["2022年"]["对照"]}
out = pd.DataFrame(out)
out.to_csv(RAW / "s6_rules.csv", encoding="utf-8-sig")
print(out.round(3).to_string())
W = pd.DataFrame(w_real) > 0
n = W.sum(axis=1)
print("同时拿着几条的天数占比", n.value_counts(normalize=True).sort_index().round(3).to_dict())
c, q5 = D.corr(), D.quantile(.05)
tail = pd.DataFrame({a: {b: ((D[a] <= q5[a]) & (D[b] <= q5[b])).sum() / (D[a] <= q5[a]).sum() for b in D} for a in D})
ov = pd.DataFrame({a: {b: (W[a] & W[b]).sum() / W[b].sum() for b in W} for a in W})
pd.concat({"日收益相关": c, "尾部同时最差5%的比例": tail, "重叠（行拿着时列也拿着）": ov}).to_csv(RAW / "s6_corr.csv", encoding="utf-8-sig")
print(c.round(2).to_string(), "\n", tail.round(2).to_string(), "\n", ov.round(2).to_string())

# 同风险对照：把每个仓位方案的超额收益整体缩放到 B+ 的波动（只比夏普、回撤），不把加杠杆说成变强
rows = {}
for tag in (6, 7):
    d = pd.read_parquet(RAW / f"exp_{tag}_daily.parquet")
    e = pd.read_csv(RAW / f"exp_{tag}.csv", index_col=0)
    for i in d:
        x = d[i] - f
        k = (d["对照"] - f).std() / x.std()
        y = x * k + f
        g = ev.stats(y)
        ap = (1 + y).groupby(y.index.year).prod() - 1
        rows[i] = {"设置": e.设置.get(i, "") if i != "对照" else "修正版 B+", "缩放倍数": k, "同波动年化": g["年化"], "同波动回撤": g["回撤"], "夏普": SR(x), "同波动2022": ap[2022], "原年化": ev.stats(d[i])["年化"], "原波动": d[i].std() * 252 ** .5}
rows = pd.DataFrame(rows).T
rows.to_csv(RAW / "s7_same_risk.csv", encoding="utf-8-sig")
print(rows.to_string(float_format=lambda v: f"{v:.3f}"))

# 总上限：固定其他，只动上限；以及借款天数
cap = {}
for c_ in (1.0, 1.25, 1.5, 1.75, 1.9, 2.0):
    t = desk.run(cap=c_)
    g = ev.stats(t.r, rf, t)
    cap[c_] = {"年化": g["年化"], "回撤": g["回撤"], "夏普": g["夏普"], "卡玛": g["卡玛"], "对数增长": np.log1p(t.r).mean() * 252, "最大保证金占用倍": t.最大保证金占用倍.max(), "盘中最大等效倍": t.最大等效倍.max(), "过夜借钱的天": (t.利息 < 0).mean(), "最差一天": t.r.min()}
cap = pd.DataFrame(cap).T
cap.to_csv(RAW / "s7_caps.csv", encoding="utf-8-sig")
print(cap.round(4).to_string())

# 回撤控制：减仓是否错过反弹
dd = {}
for i, a in (("不控制", (0., 0., 1.)), ("O1 8%减半4%恢复", (.08, .04, .5)), ("O2 10%减半5%恢复", (.10, .05, .5)), ("O3 10%全停", (.10, .05, 0.))):
    t = desk.run(dd=a)
    d_ = t.r - T0.r
    e = T0.nav / T0.nav.cummax() - 1
    dd[i] = {"年化": ev.stats(t.r)["年化"], "回撤": ev.stats(t.r)["回撤"], "期末美元": t.nav.iloc[-1], "回撤期里省下（日差合计%）": d_[d_ > 0].sum() * 100, "错过的反弹（日差合计%）": d_[d_ < 0].sum() * 100, "减仓状态天数": (abs(d_) > 1e-5).sum()}
dd = pd.DataFrame(dd).T
dd.to_csv(RAW / "s7_drawdown_control.csv", encoding="utf-8-sig")
print(dd.round(3).to_string())
