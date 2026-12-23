"""盈利集中度重测（用户点名）：日内、波段分开删；六份合并成一笔持仓再删；按交易日看；附随机对照——同样形状的收益，任何策略删掉最好的几笔都会难看。"""
import numpy as np
import pandas as pd

import ev
import trades
from ev import RAW

desk = ev.Desk()
T, L = desk.run(log=True)
nav0 = T.nav.shift().fillna(1e4)
i6, sw, ep = trades.intraday(desk, T), trades.swing(desk, T), trades.episodes(T, L)
r = T.r
base = ev.stats(r, desk.rf)
rows = {}


def drop(lab, x, day, n, val="净利占净值"):
    """x 里最赚的 n 笔拿掉：把这些笔的净利从它们结束那天的日收益里扣掉。"""
    k = x.nlargest(n, val)
    rr = r - k.groupby(day)[val].sum().reindex(r.index).fillna(0)
    q = ev.stats(rr, desk.rf)
    p = x[val]
    rows[lab] = {"总笔数": len(x), "删掉笔数": n, "它们占全部净利": k[val].sum() / p.sum(), "它们占全部盈利笔": k[val].sum() / p[p > 0].sum(), "删后组合年化": q["年化"], "删后组合夏普": q["夏普"], "删后组合回撤": q["回撤"], "这条腿删后还剩（算术年%）": (p.sum() - k[val].sum()) / len(r) * 25200, "这条腿原来（算术年%）": p.sum() / len(r) * 25200}


both = pd.concat([i6[["日期", "净利占净值"]].assign(日=i6.日期, 类="日内"), sw[["净利占净值"]].assign(日=sw.出场日, 类="波段")])
n = round(len(both) * .005)
top = both.nlargest(n, "净利占净值")
rows["原测法：日内每份、波段每条规则混在一起取前 0.5%"] = {"总笔数": len(both), "删掉笔数": n, "它们占全部净利": top.净利占净值.sum() / both.净利占净值.sum(), "删后组合年化": ev.stats(r - top.groupby("日").净利占净值.sum().reindex(r.index).fillna(0))["年化"], "其中波段笔数": (top.类 == "波段").sum()}
for f in (.005, .01, .05):
    drop(f"日内每份：删最赚的 {f:.1%}", i6, "日期", round(len(i6) * f))
    drop(f"波段每条规则：删最赚的 {f:.1%}", sw, "出场日", max(1, round(len(sw) * f)))
    drop(f"日内六份合并成一笔持仓：删最赚的 {f:.1%}", ep, "日期", round(len(ep) * f))
# 波段合并：QQQM 从加仓前净仓 0 到回 0
h = L[L.代码 == "QQQM"].groupby("日期").持股后.last().reindex(T.index).ffill().fillna(0)
g = (h.shift().fillna(0) > 0) | (h > 0)
div = pd.Series(desk.D["QQQM"]["div"], desk.days).reindex(T.index) * h.shift().fillna(0)
cost = L[L.代码 == "QQQM"].groupby("日期")[["滑点", "规费"]].sum().sum(axis=1).reindex(T.index).fillna(0)
pnl = (T.波段毛利 + div - cost) / nav0
new = g & ((h.shift().fillna(0) == 0))
eid = new.cumsum()[g]
swm = pnl[g].groupby(eid).agg(净利占净值="sum").assign(结束=pd.Series(g[g].index, g[g].index).groupby(eid).last(), 天数=eid.groupby(eid).size())
for f in (.005, .01, .05):
    drop(f"波段四条合并成一笔持仓：删最赚的 {f:.1%}", swm, "结束", max(1, round(len(swm) * f)))
# 按交易日
for f in (.005, .01, .05):
    m = round(len(r) * f)
    k = r.nlargest(m)
    rows[f"按交易日：删组合最赚的 {f:.1%} 天"] = {"总笔数": len(r), "删掉笔数": m, "它们占全部净利": k.sum() / r.sum(), "删后组合年化": ev.stats(r.where(~r.index.isin(k.index), 0))["年化"]}
    q = pd.Series(desk.D["QQQ"]["close"] + desk.D["QQQ"]["div"], desk.days) / pd.Series(desk.D["QQQ"]["close"], desk.days).shift() - 1
    q = q[r.index]
    k = q.nlargest(m)
    rows[f"对照：QQQ 自己删最赚的 {f:.1%} 天"] = {"总笔数": len(r), "删掉笔数": m, "它们占全部净利": k.sum() / q.sum(), "删后组合年化": ev.stats(q.where(~q.index.isin(k.index), 0))["年化"]}
    k = r.nsmallest(m)
    rows[f"反过来：删组合最赔的 {f:.1%} 天"] = {"总笔数": len(r), "删掉笔数": m, "删后组合年化": ev.stats(r.where(~r.index.isin(k.index), 0))["年化"]}
# 随机对照：同样胜率、同样波动的正态收益，删最好 1% 天的剩余年化
z = np.random.default_rng(ev.SEED).normal(r.mean(), r.std(), (4000, len(r)))
z.sort(1)
m = round(len(r) * .01)
left = z[:, :-m].sum(1) / len(r) * 252
rows["对照：同均值同波动的正态收益，删最赚 1% 天后算术年收益（中位）"] = {"删后组合年化": np.median(left)}
rows["同口径：B+ 删最赚 1% 天后算术年收益"] = {"删后组合年化": np.sort(r)[:-m].sum() / len(r) * 252}
out = pd.DataFrame(rows).T
out.insert(0, "原组合年化", base["年化"])
out.to_csv(RAW / "s2_concentration.csv", encoding="utf-8-sig")
print(out.astype(float).round(4).to_string(na_rep=""))
yr = r.groupby(r.index.year).sum()
print("最赚 1% 的天落在哪些年：", r.nlargest(m).index.year.value_counts().sort_index().to_dict())
i6.to_parquet(RAW / "s2_trades_intraday.parquet"); sw.to_csv(RAW / "s2_trades_swing.csv", index=False, encoding="utf-8-sig"); ep.to_csv(RAW / "s2_trades_intraday_merged.csv", index=False, encoding="utf-8-sig"); swm.to_csv(RAW / "s2_trades_swing_merged.csv", encoding="utf-8-sig")
