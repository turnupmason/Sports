"""问题01、04、06：A2 对照表；敞口从哪来；七个风控版本。成本用实测。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "Tests")]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa
from test_engine3 import CASES  # noqa

pd.DataFrame([(n, a, b, E.settle_on(b, a, .4, 60.0), E.settle_on(b, a, .4, 60.0) - a) for n, a, b, _ in CASES], columns=["情形", "当前持仓", "目标持仓", "动完之后", "下单股数"]).to_csv(RAW / "p1_a2_table.csv", index=False, encoding="utf-8-sig")
bp = E.measured()
sh = lambda T: E.stats(T.r, T)
V = {"R0 冻结版": {}, "R1 严守 1.9": dict(strict=True, trim=True), "R2 严守 1.75": dict(strict=True, trim=True, cap=1.75), "R3 严守 1.5": dict(strict=True, trim=True, cap=1.5), "R4 15:51 先算剩余额度": dict(strict=True), "R5a 波段挪到 15:59": dict(mode=1), "R5b 日内 15:51 先平": dict(mode=2)}
rows, base, daily = [], {}, {}
for v, thr in (("B+", 0.0), ("A2", .4)):
    for k, o in V.items():
        T, p, L = E.bplus(thr=thr, bp=bp, log=True, **o)
        q = sh(T)
        daily[f"{v} {k}"] = T.r
        base.setdefault(v, q)
        g, m2 = T.最大等效倍, T["1551后最大"]
        gapday = (T.收盘等效倍 * .2)
        rows.append({"版本": v, "风控": k, **{c: q[c] for c in ("年化", "回撤", "盘中回撤", "夏普", "卡玛", "换手", "成本年", "CVaR95", "最差12月")}, "年化变化": q["年化"] - base[v]["年化"], "回撤变化": q["回撤"] - base[v]["回撤"], "夏普变化": q["夏普"] - base[v]["夏普"],
                     "历史最高等效倍": g.max(), "15:51后最高": m2.max(), "15:51前最高": T["1551前最大"].max(), "超1.9天数": int((g > 1.9).sum()), "超1.95天数": int((g > 1.95).sum()), "超2天数": int((g > 2).sum()), "超2.2天数": int((g > 2.2).sum()), "超1.9分钟": T["超1.9分钟"].sum(), "超2分钟": T["超2.0分钟"].sum(), "最高净敞口": T.最大净敞口倍.max(), "最高保证金倍": T.最大保证金倍.max(),
                     "超限期间累计盈亏（占本金%合计）": (T.超限盈亏 / T.nav.shift().fillna(1e4)).sum() * 100, "超限期间最差一分钟": T.超限最差.min(), "尾盘跌5%时多亏（占本金）": max((m2 - 1.9).max(), 0) * .05, "隔夜跳空跌10%的损失": T.收盘等效倍.max() * .10, "2022年": (1 + T.r["2022"]).prod() - 1})
R = pd.DataFrame(rows)
R.to_csv(RAW / "p4_risk_versions.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(daily).to_parquet(RAW / "p4_risk_daily.parquet")
T, _, L = E.bplus(bp=bp, log=True)
T.to_csv(RAW / "p4_bplus_daily.csv", encoding="utf-8-sig")
E.bplus(bp=bp, thr=.4)[0].to_csv(RAW / "p4_a2_daily.csv", encoding="utf-8-sig")
# 超限从哪来：15:51 以后＝两条腿同时在；15:51 前又分“开仓那一刻就超”和“开仓时没超、后来涨跌推上去的”
over = T[T.最大等效倍 > 1.9]
x = L[(L.腿 == 0) & (L.原仓.abs() < L.目标.abs())].copy()
C = E.block(("QQQM", "SGOV", "TQQQ"))
days = M.cal()[0]
at = days.get_indexer(x.日期)
m = x.成交分钟.astype(int).to_numpy()
qS = pd.Series(L[L.腿 == 1].groupby("日期").股数.sum()).reindex(T.index).fillna(0).cumsum().shift().fillna(0)
hold = qS.reindex(x.日期).to_numpy()
eq = T.nav.shift().fillna(1e4).reindex(x.日期).to_numpy()
x["成交后等效倍"] = (x.目标.abs() * 3 * x.价 + hold * C[1][0][at, m]) / eq
act = set(x[x.成交后等效倍 > 1.905].日期)
kind = np.where(over["1551后最大"] > np.maximum(over["1551前最大"], 1.9), "15:51 加波段时日内没平", np.where(over.index.isin(act), "开仓成交那刻就略超（价格在判断后变了）", "开仓后价格涨跌推上去"))
S = pd.DataFrame({"类": kind, "最高": over.最大等效倍.to_numpy(), "超限分钟": over["超1.9分钟"].to_numpy(), "超限盈亏%": (over.超限盈亏 / T.nav.shift().fillna(1e4).reindex(over.index)).to_numpy() * 100}, over.index)
S.groupby("类").agg(天数=("最高", "size"), 最高倍=("最高", "max"), 平均倍=("最高", "mean"), 平均每天分钟=("超限分钟", "mean"), 累计盈亏百分点=("超限盈亏%", "sum")).to_csv(RAW / "p4_over_reasons.csv", encoding="utf-8-sig")
S.to_csv(RAW / "p4_over_days.csv", encoding="utf-8-sig")
print(R[["版本", "风控", "年化", "回撤", "夏普", "历史最高等效倍", "15:51后最高", "超1.9天数", "超1.95天数", "超2天数", "超1.9分钟", "成本年"]].round(4).to_string())
print(pd.read_csv(RAW / "p4_over_reasons.csv").to_string())
