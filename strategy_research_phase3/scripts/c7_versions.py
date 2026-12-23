"""把要放在一起比的版本收拢成一张表：versions.csv、versions_daily.parquet（压力、蒙特卡洛、税、前向都读它）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts"), str(HERE.parent)]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa
from c6_portfolio import NAME, boot_sharpe, play, weights  # noqa
from health import after_tax  # noqa

bp = E.measured()
up = json.loads((HERE / "configs/cost_model.json").read_text()).get("bp_high", {})
hi = {k: (v["normal"], v["swing_1551"], v["flat_1559"]) for k, v in up.items()}
Q = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}
f = M.riskfree()
q, spy, sg = E.hold("QQQ")[M.START:M.END], E.hold("SPY")[M.START:M.END], E.hold("SGOV")[M.START:M.END]


def mix(a, b, k):
    """每月第一个交易日调回 k:1-k。"""
    out, wa, wb = [], k, 1 - k
    mo = a.index.to_period("M")
    for i in range(len(a)):
        if i and mo[i] != mo[i - 1]:
            t = wa + wb
            wa, wb = k * t, (1 - k) * t
        o = wa + wb
        wa, wb = wa * (1 + a.iloc[i]), wb * (1 + b.iloc[i])
        out.append((wa + wb) / o - 1)
    return pd.Series(out, a.index)


RUN = {"B（QQQ 成交）": dict(legs=Q, bills=False), "B+（TQQQ＋短债）": dict(legs=E.FIRST), "A2（TQQQ＋短债）": dict(legs=E.FIRST, thr=.4), "A2 配 QQQ（＋短债）": dict(legs=Q, thr=.4), "A2 严守1.9倍": dict(legs=E.FIRST, thr=.4, strict=True, trim=True), "A2 严守1.5倍": dict(legs=E.FIRST, thr=.4, strict=True, trim=True, cap=1.5), "A2 只用七成本金（探索）": dict(legs=E.FIRST, thr=.4, f=[.7])}
PF = {"P07": .0, "P09": 0, "P10": 0, "P13": 0, "P14": 0}
T, T2, T1, Th = {}, {}, {}, {}
two = {k: tuple(np.array(v) * 2) for k, v in bp.items()}
for k, o in RUN.items():
    T[k], T2[k], T1[k] = E.run(["QQQ"], bp=bp, **o)[0], E.run(["QQQ"], bp=two, fee=6e-5, **o)[0], E.run(["QQQ"], bp=1.0, **o)[0]
    Th[k] = E.run(["QQQ"], bp=hi or bp, **o)[0]
for p in PF:
    s, F = weights(p)
    k = f"{p} {NAME[p]}"
    T[k], T2[k], T1[k], Th[k] = play(s, F)[0], play(s, F, bp=two, fee=6e-5)[0], play(s, F, bp=1.0)[0], play(s, F, bp=hi or bp)[0]
R = {k: t.r for k, t in T.items()} | {"一直拿 QQQ": q, "一直拿 SPY": spy, "三分之二 QQQ＋短债": mix(q, sg, 2 / 3)}
D = pd.DataFrame(R)
D.to_parquet(RAW / "versions_daily.parquet")
d2 = pd.read_parquet(RAW / "c6_daily.parquet")
rows = []
base, a2 = R["B+（TQQQ＋短债）"], R["A2（TQQQ＋短债）"]
for k, r in R.items():
    t = T.get(k)
    s = E.stats(r, t, q.reindex(r.index) if k != "一直拿 QQQ" else None)
    x = r - f.reindex(r.index)
    e = (1 + r).cumprod()
    n = (r.index >= "2024-06-01")
    g = {"起点": str(r.index[0].date()), **s, "税后年化（旧粗算，税表见税务）": after_tax(r, .2975), "1bp年化": E.stats(T1[k].r)["年化"] if k in T1 else np.nan, "成本翻倍年化": E.stats(T2[k].r)["年化"] if k in T2 else np.nan, "成本取95%上限年化": E.stats(Th[k].r)["年化"] if k in Th else np.nan, "2018年": (1 + r["2018"]).prod() - 1, "2022年": (1 + r["2022"]).prod() - 1, "2024-06起年化": E.stats(r[n])["年化"], "2024-06起夏普": E.stats(r[n])["夏普"]}
    for w in (.3, .5):
        g[f"超额收益少{w:.0%}后年化"] = E.stats(r - w * x.mean())["年化"]
    m = r.index.isin(a2.index)
    if k not in ("B+（TQQQ＋短债）",):
        y = base.reindex(r.index) - f.reindex(r.index)
        d, p, lo, h = boot_sharpe(x.to_numpy(), y.to_numpy())
        g |= {"比B+夏普差": d, "比B+ p": p, "差低": lo, "差高": h}
    # 组合里标的相关都升 0.3 时，波动会放大几倍（粗算，用份额和各自波动）
    if k[:3] in PF:
        from c6_portfolio import solo
        ss, F = weights(k[:3])
        w = F[:, np.isin(M.cal()[0], r.index)].mean(1)
        X = solo("A2整套")[ss].reindex(r.index).fillna(0)
        v, C = X.std().to_numpy() * w, X.corr().fillna(0).to_numpy()
        C2 = np.where(np.eye(len(C)) > 0, 1, np.minimum(C + .3, 1))
        g["相关升高波动倍数"] = np.sqrt((v @ C2 @ v) / (v @ C @ v))
    rows.append(pd.Series(g, name=k))
t = pd.DataFrame(rows)
t.to_csv(RAW / "versions.csv", encoding="utf-8-sig")
# 同一起点（2016-10-03）的公平对照
c = D.dropna()
pd.DataFrame({k: E.stats(c[k]) for k in c}).T.to_csv(RAW / "versions_common.csv", encoding="utf-8-sig")
print(t[["年化", "回撤", "夏普", "索提诺", "卡玛", "1bp年化", "成本翻倍年化", "成本取95%上限年化", "2018年", "2022年", "超额收益少50%后年化", "比B+夏普差", "比B+ p"]].round(4).to_string())
