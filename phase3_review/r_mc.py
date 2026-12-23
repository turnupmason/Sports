"""第 12 项：全程（2016-02-01 起）和共同区间（2016-10-03 起）各重做蒙特卡洛。5 年＝1,260 天，21 天一块，每格 100,000 条，种子固定，所有策略和基准抽同一串日期。约 1 分钟。
这是“以后像历史那样重排”的条件估计，不是预测。收益减半是人为压力。"""
import numpy as np
import pandas as pd

import boot
from boot import CFG, COMMON, FULL, M, OUT
from c10_mc import setup, sim, summary

RUNS, SEED, D = CFG["蒙特卡洛"]["条数"] if isinstance(CFG.get("蒙特卡洛"), dict) else 100_000, boot.SEED, 1260
V = pd.read_parquet(OUT / "main_daily.parquet")
H = pd.read_parquet(OUT / "h_daily.parquet")
V["H18 七成A2＋30%GLD（探索）"], V["H20 七成A2＋15%GLD＋15%IEF（探索）"] = H.iloc[:, 1], H.iloc[:, 2]
KEY = ["B+", "A2", "七成A2", "A2用QQQ", "H18 七成A2＋30%GLD（探索）", "H20 七成A2＋15%GLD＋15%IEF（探索）", "一直拿 QQQ", "一直拿 SPY", "三分之二 QQQ＋短债", "六成标普＋四成中期国债", next(c for c in V if "跌得一样深" in c)]


def period(name, a):
    R = V.loc[a:, KEY]
    ix = R.index
    st, rf = setup(ix), M.riskfree().reindex(ix).to_numpy()
    q = R["一直拿 QQQ"].to_numpy()
    heavy = np.flatnonzero(q <= np.quantile(q, .05))
    rows, keep = [], {}
    for v in R:
        r = R[v].to_numpy()
        for sc, x in (("像历史一样", r), ("超额收益减半（压力，不是预测）", r - .5 * (r - rf).mean())):
            o = sim(x.astype(float), D, RUNS, 21, 0, SEED, *st, heavy)
            keep[v, sc] = o
            s = summary(o, D)
            rows.append({"区间": name, "版本": v, "情景": sc, "条数": RUNS, "块": 21, **{k: s[k] for k in ("年化P5", "年化中位", "年化P95", "终值P5", "终值中位", "终值P95", "回撤P50", "回撤P95", "回撤P99", "期末亏本", "回撤超20%", "回撤超30%")}})
        for b in (5, 63):
            s = summary(sim(r.astype(float), D, RUNS, b, 0, SEED, *st, heavy), D)
            rows.append({"区间": name, "版本": v, "情景": "像历史一样", "条数": RUNS, "块": b, **{k: s[k] for k in ("年化P5", "年化中位", "年化P95", "回撤P50", "回撤P95", "回撤P99", "期末亏本", "回撤超20%")}})
    pair = []
    y = lambda o: o[:, 0] ** (1 / 5) - 1
    for a_, b_ in [(x, "一直拿 QQQ") for x in KEY[:6]] + [(x, "一直拿 SPY") for x in KEY[:4]] + [("A2", "B+"), ("七成A2", "B+"), ("七成A2", "A2"), (KEY[4], "七成A2"), (KEY[5], "七成A2"), ("A2", KEY[-1]), ("七成A2", "六成标普＋四成中期国债")]:
        for sc in ("像历史一样", "超额收益减半（压力，不是预测）"):
            p, z = keep[a_, sc], keep[b_, "像历史一样" if b_.startswith(("一直", "六成", "三分")) or "跌得" in b_ else sc]
            g, dd = y(p) - y(z), p[:, 1] - z[:, 1]
            pair.append({"区间": name, "谁": a_, "减谁": b_, "情景": sc, "年化差中位": np.median(g), "年化差P5": np.quantile(g, .05), "年化差P95": np.quantile(g, .95), "赚得比对方多的路径": (g > 0).mean(), "回撤差中位": np.median(dd), "跌得比对方浅的路径": (dd < 0).mean()})
    return rows, pair


if __name__ == "__main__":
    A = [period("全程 2016-02-01 起", FULL), period("共同区间 2016-10-03 起", COMMON)]
    t, p = boot.save(pd.DataFrame([r for a in A for r in a[0]]), "mc"), boot.save(pd.DataFrame([r for a in A for r in a[1]]), "mc_pairs")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(t[t.块 == 21][["区间", "版本", "情景", "年化P5", "年化中位", "年化P95", "回撤P50", "回撤P95", "回撤P99", "期末亏本", "回撤超20%"]].round(4).to_string())
    print(t[(t.块 != 21)][["区间", "版本", "块", "回撤P95"]].pivot_table(index=["区间", "版本"], columns="块", values="回撤P95").round(4))
    print(p.round(4).to_string())
