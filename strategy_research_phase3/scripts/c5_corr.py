"""阶段五：标的相关、策略相关、一起亏的概率、聚类、PCA、有效独立份数。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SYMS  # noqa
from c6_portfolio import START, solo  # noqa

D = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
D = D[D.index >= "2018-09-17"]  # 全部标的都有的一段
S = {"标的本身": pd.DataFrame({s: D[f"{s}|T01"] for s in SYMS}), "日内": pd.DataFrame({s: D[f"{s}|T04"] for s in SYMS}), "波段": pd.DataFrame({s: D[f"{s}|T08"] for s in SYMS}), "整套A2": solo("A2整套").reindex(D.index)}
q, vix = S["标的本身"]["QQQ"], pd.to_numeric(pd.read_csv(M.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(D.index, method="ffill").shift()
mine = S["整套A2"]["QQQ"]
e = (1 + mine).cumprod()
rev = (q * q.shift() < 0) & (q.abs() > .015) & (q.shift().abs() > .015)
WHEN = {"全部": q.notna(), "QQQ 跌超1.5%": q < -.015, "QQQ 跌超3%": q < -.03, "QQQ 最差5%的日子": q <= q.quantile(.05), "QQQ 策略在回撤5%以上时": 1 - e / e.cummax() > .05, "VIX 高（前两成）": vix > vix.quantile(.8), "QQQ 涨超1.5%": q > .015, "急转弯（前一天和今天反向都超1.5%）": rev}
rows = []
for k, X in S.items():
    for m in ("pearson", "spearman"):
        X.corr(m).to_csv(RAW / f"c5_corr_{k}_{m}.csv", encoding="utf-8-sig")
    for w, on in WHEN.items():
        C = X[on.reindex(X.index).fillna(False).to_numpy()].corr()
        u = C.to_numpy()[np.triu_indices(len(C), 1)]
        rows.append({"看什么": k, "什么时候": w, "天数": int(on.sum()), "平均两两相关": np.nanmean(u), **{f"{s} 和QQQ": C.loc["QQQ", s] for s in ("SPY", "IWM", "SMH", "XLE", "GLD", "TLT", "UUP")}})
pd.DataFrame(rows).to_csv(RAW / "c5_when.csv", index=False, encoding="utf-8-sig")
S["标的本身"][(WHEN["QQQ 跌超1.5%"])].corr().to_csv(RAW / "c5_corr_标的本身_down.csv", encoding="utf-8-sig")
S["整套A2"][(WHEN["QQQ 跌超1.5%"])].corr().to_csv(RAW / "c5_corr_整套A2_down.csv", encoding="utf-8-sig")
# 逐只：和 QQQ 策略的关系
out = []
for s in SYMS:
    for k in S:
        x, y = S[k][s], S[k]["QQQ"]
        a, b = x <= x.quantile(.05), y <= y.quantile(.05)
        ex = (1 + x).cumprod()
        out.append({"标的": s, "类别": GROUP[s], "看什么": k, "相关": x.corr(y), "秩相关": x.corr(y, "spearman"), "QQQ这边亏的日子里的相关": x[y < 0].corr(y[y < 0]), "尾部同时发生（5%）": (a & b).sum() / max(b.sum(), 1), "同一天都亏": ((x < 0) & (y < 0)).mean(), "QQQ策略回撤时它的年化收益": x[WHEN["QQQ 策略在回撤5%以上时"].to_numpy()].mean() * 252, "同时在回撤5%以上": (((1 - ex / ex.cummax()) > .05) & (1 - e / e.cummax() > .05)).mean()})
pd.DataFrame(out).to_csv(RAW / "c5_pairs.csv", index=False, encoding="utf-8-sig")
roll = {}
for w in (30, 60, 120, 252):
    for s in ("SPY", "IWM", "GLD", "TLT", "SMH"):
        for k in ("标的本身", "整套A2"):
            roll[f"{k}|{s}|{w}"] = S[k][s].rolling(w).corr(S[k]["QQQ"])
pd.DataFrame(roll).iloc[::5].to_csv(RAW / "c5_rolling.csv", encoding="utf-8-sig")
# 主成分、有效份数（特征值熵）、聚类
pc, cl = [], []
for k, X in S.items():
    C = X.corr().fillna(0).to_numpy()
    ev_ = np.sort(np.linalg.eigvalsh(C))[::-1].clip(0)
    p = ev_ / ev_.sum()
    v = X.std().to_numpy()
    w = (1 / v) / (1 / v).sum()
    dr = (w @ v) / np.sqrt(w @ np.cov(X.fillna(0).T) @ w)
    pc.append({"看什么": k, "第一主成分": p[0], "前3": p[:3].sum(), "前5": p[:5].sum(), "前10": p[:10].sum(), "有效独立份数（熵）": np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()), "有效份数（平方和倒数）": 1 / (p ** 2).sum(), "反波动组合的分散比": dr, "分散比平方": dr ** 2, "平均相关": C[np.triu_indices(len(C), 1)].mean()})
    d = np.sqrt(np.clip((1 - C) / 2, 0, 1))
    np.fill_diagonal(d, 0)
    Z = linkage(squareform(d, checks=False), "average")
    np.save(RAW / f"c5_link_{k}.npy", Z)
    cl.append(pd.Series(fcluster(Z, 8, "maxclust"), SYMS, name=k))
pd.DataFrame(pc).to_csv(RAW / "c5_pca.csv", index=False, encoding="utf-8-sig")
pd.concat(cl, axis=1).to_csv(RAW / "c5_clusters.csv", encoding="utf-8-sig")
# 一只一只加：按“过去”没法事先知道，这里用固定顺序（流动性从高到低）看边际
dv = pd.read_csv(HERE / "Asset_Data_Quality.csv").set_index("代码")["日成交额中位（百万美元）"].sort_values(ascending=False).index
order = ["QQQ"] + [s for s in dv if s != "QQQ"]
X = S["整套A2"].fillna(0)
f = M.riskfree().reindex(X.index)
add = []
for n in range(1, len(order) + 1):
    v = X[order[:n]].rolling(252, min_periods=60).std().shift().bfill()
    w = (1 / v).div((1 / v).sum(axis=1), axis=0)
    r = (w * X[order[:n]]).sum(axis=1)
    p = np.linalg.eigvalsh(X[order[:n]].corr().to_numpy()).clip(1e-12)
    p = p / p.sum()
    st = E.stats(r)
    add.append({"只数": n, "新加": order[n - 1], "年化": st["年化"], "波动": st["波动"], "夏普": st["夏普"], "回撤": st["回撤"], "有效独立份数": np.exp(-(p * np.log(p)).sum())})
pd.DataFrame(add).to_csv(RAW / "c5_adding.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(pc).round(3).to_string())
print(pd.DataFrame(rows).round(2).to_string())
print(pd.DataFrame(add).iloc[[0, 1, 2, 3, 4, 5, 7, 9, 14, 19, 29, -1]].round(3).to_string())
