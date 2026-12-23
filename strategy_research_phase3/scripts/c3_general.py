"""2.6–2.8、阶段四、阶段十一前两组：跨标的统计。标准见 configs/acceptance.json。
同一天的所有标的一起重抽（区块自助 1 万次）；先类内等权、再类间等权。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import market as M  # noqa
from market import GROUP, RAW, SEED, SYMS, TECH  # noqa

D = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
D = D[D.index >= M.CFG["cross_start"]]
IX, n = D.index, len(D)
RF = M.riskfree().reindex(IX).to_numpy()
RUNS = 10000


def weights(block, runs=RUNS, seed=SEED):
    """每次重抽里每一天被抽中几次。→ 次×天"""
    g = np.random.default_rng(seed + block)
    s = g.integers(0, n, (runs, -(-n // block)))
    ix = ((s[:, :, None] + np.arange(block)) % n).reshape(runs, -1)[:, :n]
    return np.stack([np.bincount(i, minlength=n) for i in ix]).astype(np.float32)


W = {}


def wt(b):
    if b not in W:
        W[b] = weights(b)
    return W[b]


class Panel:
    """天×标的 的若干列，按重抽权重算均值、夏普。空值＝还没上市。"""
    def __init__(self, ver, syms, tag="", excess=True, keep=None):
        x = np.stack([D[f"{s}|{ver}{tag}"].to_numpy() for s in syms], 1)
        self.x = x - RF[:, None] * excess
        self.on = ~np.isnan(self.x) & (np.ones(n, bool) if keep is None else keep)[:, None]
        self.z = np.where(self.on, self.x, 0)

    def moments(self, w):
        k = w @ self.on.astype(np.float32)
        return w @ self.z.astype(np.float32) / k, w @ (self.z ** 2).astype(np.float32) / k

    def mean(self, w):
        return self.moments(w)[0] * 252

    def sharpe(self, w):
        a, b = self.moments(w)
        return a / np.sqrt(b - a * a) * 252 ** .5


ONE = np.ones((1, n), np.float32)


def pool(v, syms):
    """类内等权、类间等权。v：次×标的"""
    g = pd.Series([GROUP[s] for s in syms])
    return np.stack([v[:, (g == k).to_numpy()].mean(1) for k in g.unique()], 1).mean(1)


def resid(ver, syms, tag="", keep=None):
    """每只对自己长期持有回归后的残差＋阿尔法（贝塔用全段估，重抽时不再估）。"""
    a, b = Panel(ver, syms, tag, keep=keep), Panel("T01", syms, keep=keep)
    out = Panel.__new__(Panel)
    beta = []
    for j in range(len(syms)):
        k = a.on[:, j]
        beta.append(np.cov(a.x[k, j], b.x[k, j])[0, 1] / b.x[k, j].var(ddof=1))
    out.x = a.x - b.x * np.array(beta)
    out.on, out.z = a.on, np.where(a.on, a.x - b.x * np.array(beta), 0)
    return out


def test(name, f, syms, block=21):
    """f(w) → 次×标的。返回点估计、单边 p、95% 区间、几只为正。"""
    got = f(ONE)
    b = pool(np.concatenate([f(w) for w in np.array_split(wt(block), 5)]), syms)
    v = got[0]
    return {"检验": name, "块": block, "标的数": len(syms), "估计": pool(got, syms)[0], "p": (b <= 0).mean(), "低2.5%": np.quantile(b, .025), "高97.5%": np.quantile(b, .975), "中位标的": np.median(v), "为正比例": (v > 0).mean()}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.empty(len(p))
    a[o] = np.minimum(np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1)), 1)
    return a


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)[::-1]
    a = np.empty(len(p))
    a[o] = np.minimum(np.minimum.accumulate(p[o] * len(p) / np.arange(len(p), 0, -1)), 1)
    return a


def hac(x, lag=10):
    """Newey-West t 值（均值为 0）。"""
    x = x[~np.isnan(x)]
    e = x - x.mean()
    v = e @ e / len(x) + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / len(x) for k in range(1, lag + 1))
    return x.mean() / np.sqrt(v / len(x))


def g1(ss, tag="", keep=None):
    return Panel("T04", ss, tag, False, keep).mean


def g2(ss, tag="", keep=None):
    return resid("T08", ss, tag, keep).mean


def diff(a, b):
    def f(ss, tag="", keep=None, btag=None):
        x, y = Panel(a, ss, tag, keep=keep), Panel(b, ss, tag if btag is None else btag, keep=keep)
        return lambda w: x.sharpe(w) - y.sharpe(w)
    return f


g3 = lambda ss, tag="", keep=None: diff("T15", "T01")(ss, tag, keep, "")
a2 = diff("T14", "T13")
KIND = {"G1 日内净收益>0": g1, "G2 波段阿尔法>0": g2, "G3 整套夏普高于长期持有": g3, "A2G A2 夏普高于六份": a2}
EQ = [s for s in SYMS if GROUP[s] not in ("债券", "贵金属商品") and s != "UUP"]
yr = IX.year
SETS = {"正式：不含 QQQ": [s for s in SYMS if s != "QQQ"], "去掉整个科技组": [s for s in SYMS if s not in TECH], "只留科技组（不含 QQQ）": [s for s in TECH if s != "QQQ"], "只留非股票": [s for s in SYMS if s not in EQ], "去掉全部美国股票": [s for s in SYMS if GROUP[s] in ("国际股票", "债券", "贵金属商品") or s == "UUP"], "全部含 QQQ": SYMS}

if __name__ == "__main__":
    rows = []
    for k, f in KIND.items():
        for nm, ss in SETS.items():
            rows.append(test(k, f(ss), ss) | {"范围": nm, "成本": "实测"})
        ss = SETS["正式：不含 QQQ"]
        for b in (5, 63):
            rows.append(test(k, f(ss), ss, b) | {"范围": "正式：不含 QQQ", "成本": "实测"})
        for c in ("|0bp", "|1bp"):
            rows.append(test(k, f(ss, c), ss) | {"范围": "正式：不含 QQQ", "成本": c[1:]})
        for nm, kp in {"2016–2020": yr <= 2020, "2021–2026": yr >= 2021, "去掉 2018 和 2022": ~np.isin(yr, (2018, 2022)), "2020 起": yr >= 2020, "2022 起": yr >= 2022, "2024-06 起": IX >= "2024-06-01"}.items():
            sj = ss

            q = f(sj, "", np.asarray(kp))
            v = q(ONE)
            rows.append({"检验": k, "块": 21, "标的数": len(sj), "估计": pool(v, sj)[0], "p": (pool(np.concatenate([q(x) for x in np.array_split(wt(21)[:4000], 2)]), sj) <= 0).mean(), "中位标的": np.median(v), "为正比例": (v > 0).mean(), "范围": "正式：不含 QQQ，" + nm, "成本": "实测"})
        for g in dict.fromkeys(GROUP.values()):
            sg = [s for s in ss if GROUP[s] == g]
            rows.append(test(k, f(sg), sg) | {"范围": f"只看 {g}", "成本": "实测"})
            sg = [s for s in ss if GROUP[s] != g]
            rows.append(test(k, f(sg), sg) | {"范围": f"留出 {g}", "成本": "实测"})
    t = pd.DataFrame(rows)
    main = t[(t.范围 == "正式：不含 QQQ") & (t.块 == 21) & (t.成本 == "实测")].index
    g = [i for i in main if t.检验[i].startswith("G")]
    t.loc[g, "组内Holm p"] = holm(t.p[g])
    t.to_csv(RAW / "c3_tests.csv", index=False, encoding="utf-8-sig")
    # 留一只
    loo = []
    ss = SETS["正式：不含 QQQ"]
    for k, f in KIND.items():
        v = f(ss)(ONE)
        for j, s in enumerate(ss):
            rest = [x for x in ss if x != s]
            loo.append({"检验": k, "留出": s, "其余的平均": pool(np.delete(v, j, 1), rest)[0], "留出那只": v[0, j]})
    pd.DataFrame(loo).to_csv(RAW / "c3_leave_one.csv", index=False, encoding="utf-8-sig")
    # 逐只：四个检验的单边 p，Holm 与 BH，HAC t
    per = {}
    for k, f in KIND.items():
        q = f(SYMS)
        b = np.concatenate([q(w) for w in np.array_split(wt(21), 5)])
        got, p = q(ONE)[0], (b <= 0).mean(0)
        c = k.split()[0]
        per |= {f"{c} 估计": got, f"{c} p": p, f"{c} Holm": holm(p), f"{c} BH": bh(p)}
    per = pd.DataFrame(per, SYMS)
    per["G1 HAC t"] = [hac(D[f"{s}|T04"].to_numpy()) for s in SYMS]
    r = resid("T08", SYMS).x
    per["G2 HAC t"] = [hac(r[:, j]) for j in range(len(SYMS))]
    per["A2 日收益差 HAC t"] = [hac((D[f"{s}|T14"] - D[f"{s}|T13"]).to_numpy()) for s in SYMS]
    per.insert(0, "类别", [GROUP[s] for s in SYMS])
    per.to_csv(RAW / "c3_per_asset.csv", encoding="utf-8-sig")
    # 普适性比例
    T = pd.read_csv(RAW / "c2_transfer.csv")
    m, two = T[T.成本 == "主"], T[T.成本 == "主×2"].set_index(["标的", "版本"])
    bh_ = m[m.版本 == "T01"].set_index("标的")
    share, dist = [], []
    for v, x in m[m.版本 != "T01"].groupby("版本"):
        x = x.set_index("标的").drop(index="QQQ")
        b = bh_.loc[x.index]
        share.append({"版本": v, "名称": x.名称.iloc[0], "标的数（不含QQQ）": len(x), "扣成本后赚钱": (x.年化 > 0).mean(), "年化赢长期持有": (x.年化 > b.年化).mean(), "同风险赢长期持有（夏普）": (x.夏普 > b.夏普).mean(), "夏普>0.5": (x.夏普 > .5).mean(), "夏普>1": (x.夏普 > 1).mean(), "夏普>1.2": (x.夏普 > 1.2).mean(), "卡玛>1": (x.卡玛 > 1).mean(), "阿尔法>0": (x.阿尔法 > 0).mean() if v != "T02" else np.nan, "成本翻倍还赚": (two.年化.xs(v, level="版本").drop("QQQ") > 0).mean() if v != "T02" else np.nan})
        for c in ("年化", "夏普", "卡玛", "回撤", "阿尔法"):
            z = x[c].dropna()
            if len(z):
                dist.append({"版本": v, "指标": c, "平均": z.mean(), "中位": z.median(), "标准差": z.std(), "P10": z.quantile(.1), "P25": z.quantile(.25), "P75": z.quantile(.75), "P90": z.quantile(.9), "最差": z.min(), "最差是": z.idxmin(), "最好": z.max(), "最好是": z.idxmax()})
    pd.DataFrame(share).to_csv(RAW / "c3_share.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dist).to_csv(RAW / "c3_dist.csv", index=False, encoding="utf-8-sig")
    # 2.8 时间×标的双重留出：前 4 年只在训练标的上挑“哪个版本、哪些标的”，再看四格
    V = ["T03", "T04", "T05", "T08", "T09", "T10", "T11", "T12", "T13", "T14", "T15", "T16"]
    X = {v: Panel(v, SYMS) for v in V}
    B = Panel("T01", SYMS)
    sh = lambda P, k: np.nanmean(np.where(P.on[k], P.x[k], np.nan), 0) / np.nanstd(np.where(P.on[k], P.x[k], np.nan), 0) * 252 ** .5
    wf, real = [], {}
    groups = list(dict.fromkeys(GROUP.values()))
    lab = np.array([GROUP[s] for s in SYMS])
    for mode in ("滚动4年", "从头累积"):
        for y in range(2020, 2027):
            tr = np.asarray((yr < y) & (yr >= (y - 4 if mode[0] == "滚" else 2016)))
            te = np.asarray(yr == y)
            S = {v: (sh(X[v], tr), sh(X[v], te)) for v in V}
            H = (sh(B, tr), sh(B, te))
            for hold in groups:
                tr_a = (lab != hold)
                best = max(V, key=lambda v: np.nanmean(S[v][0][tr_a]))
                a, b = S[best]
                wf.append({"窗口": mode, "验证年": y, "留出类别": hold, "挑中": best, "同标的_训练期": np.nanmean(a[tr_a]), "同标的_下一年": np.nanmean(b[tr_a]), "没参与的标的_训练期": np.nanmean(a[~tr_a]), "没参与的标的_下一年": np.nanmean(b[~tr_a]), "没参与标的_下一年_长期持有": np.nanmean(H[1][~tr_a]), "没参与标的_赢长期持有比例": np.nanmean(b[~tr_a] > H[1][~tr_a])})
    w = pd.DataFrame(wf)
    w.to_csv(RAW / "c3_walk.csv", index=False, encoding="utf-8-sig")
    print(t[t.范围.str.startswith("正式：不含 QQQ") | t.范围.isin(list(SETS))][["检验", "范围", "成本", "块", "估计", "p", "中位标的", "为正比例", "组内Holm p"]].round(4).to_string())
    print(pd.DataFrame(share).round(2).to_string())
    print(per.round(3).to_string())
    print(w.groupby("窗口")[[c for c in w if "_" in c]].mean().round(3).to_string(), "\n", w.挑中.value_counts().to_string())
