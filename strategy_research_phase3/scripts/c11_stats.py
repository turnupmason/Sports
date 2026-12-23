"""阶段十一：PBO、DSR、White/SPA、全部正式 p 一起修正、最少要多长历史。"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW, SEED, SYMS  # noqa
from c3_general import bh, hac, holm  # noqa
from judge import psr, sr0  # noqa  第二阶段的同一套公式

f = M.riskfree()
sh = lambda x: x.mean(0) / x.std(0)


def pbo(X, S=16):
    """CSCV：一半时间里最好的那个，在另一半排到后半截的比例。"""
    b = np.array_split(np.arange(len(X)), S)
    m, v, n = np.array([X[i].sum(0) for i in b]), np.array([(X[i] ** 2).sum(0) for i in b]), np.array([len(i) for i in b])
    bad, lose = [], []
    for c in combinations(range(S), S // 2):
        a = np.isin(np.arange(S), c)
        s = lambda k: (lambda u, w: u / np.sqrt(w - u * u))(m[k].sum(0) / n[k].sum(), v[k].sum(0) / n[k].sum())
        i, o = s(a), s(~a)
        j = i.argmax()
        bad.append((o < o[j]).sum() / (X.shape[1] - 1) < .5)
        lose.append(o[j] < o[0])
    return np.mean(bad), np.mean(lose)


c6 = pd.read_parquet(RAW / "c6_daily.parquet")
P = [c for c in c6 if len(c) == 3 and c not in ("P00",)]
X = c6[["P01"] + [c for c in P if c != "P01"]].dropna()
x = X.sub(f.reindex(X.index), axis=0)
D = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
rows = []
a, b = pbo(x.to_numpy())
rows.append({"候选组": "17 个组合（A2 整套、ERC、月调）", "个数": x.shape[1], "PBO": a, "挑中的不如单跑QQQ": b})
al = c6[["P01"] + [c for c in c6 if "|" in c]].dropna().sub(f, axis=0).dropna()
a, b = pbo(al.to_numpy())
rows.append({"候选组": "组合的其他逻辑和同波动版", "个数": al.shape[1], "PBO": a, "挑中的不如单跑QQQ": b})
z = pd.DataFrame({s: D[f"{s}|T16"] for s in SYMS if s != "XLC"}).dropna()
z = z[["QQQ"] + [c for c in z if c != "QQQ"]].sub(f, axis=0).dropna()
a, b = pbo(z.to_numpy())
rows.append({"候选组": "43 只标的里挑哪只来跑 A2（普通 ETF 成交）", "个数": z.shape[1], "PBO": a, "挑中的不如单跑QQQ": b})
pd.DataFrame(rows).to_csv(RAW / "c11_pbo.csv", index=False, encoding="utf-8-sig")
# DSR：用三种离散度。第二阶段 92 个＋第三阶段组合、换标的都算试过
V = pd.read_parquet(RAW / "versions_daily.parquet")
z0 = pd.DataFrame({s: D[f"{s}|T16|0bp"] for s in SYMS if s != "XLC"}).dropna().sub(f, axis=0).dropna()
big = {"同一只 QQQ 上小改动的离散（第二阶段口径）": (.066 / 252 ** .5, (110, 1500)), "从 43 只标的里挑（零成本离散）": (sh(z0.to_numpy()).std(), (43, 1500)), "从 43 只标的里挑（扣成本离散，过严）": (sh(z.to_numpy()).std(), (43, 1500)), "从 17 个组合里挑（过严）": (sh(x.to_numpy()).std(), (17,))}
out = []
for v in V:
    if v.startswith(("一直", "三分")):
        continue
    r = V[v].dropna()
    e = (r - f.reindex(r.index)).to_numpy()
    s = e.mean() / e.std(ddof=1)
    g = {"版本": v, "夏普": s * 252 ** .5, "PSR（真夏普>0）": psr(e), "MinTRL 年（95%把握真夏普>0）": (1 + (1 - skew(e) * s + (kurtosis(e, fisher=False) - 1) / 4 * s * s) * (norm.ppf(.95) / s) ** 2) / 252}
    q = V["一直拿 QQQ"].reindex(r.index) - f.reindex(r.index)
    g["MinTRL 年（95%把握真夏普>QQQ）"] = (1 + (1 - skew(e) * s + (kurtosis(e, fisher=False) - 1) / 4 * s * s) * (norm.ppf(.95) / (s - q.mean() / q.std())) ** 2) / 252 if s > q.mean() / q.std() else np.nan
    for k, (sd, NN) in big.items():
        for N in NN:
            g[f"DSR {k} 试{N}次"] = psr(e, sr0(sd, N))
    out.append(g)
pd.DataFrame(out).to_csv(RAW / "c11_dsr.csv", index=False, encoding="utf-8-sig")
# White Reality Check 和 Hansen SPA：16 个组合对 P01（把每个组合放到和 P01 一样的波动，比日收益差）
k = x["P01"].std() / x.std()
d = (x * k).sub(x["P01"], axis=0).drop(columns="P01")
n = len(d)
g = np.random.default_rng(SEED)
ix = ((g.integers(0, n, (5000, -(-n // 21)))[:, :, None] + np.arange(21)) % n).reshape(5000, -1)[:, :n]
a = d.to_numpy()
m = a.mean(0)
bm = np.stack([a[i].mean(0) for i in ix])
w = np.sqrt(n) * bm.std(0)
t = (np.sqrt(n) * m / w).max()
wh = ((np.sqrt(n) * (bm - m)).max(1) >= (np.sqrt(n) * m).max()).mean()
cen = np.where(m >= -np.sqrt(w ** 2 / n * 2 * np.log(np.log(n))), m, 0)
spa = (np.maximum(np.sqrt(n) * (bm - cen) / w, 0).max(1) >= max(t, 0)).mean()
pd.DataFrame([{"检验": "White Reality Check", "最好的组合": d.columns[m.argmax()], "年化收益差（同波动）": m.max() * 252, "p": wh}, {"检验": "Hansen SPA（一致版）", "最好的组合": d.columns[(np.sqrt(n) * m / w).argmax()], "年化收益差（同波动）": m[(np.sqrt(n) * m / w).argmax()] * 252, "p": spa}]).to_csv(RAW / "c11_spa.csv", index=False, encoding="utf-8-sig")
# 全部正式假设放一起
t3, p6, p8 = pd.read_csv(RAW / "c3_tests.csv"), pd.read_csv(RAW / "c6_portfolios.csv"), pd.read_csv(RAW / "c8_exec_tests.csv")
q = t3[(t3.范围 == "正式：不含 QQQ") & (t3.块 == 21) & (t3.成本 == "实测")]
F = [{"组": "一" if r.检验[0] == "G" else "二", "编号": r.检验.split()[0], "内容": r.检验, "估计": r.估计, "单位": "年化" if r.检验[:2] in ("G1", "G2") else "夏普差", "原始p": r.p} for r in q.itertuples()]
F += [{"组": "三", "编号": r.编号, "内容": r.组合, "估计": r.夏普差, "单位": "夏普差", "原始p": r.p} for r in p6[(p6.口径 == "正式") & p6.编号.str[1:].astype(int).ge(2)].itertuples()]
F += [{"组": "三", "编号": r.编号, "内容": r.内容, "估计": r.夏普差, "单位": "夏普差", "原始p": r.p} for r in p8.itertuples()]
F = pd.DataFrame(F)
F["组内Holm"] = F.groupby("组").原始p.transform(lambda s: holm(s))
F["组内BH"] = F.groupby("组").原始p.transform(lambda s: bh(s))
F["全部正式一起Holm"], F["全部正式一起BH"] = holm(F.原始p), bh(F.原始p)
F.to_csv(RAW / "c11_all_p.csv", index=False, encoding="utf-8-sig")
A, B = V["A2（TQQQ＋短债）"].dropna(), V["B+（TQQQ＋短债）"].dropna()
pd.DataFrame([{"比什么": "A2 减 B+ 日收益", "日均bp": (A - B).mean() * 1e4, "HAC t": hac((A - B).to_numpy()), "相关": A.corr(B)}] + [{"比什么": f"{p} 减 P01（同波动）", "日均bp": d[p].mean() * 1e4, "HAC t": hac(d[p].to_numpy()), "相关": x[p].corr(x.P01)} for p in d]).to_csv(RAW / "c11_hac.csv", index=False, encoding="utf-8-sig")
print(F.round(4).to_string(), "\n", pd.DataFrame(rows).round(3).to_string(), "\n", pd.DataFrame(out).round(3).T.to_string(), "\n", pd.read_csv(RAW / "c11_spa.csv").to_string())
