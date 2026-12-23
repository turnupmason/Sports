"""阶段十一：全表多重检验、PBO（配套的整套组合候选）、DSR/PSR 与试验次数敏感性、嵌套往前滚。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import ev
from ev import HERE, RAW
from judge import REG, sharpe_diff

desk = ev.Desk()
f = desk.rf[ev.START:ev.END]
P = pd.concat([pd.read_parquet(RAW / f"exp_{k}_daily.parquet") for k in ("3", "4", "5", "5b", "6", "7")], axis=1)
P = P.loc[:, ~P.columns.duplicated()].drop(columns="E1")  # E1 是核对项，和对照一样
X = P.sub(f, axis=0)
SR = lambda x: x.mean(0) / x.std(0, ddof=1)
A = 252 ** .5
sr = SR(X.to_numpy())
B = X["对照"].to_numpy()
print("整套组合候选", X.shape[1] - 1, "个＋对照；年化夏普标准差", (sr * A).std())

# 1. 全登记表一起修正
g = pd.read_csv(REG).set_index("编号")
p = pd.to_numeric(g.p, errors="coerce").dropna().sort_values()
adj = np.maximum.accumulate(np.minimum(p.to_numpy() * np.arange(len(p), 0, -1), 1))
bh = np.minimum.accumulate((p.to_numpy() * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
m = pd.DataFrame({"设置": g.设置[p.index], "方向": g.方向[p.index], "p": p, "同方向内 Holm": pd.to_numeric(g["Holm p"][p.index]), f"全部 {len(p)} 个一起 Holm": adj, "FDR（BH）": bh, "结论": g.结论[p.index]})
m.to_csv(RAW / "s11_multiple_testing.csv", encoding="utf-8-sig")
print(m.head(8).round(4).to_string())


# 2. PBO
def pbo(M, S=16):
    M = M[:len(M) // S * S].reshape(S, -1, M.shape[1])
    s1, s2, n = M.sum(1), (M ** 2).sum(1), M.shape[1]
    lam, deg = [], []
    allk = set(range(S))
    for c in combinations(range(S), S // 2):
        o = list(allk - set(c)); c = list(c)
        q = lambda k: (s1[k].sum(0) / (n * S / 2)) / np.sqrt(s2[k].sum(0) / (n * S / 2) - (s1[k].sum(0) / (n * S / 2)) ** 2)
        a, b = q(c), q(o)
        j = a.argmax()
        lam.append((b < b[j]).sum() + .5 * ((b == b[j]).sum() + 1)); deg.append((a[j] * A, b[j] * A, b[0] * A))
    w = np.array(lam) / (M.shape[2] + 1)
    d = np.array(deg)
    return (w <= .5).mean(), d.mean(0), (d[:, 1] < d[:, 2]).mean()


cols = ["对照"] + [c for c in X if c != "对照"]
rows = {}
sets = {"全部整套组合候选": cols, "只看换手优化（阶段三）": ["对照"] + [c for c in cols if c[0] in "ABCDFG"], "只看日内附加条件（阶段四、五）": ["对照"] + [c for c in cols if c[0] in "PSKVTXNRWL"], "只看波段与仓位（阶段六、七）": ["对照"] + [c for c in cols if c[0] in "QZHYJUO"]}
for k, c in sets.items():
    a, d, worse = pbo(X[c].to_numpy())
    rows[k] = {"候选数": len(c), "PBO": a, "挑中者训练段夏普": d[0], "挑中者验证段夏普": d[1], "同时期 B+ 验证段夏普": d[2], "挑中者反而不如 B+ 的比例": worse}
pb = pd.DataFrame(rows).T
pb.to_csv(RAW / "s11_pbo.csv", encoding="utf-8-sig")
print(pb.round(3).to_string())


# 3. DSR、PSR
def psr(x, sr0=0.0):
    s, T = x.mean() / x.std(ddof=1), len(x)
    return norm.cdf((s - sr0) * (T - 1) ** .5 / np.sqrt(1 - skew(x) * s + (kurtosis(x, fisher=False) - 1) / 4 * s ** 2))


def sr0(sd, N):
    e = .5772156649
    return sd * ((1 - e) * norm.ppf(1 - 1 / N) + e * norm.ppf(1 - 1 / (N * np.e)))


std = pd.read_csv(RAW / "s2_sets.csv", index_col=0).夏普
std = std[~std.index.str[:2].isin(["01", "02", "03", "04"])]
disp = {"整套组合的小改动（本阶段候选，和被评对象同类）": sr.std(ddof=1), "策略自己的各种拆法（阶段二 15 个组合，差别大得多）": std.std(ddof=1) / A, "单独做的新来源（阶段八 17 个）": pd.read_csv(RAW / "s8_third.csv", index_col=0).夏普.std(ddof=1) / A}
who = {"B+ 修正版": B, "候选 A2": X["A2"].to_numpy()}
out = {}
for n, x in who.items():
    out[n, "PSR（真实夏普>0）", ""] = {"—": psr(x)}
    for d, sd in disp.items():
        out[n, "DSR", d] = {N: psr(x, sr0(sd, N)) for N in (15, 71, 200, 500, 1000, 3000, 10000)}
ds = pd.DataFrame(out).T
ds.to_csv(RAW / "s11_dsr.csv", encoding="utf-8-sig")
print(ds.round(4).to_string())

# 4. 嵌套往前滚：每年初只用以前的数据挑，隔 5 天，第二年照用
yr = X.index.year
wf, picks = {"挑过去夏普最高的": [], "过去要显著更好才换（单边 p<0.05）": [], "一直用 B+": []}, []
M = X[cols].to_numpy()
for Y in range(2018, 2027):
    tr = np.flatnonzero(yr < Y)[:-5]
    te = yr == Y
    s = SR(M[tr])
    j = int(s.argmax())
    pv = sharpe_diff(M[tr, j], M[tr, 0], runs=4000)[1] if j else 1
    picks.append({"年": Y, "挑中": cols[j], "设置": g.设置.get(cols[j], "B+"), "过去夏普": s[j] * A, "过去 B+ 夏普": s[0] * A, "p": pv, "这一年夏普": SR(M[te])[j] * A, "这一年 B+ 夏普": SR(M[te])[0] * A})
    wf["挑过去夏普最高的"].append(M[te, j]); wf["过去要显著更好才换（单边 p<0.05）"].append(M[te, j if pv < .05 else 0]); wf["一直用 B+"].append(M[te, 0])
W = {k: np.concatenate(v) for k, v in wf.items()}
ff = f[yr >= 2018].to_numpy()
r = {}
for k, x in W.items():
    q = ev.stats(pd.Series(x + ff))
    d = sharpe_diff(x, W["一直用 B+"], runs=4000)
    r[k] = {"年化": q["年化"], "回撤": q["回撤"], "夏普": x.mean() / x.std() * A, "和 B+ 夏普差": d[0], "p": d[1], "差5%": d[2], "差95%": d[3]}
pd.DataFrame(r).T.to_csv(RAW / "s11_nested_wf.csv", encoding="utf-8-sig")
pd.DataFrame(picks).to_csv(RAW / "s11_nested_picks.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(picks).round(2).to_string(), "\n", pd.DataFrame(r).T.round(3).to_string())
