"""测试04：过拟合概率与统计显著性。用的是历史上真的试过的规则：116 条日内、23 条日线、58,000 多条指标大网的每日收益（都有存档），不是只拿最后的 67 组。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

import engine as E
import t01_walkforward as W
from common import cagr, drawdown, quick

rng = np.random.default_rng(E.SEED + 4)
G = 0.5772156649


def pbo(X, blocks=16):
    """CSCV：分 16 段，任取 8 段当训练，看训练期最好的那条在另外 8 段排第几。返回 PBO、训练期最好的在样本外的夏普等。"""
    X = np.asarray(X, np.float64)
    n = len(X) // blocks * blocks
    s = X[:n].reshape(blocks, -1, X.shape[1])
    m1, m2, size = s.sum(1), (s ** 2).sum(1), n // blocks * blocks // 2
    lam, iss, oss = [], [], []
    for c in combinations(range(blocks), blocks // 2):
        a = np.zeros(blocks, bool)
        a[list(c)] = True
        def sr(k):
            m = m1[k].sum(0) / size
            v = m2[k].sum(0) / size - m * m
            return np.where(v > 1e-14, m / np.sqrt(np.maximum(v, 1e-14)), -9)
        i, o = sr(a), sr(~a)
        b = int(i.argmax())
        w = (o < o[b]).mean() * X.shape[1] / (X.shape[1] + 1) + .5 / (X.shape[1] + 1)
        lam.append(np.log(w / (1 - w)))
        iss.append(i[b])
        oss.append(o[b])
    lam, iss, oss = map(np.array, (lam, iss, oss))
    return {"候选数": X.shape[1], "切法": len(lam), "PBO": float((lam <= 0).mean()), "训练期最好的平均夏普": iss.mean() * 252 ** .5, "它在样本外的平均夏普": oss.mean() * 252 ** .5, "样本外亏钱的概率": float((oss < 0).mean())}, lam


def psr(sr, ref, n, skew, kurt):
    """sr、ref 都是每日夏普；kurt 是普通峰度。"""
    return norm.cdf((sr - ref) * np.sqrt(n - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2))


def best_of(n, var):
    """n 次独立瞎试里，最好那次的期望夏普。"""
    return 0 if n <= 1 else np.sqrt(var) * ((1 - G) * norm.ppf(1 - 1 / n) + G * norm.ppf(1 - 1 / (n * np.e)))


def boot_index(n, runs, block):
    """平稳自助法的抽样下标。"""
    out = np.empty((runs, n), np.int32)
    jump = rng.random((runs, n)) < 1 / block
    start = rng.integers(0, n, (runs, n))
    out[:, 0] = start[:, 0]
    for t in range(1, n):
        out[:, t] = np.where(jump[:, t], start[:, t], (out[:, t - 1] + 1) % n)
    return out


def reality(X, runs=5000, block=10):
    """White 现实检验和 Hansen SPA：候选里最好的一条，是不是比 0 强得超过运气。"""
    X = np.asarray(X, np.float64)
    X = X[:, X.std(0) > 0]
    n, m = len(X), X.mean(0)
    ix = boot_index(n, runs, block)
    M = np.stack([X[i].mean(0) for i in ix])
    sd = M.std(0) * n ** .5
    stat_rc, stat_spa = (n ** .5 * m).max(), max((n ** .5 * m / sd).max(), 0)
    keep = m >= -sd / n ** .5 * np.sqrt(2 * np.log(np.log(n)))
    return {"候选数": X.shape[1], "White 现实检验 p": float(((n ** .5 * (M - m)).max(1) >= stat_rc).mean()), "Hansen SPA p": float((np.maximum((n ** .5 * (M - m * keep) / sd).max(1), 0) >= stat_spa).mean())}


def newey(x, lags=10):
    e = x - x.mean()
    v = e @ e + 2 * sum((1 - k / (lags + 1)) * e[k:] @ e[:-k] for k in range(1, lags + 1))
    return x.mean() * len(x) / v ** .5


if __name__ == "__main__":
    b = E.Book()
    V, legs = E.versions(b)
    k = b.ok
    C = W.candidates()
    net116 = C["net"][k]
    size = np.nan_to_num(np.minimum(.02 / b.mk.vol(14), 2))[k]
    R = {n: b.run(leg, w, **o) for n, (leg, w, o) in V.items()}
    rf = b.rf[k]
    unit = {n: pd.Series((x[0] - x[1] * 1e-4 - x[2] * 3e-5)[k] * size, b.mk.days[k]) for n, x in (("A", V["A"][0]), ("B", V["B"][0]), ("C", V["C"][0]))}
    # 一、PBO
    out, lams = {}, {}
    out["116 条日内规则（日内这条腿就是从这里挑的）"], lams["116"] = pbo(net116)
    px = b.sw.c
    import chart
    r23 = px.pct_change() - pd.to_numeric(pd.read_csv(E.ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(px.index, method="ffill").fillna(5) / 100 / 252
    S = pd.DataFrame(chart.signals(px))
    D23 = (S.shift().mul(r23, axis=0) - S.diff().abs().shift().fillna(0) * 1e-4)["1987":].fillna(0)
    out["23 条日线规则（1987–2026，波段这条腿从这里挑）"], lams["23"] = pbo(D23)
    out["30 个看盘时刻"], lams["30"] = pbo(np.column_stack([legs[p][0] - legs[p][1] * 1e-4 for p in range(30)])[k])
    conf = {n: b.run((np.zeros(b.mk.n),) * 3, w) - rf for n, (_, w) in b.sw.configs().items()}
    D67 = pd.DataFrame(conf)
    out["67 组波段参数"], lams["67"] = pbo(D67)
    big = []
    for f in sorted((E.ROOT / "cache/sweep").glob("*.parquet")):
        if "USD" not in f.name:
            x = pd.read_parquet(f).reindex(net116.index).fillna(0).astype("float32")
            big.append(x.loc[:, x.std() > 0].to_numpy())
    big = np.column_stack(big)
    pool = np.column_stack([net116.to_numpy("float32"), big])
    n_all = pool.shape[1]
    out["全部有存档的日内和指标试验"], lams["all"] = pbo(pool)
    E.save(pd.DataFrame(out).T, "overfitting", "pbo")
    pd.DataFrame({a: pd.Series(v) for a, v in lams.items()}).to_parquet(E.RES / "overfitting/pbo_logits.parquet")
    print(pd.DataFrame(out).T.to_string(), flush=True)
    # 二、DSR、PSR、MinTRL
    sr116 = (net116.mean() / net116.std()).replace([np.inf, -np.inf], np.nan).dropna()
    var = sr116.var()
    ev = np.linalg.eigvalsh(np.corrcoef(net116.loc[:, net116.std() > 0].to_numpy().T))
    eff = ev.sum() ** 2 / (ev ** 2).sum()
    readme = {"只算 1 次（论文原规则，没有挑）": 1, "116 条的有效独立数": round(eff), "116 条日内": 116, "1,000": 1000, "1 万": 10000, "5.8 万（指标大网）": 58227, "175 万（README 记录过的全部）": 1_750_000}
    rows = {}
    for n, x in {**{f"整套 {a}": R[a] - rf for a in R}, **{f"只日内 {a}": unit[a] for a in unit}, "只日内 B，2022 年起（封存期）": unit["B"]["2022":], "只日内 A，2022 年起（封存期）": unit["A"]["2022":], "只波段（15:51 成交）": b.run((np.zeros(b.mk.n),) * 3, V["B"][1]) - rf}.items():
        s, T, sk, ku = x.mean() / x.std(), len(x), x.skew(), x.kurt() + 3
        rows[n] = {"夏普": s * 252 ** .5, "天数": T, "t": s * T ** .5, "Newey-West t": newey(x.to_numpy()), "PSR(夏普>0)": psr(s, 0, T, sk, ku), "PSR(夏普>1)": psr(s, 1 / 252 ** .5, T, sk, ku), "最短够用年数（夏普>0，95%）": (1 + (1 - sk * s + (ku - 1) / 4 * s * s) * (1.645 / s) ** 2) / 252 if s > 0 else np.nan} | {f"DSR·{a}": psr(s, best_of(m, var), T, sk, ku) for a, m in readme.items()}
    dsr = pd.DataFrame(rows).T
    E.save(dsr, "overfitting", "dsr")
    info = {"116 条夏普的标准差（年化）": var ** .5 * 252 ** .5, "116 条的有效独立数": eff, "全部存档试验条数": n_all, "瞎试 116 次最好的期望夏普": best_of(116, var) * 252 ** .5, "瞎试 5.8 万次最好的期望夏普": best_of(58227, var) * 252 ** .5, "瞎试 175 万次最好的期望夏普": best_of(1_750_000, var) * 252 ** .5}
    print(dsr.round(3).T.to_string(), info, flush=True)
    # 三、现实检验、SPA、多重检验
    rc = {"116 条日内": reality(net116), "116 条日内，只看 2016–2021": reality(net116[:"2021"]), "23 条日线（1987–2010 挑选期）": reality(D23[:"2010"])}
    alpha = D23.sub(np.outer(r23["1987":].fillna(0), [np.cov(D23[c], r23["1987":].fillna(0))[0, 1] / r23["1987":].var() for c in D23]))
    rc["23 条日线，扣掉跟着纳指涨跌的部分（1987–2010）"] = reality(alpha[:"2010"])
    rc["23 条日线，扣掉跟着纳指涨跌的部分（2011 起）"] = reality(alpha["2011":])
    t = net116[:"2021"].apply(W.tstat).sort_values(ascending=False)
    p = 1 - norm.cdf(t)
    m = len(p)
    info["Holm 修正后 2016–2021 仍显著的日内规则"] = [a for i, a in enumerate(t.index) if p[i] < .05 / (m - i)]
    bh = [i for i in range(m) if p[i] <= .05 * (i + 1) / m]
    info["BH（错误发现率 5%）显著的条数"] = max(bh) + 1 if bh else 0
    info["噪音区 30 分在 2016–2021 的 t 和排名"] = [round(float(t["QQQ 噪音区突破 30分"]), 2), int((t > t["QQQ 噪音区突破 30分"]).sum()) + 1]
    E.save(pd.DataFrame(rc).T, "overfitting", "reality_check")
    print(pd.DataFrame(rc).T.to_string(), info, flush=True)
    # 四、自助法置信区间
    ci = {}
    for n in R:
        x, f = R[n].to_numpy(), rf.to_numpy()
        for bl in (5, 21, 63):
            ix = boot_index(len(x), 4000, bl)
            z = x[ix]
            e = np.cumprod(1 + z, 1)
            ex = z - f[ix]
            vals = {"年化": e[:, -1] ** (252 / len(x)) - 1, "夏普": ex.mean(1) / ex.std(1) * 252 ** .5, "最大回撤": (1 - e / np.maximum(np.maximum.accumulate(e, 1), 1)).max(1)}
            for a, v in vals.items():
                ci[f"{n}·{a}·平均区块{bl}天"] = {"2.5%": np.quantile(v, .025), "5%": np.quantile(v, .05), "中位": np.median(v), "95%": np.quantile(v, .95), "97.5%": np.quantile(v, .975)}
    E.save(pd.DataFrame(ci).T, "overfitting", "bootstrap_ci")
    print(pd.DataFrame(ci).T.round(3).to_string(), flush=True)
    # 五、随机对照：把每天的进出场表打乱配给别的日子（交易次数、持仓时间、多空比例、成本都不变，只是对不上当天行情）
    at = np.arange(29, 385, 5)
    pos = np.zeros((b.mk.n, len(at)))
    for p_ in E.SIX:
        a = E.looks(p_)
        s = b.mk.state(a)
        j = np.searchsorted(a, at, side="right") - 1
        pos += np.where(j >= 0, s[:, np.maximum(j, 0)], 0) / 6
    f = np.c_[b.mk.o[:, at + 1], b.mk.o[:, 389]]
    step = np.diff(f, axis=1) / b.mk.o0[:, None]
    P, Z = pos[k], step[k]
    real = (P * Z).sum(1) * size
    cost = real - unit["B"].to_numpy()
    good = b.mk.full[k]
    P, Z, sz, cg = P[good], Z[good], size[good], cost[good]
    truth = (real - cost)[good]
    fake = np.empty(5000)
    for i in range(5000):
        o = rng.permutation(len(P))
        x = np.einsum("ij,ij->i", P[o], Z) * sz - cg[o] * sz / np.maximum(sz[o], 1e-9)
        fake[i] = x.mean() / x.std() * 252 ** .5
    w = V["B"][1][k]
    q = np.nan_to_num(b.mk.close[k] / b.prev[k] - 1 - rf.to_numpy())
    turn = np.abs(np.diff(np.r_[0, w])) * 1e-4
    sw = np.r_[0, w[:-1]] * q - np.r_[0, turn[:-1]]
    fake2 = np.empty(5000)
    for i in range(5000):
        h = int(rng.integers(21, len(w) - 21))
        v = np.roll(w, h)
        x = np.r_[0, v[:-1]] * q - np.r_[0, turn[:-1]]
        fake2[i] = x.mean() / x.std() * 252 ** .5
    s1, s2 = truth.mean() / truth.std() * 252 ** .5, sw.mean() / sw.std() * 252 ** .5
    info["随机对照·日内"] = {"真实夏普": s1, "打乱后中位": float(np.median(fake)), "打乱后 95%": float(np.quantile(fake, .95)), "p": float((fake >= s1).mean())}
    info["随机对照·波段"] = {"真实夏普": s2, "随机挪动后中位": float(np.median(fake2)), "随机挪动后 95%": float(np.quantile(fake2, .95)), "p": float((fake2 >= s2).mean())}
    pd.DataFrame({"日内": fake, "波段": fake2}).to_parquet(E.RES / "overfitting/random_controls.parquet")
    E.save(info, "overfitting", "info")
    print({a: v for a, v in info.items() if "对照" in a})
