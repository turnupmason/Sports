"""测试11：各份之间的相关性、分散化，留一法，三版在同风险、同敞口下的比较，和买入持有比。"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import engine as E
from common import SETS, cagr, drawdown, quick
from t04_overfit import boot_index


def tail(a, b, q=.05):
    x, y = a <= a.quantile(q), b <= b.quantile(q)
    return (x & y).sum() / x.sum()


if __name__ == "__main__":
    b = E.Book()
    V, legs = E.versions(b)
    k, days = b.ok, b.mk.days[b.ok]
    size = np.nan_to_num(np.minimum(.02 / b.mk.vol(14), 2))[k]
    one = lambda p: pd.Series((legs[p][0] - legs[p][1] * 1e-4 - legs[p][2] * 3e-5)[k] * size, days)
    zero = (np.zeros(b.mk.n),) * 3
    sw = b.sw
    rules = {"RSI2 超跌": sw.oversold(), "连跌三天": sw.drops(), "MACD 零轴": sw.macd(), "站上 50 日线": sw.above()}
    S = pd.DataFrame({f"第{p}分份": one(p) for p in E.SIX} | {n: b.run(zero, sw.cut(w)) - b.rf[k] for n, w in rules.items()})
    A = pd.DataFrame({f"{p}": one(p) for p in range(30)})
    rf = b.rf[k]
    q = pd.Series(b.mk.close[k] / b.prev[k] - 1 + b.div[k] / b.prev[k], days)
    down = q < -.015
    stat = pd.DataFrame({c: {"夏普": S[c].mean() / S[c].std() * 252 ** .5, "年化超额": S[c].mean() * 252, "年化波动": S[c].std() * 252 ** .5, "最大回撤": drawdown(S[c]).max(), "赚钱日比例": (S[c][S[c] != 0] > 0).mean(), "最差单日": S[c].min(), "跟 QQQ 的相关": S[c].corr(q), "QQQ 跌超1.5%那些天的平均": S[c][down].mean(), "t": S[c].mean() / S[c].std() * len(S) ** .5} for c in S}).T
    E.save(stat, "portfolio_analysis", "sub_strategies")
    print(stat.round(4).to_string())
    P, R = S.corr(), pd.DataFrame(spearmanr(S)[0], S.columns, S.columns)
    six = [f"第{p}分份" for p in E.SIX]
    mix = pd.DataFrame({"日内六份平均": S[six].mean(axis=1), "波段四条平均": S[list(rules)].mean(axis=1)})
    worst = S[six].mean(axis=1) <= S[six].mean(axis=1).quantile(.05)
    X = S[worst].corr()
    for n, z in (("pearson", P), ("spearman", R), ("worst5pct", X), ("down_days", S[down].corr())):
        E.save(z, "portfolio_analysis", f"corr_{n}")
    off = lambda M, c: M.loc[c, c].to_numpy()[np.triu_indices(len(c), 1)].mean()
    roll = pd.DataFrame({f"{w}天": mix.日内六份平均.rolling(w).corr(mix.波段四条平均) for w in (30, 60, 120, 252)})
    six_roll = pd.DataFrame({f"六份之间 {w}天": sum(S[a].rolling(w).corr(S[c]) for a, c in combinations(six, 2)) / 15 for w in (60, 252)})
    E.save(roll.join(six_roll), "portfolio_analysis", "rolling_corr")
    ev = np.linalg.eigvalsh(S[six].corr())[::-1]
    ev30 = np.linalg.eigvalsh(A.corr())[::-1]
    evall = np.linalg.eigvalsh(S.corr())[::-1]
    n_eff = lambda e: e.sum() ** 2 / (e ** 2).sum()
    out = {"六份两两平均相关": off(P, six), "六份在日内最差 5% 日子里的相关": off(X, six), "六份尾部同时亏的概率（一份在最差 5% 时另一份也在）": np.mean([tail(S[a], S[c]) for a, c in combinations(six, 2)]), "六份同一天全亏的比例": (S[six] < 0).all(axis=1).mean(), "六份有效独立数": n_eff(ev), "六份第一主成分占比": ev[0] / 6, "30 份有效独立数": n_eff(ev30), "30 份第一主成分占比": ev30[0] / 30, "30 份平均相关": off(A.corr(), list(A)), "十条腿有效独立数": n_eff(evall),
           "六份分散化比率": S[six].std().mean() / S[six].mean(axis=1).std(), "日内和波段的相关": mix.corr().iloc[0, 1], "日内和波段：QQQ 大跌日的相关": mix[down].corr().iloc[0, 1], "日内和波段：尾部同时亏": tail(mix.日内六份平均, mix.波段四条平均), "波段四条平均相关": off(P, list(rules)), "大跌日日内平均": mix.日内六份平均[down].mean(), "大跌日波段平均": mix.波段四条平均[down].mean()}
    # 67 组波段的有效独立数
    c67 = pd.DataFrame({n: b.run(zero, w) for n, (_, w) in sw.configs().items()})
    e67 = np.linalg.eigvalsh(c67.corr())[::-1]
    out |= {"67 组有效独立数": n_eff(e67), "67 组第一主成分占比": e67[0] / 67, "67 组平均相关": off(c67.corr(), list(c67))}
    E.save(out, "portfolio_analysis", "diversification")
    print({a: round(float(v), 3) for a, v in out.items()})
    # 风险贡献（日内 6 份各 1/6，波段 4 条各 1/4）
    W = np.r_[np.full(6, 1 / 6), np.full(4, 1 / 4)]
    C = S.cov().to_numpy()
    tot = np.sqrt(W @ C @ W)
    contrib = pd.DataFrame({"风险贡献": W * (C @ W) / tot ** 2, "收益贡献": W * S.mean().to_numpy() / (W @ S.mean().to_numpy())}, S.columns)
    E.save(contrib, "portfolio_analysis", "contribution")
    print(contrib.round(3).T.to_string())
    # 留一法、去掉两三份、只留几份；空出来的钱给剩下的，或者空着
    w0 = V["B"][1]
    L = {p: legs[p] for p in E.SIX}
    full = quick(b.run(V["B"][0], w0), rf)
    rows = {"全部": full}
    for n in range(1, 6):
        for c in combinations(E.SIX, n):
            rows[("去掉 " if n >= 4 else "只留 ") + "、".join(str(p) for p in (sorted(set(E.SIX) - set(c)) if n >= 4 else c)) + " 分"] = quick(b.run(E.mean_leg([L[p] for p in c]), w0), rf) | {"留几份": n}
    for n in rules:
        rows[f"去掉波段：{n}（其余三条平分）"] = quick(b.run(V["B"][0], sw.cut(sum(w for m, w in rules.items() if m != n) / 3)), rf)
    rows["只有日内"] = quick(b.run(V["B"][0], np.zeros(b.mk.n)), rf)
    rows["只有波段"] = quick(b.run(zero, w0), rf)
    O = pd.DataFrame(rows).T
    E.save(O, "portfolio_analysis", "leave_out")
    print(O[~O.index.str.startswith("只留")].astype(float).round(4).to_string(), "\n", O.groupby("留几份")[["年化", "夏普", "最大回撤"]].agg(["min", "median", "max"]).to_string())
    # 三版比较
    Rv = pd.DataFrame({v: b.run(leg, w, **o) for v, (leg, w, o) in V.items()} | {"QQQ 一直拿": q})
    spy = pd.read_parquet(E.ROOT / "cache/us/etf_daily.parquet").query("s == 'SPY'").set_index("t").c.astype(float).pct_change()
    spy.index = pd.DatetimeIndex(spy.index).tz_localize(None).normalize()
    Rv["SPY 一直拿（含息）"] = spy.reindex(days).fillna(0)
    ex = Rv.sub(rf, axis=0)
    vol = lambda x: (x.rolling(60, min_periods=20).std().shift() * 252 ** .5).bfill()
    same = pd.DataFrame({f"{c}": (ex[c] * (.15 / vol(ex[c])).clip(upper=2.5) + rf) for c in Rv})
    comp = {}
    for c in Rv:
        x, m = ex[c], ex["QQQ 一直拿"]
        beta = x.cov(m) / m.var()
        te = (Rv[c] - Rv["QQQ 一直拿"]).std() * 252 ** .5
        up, dn = q > 0, q < 0
        comp[c] = quick(Rv[c], rf) | {"Alpha（年）": (x.mean() - beta * m.mean()) * 252, "Alpha t": ((a := x - beta * m).mean() / a.std() * len(a) ** .5), "Beta": beta, "相关": x.corr(m), "跟踪误差": te, "信息比率": ((Rv[c] - Rv["QQQ 一直拿"]).mean() * 252 / te) if te > 1e-9 else np.nan, "上涨日捕获": Rv[c][up].mean() / q[up].mean(), "下跌日捕获": Rv[c][dn].mean() / q[dn].mean(), "同波动15%·年化": cagr(same[c]), "同波动15%·回撤": drawdown(same[c]).max()}
    ga = Rv.std()
    comp["A 降杠杆到和 B 一样的波动"] = quick(rf + ex.A * ga.B / ga.A, rf)
    comp["B+ 降杠杆到和 B 一样的波动"] = quick(rf + ex["B+"] * ga.B / ga["B+"], rf)
    comp["QQQ 降到和 B 一样的波动"] = quick(rf + ex["QQQ 一直拿"] * ga.B / ga["QQQ 一直拿"], rf)
    # 同平均敞口
    ta, tb = (b.run(V[v][0], V[v][1], table=True)[1] for v in ("A", "B"))
    act = lambda v, t: (t.日内倍数 * np.abs(V[v][0][1][k]) / 2).mean()
    comp["现金（短期国债）"] = {"年化": cagr(rf), "最大回撤": 0.0}
    Cm = pd.DataFrame(comp).T
    E.save(Cm, "portfolio_analysis", "comparison")
    print(Cm.astype(float).round(3).T.to_string())
    # 配对自助：版本之差
    d = {}
    ix = boot_index(len(Rv), 5000, 21)
    for a, c in (("B", "A"), ("C", "B"), ("C", "A"), ("B+", "B"), ("B", "QQQ 一直拿"), ("A", "QQQ 一直拿")):
        x, y, xa, ya = Rv[a].to_numpy(), Rv[c].to_numpy(), ex[a].to_numpy(), ex[c].to_numpy()
        n = 252 / len(x)
        dc = np.exp(np.log1p(x)[ix].sum(1) * n) - np.exp(np.log1p(y)[ix].sum(1) * n)
        sr = lambda z: z[ix].mean(1) / z[ix].std(1) * 252 ** .5
        ds = sr(xa) - sr(ya)
        dds = lambda z: np.array([drawdown(z[i]).max() for i in ix[:2000]])
        dd = dds(x) - dds(y)
        d[f"{a} 减 {c}"] = {"年化差": cagr(x) - cagr(y), "年化差 2.5%": np.quantile(dc, .025), "年化差 97.5%": np.quantile(dc, .975), "年化更高的概率": (dc > 0).mean(), "夏普差": xa.mean() / xa.std() * 252 ** .5 - ya.mean() / ya.std() * 252 ** .5, "夏普差 2.5%": np.quantile(ds, .025), "夏普差 97.5%": np.quantile(ds, .975), "夏普更高的概率": (ds > 0).mean(), "回撤更小的概率": (dd < 0).mean()}
    d = pd.DataFrame(d).T
    E.save(d, "portfolio_analysis", "paired_bootstrap")
    print(d.round(4).T.to_string())
