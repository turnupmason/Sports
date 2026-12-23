"""阶段六：组合。一本账、整股、实测成本。权重每次只用昨天以前的策略收益算。
python3 c6_portfolio.py formal|alloc0|alloc1|alloc2|size    （可并行跑几份）"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SEED, SYMS, TECH  # noqa

START = "2016-10-03"  # 普通 ETF 的策略收益从 2016-04 起，权重至少要看 120 天
DAYS = M.cal()[0]
LIVE = DAYS[(DAYS >= START) & (DAYS <= M.END)]
U = M.UNI["groups"]
KIND = {"A2整套": dict(thr=.4), "六份整套": {}, "只日内": dict(swing=False, bills=False), "只日内A2": dict(swing=False, bills=False, thr=.4), "只波段": dict(intraday=False, bills=False)}
VCODE = {"A2整套": "T16", "六份整套": "T15", "只日内": "T04", "只日内A2": "T05", "只波段": "T08"}
OK = None


def good():
    q = pd.read_csv(HERE / "Asset_Data_Quality.csv").set_index("代码")
    return [s for s in SYMS if q.结论[s] == "合格"]


def members(p):
    x = {"P01": "QQQ", "P02": "QQQ SPY", "P03": "QQQ IWM", "P04": "QQQ SPY IWM", "P05": "QQQ SMH", "P06": "QQQ XLK XLF XLE", "P07": "QQQ GLD", "P08": "QQQ TLT", "P09": "QQQ GLD TLT", "P10": "QQQ SPY IWM GLD TLT", "P11": "QQQ SPY DIA IWM VTI MDY", "P12": " ".join(U["行业"]), "P13": "QQQ SPY IWM EFA EEM GLD TLT IEF XLP XLU"}
    if p in x:
        return x[p].split()
    return [s for s in good() if s not in TECH] if p == "P17" else good()


NAME = {"P01": "单跑 QQQ", "P02": "QQQ＋SPY", "P03": "QQQ＋IWM", "P04": "QQQ＋SPY＋IWM", "P05": "QQQ＋SMH", "P06": "QQQ＋科技金融能源", "P07": "QQQ＋GLD", "P08": "QQQ＋TLT", "P09": "QQQ＋GLD＋TLT", "P10": "QQQ＋SPY＋IWM＋GLD＋TLT", "P11": "美国宽基六只", "P12": "11 个行业", "P13": "股票加防御 10 只", "P14": "全部合格 ETF", "P15": "过去聚类各取一只", "P16": "过去表现达标的", "P17": "全部非科技"}


@lru_cache(None)
def solo(kind):
    """每只单独跑这套策略的日收益（实测成本）；QQQ 用原来的 TQQQ＋QQQM 成交。"""
    d = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
    x = pd.DataFrame({s: d[f"{s}|{VCODE[kind]}"] for s in SYMS})
    x["QQQ"] = E.bplus(bp=E.measured(), **KIND[kind])[0].r.reindex(x.index)
    return x


def erc(C, b=None):
    """等风险：逐个坐标解一元二次方程（Griveau-Billion 等 2013），有负相关也收敛。"""
    n = len(C)
    b = np.ones(n) / n if b is None else b
    x = np.sqrt(b / np.diag(C))
    y = C @ x
    for _ in range(300):
        old = x.copy()
        for i in range(n):
            q = y[i] - C[i, i] * x[i]
            new = (-q + np.sqrt(q * q + 4 * C[i, i] * b[i])) / (2 * C[i, i])
            y += C[:, i] * (new - x[i])
            x[i] = new
        if np.abs(x / old - 1).max() < 1e-7:
            break
    return x / x.sum()


def hrp(C):
    v = np.sqrt(np.diag(C))
    R = C / np.outer(v, v)
    d = np.sqrt(np.clip((1 - R) / 2, 0, 1))
    np.fill_diagonal(d, 0)
    o = list(leaves_list(linkage(squareform(d, checks=False), "average")))
    w, todo = np.ones(len(C)), [o]
    var = lambda k: (lambda i: i @ C[np.ix_(k, k)] @ i)((1 / np.diag(C)[k]) / (1 / np.diag(C)[k]).sum())
    while todo:
        k = todo.pop()
        if len(k) < 2:
            continue
        a, b = k[:len(k) // 2], k[len(k) // 2:]
        s = 1 - var(a) / (var(a) + var(b))
        w[a] *= s
        w[b] *= 1 - s
        todo += [a, b]
    return w / w.sum()


def groups_erc(C, lab):
    """类内反波动，类间等风险。"""
    ks = list(dict.fromkeys(lab))
    G = np.zeros((len(ks), len(C)))
    iv = 1 / np.sqrt(np.diag(C))
    for j, k in enumerate(ks):
        m = np.array([x == k for x in lab])
        G[j, m] = iv[m] / iv[m].sum()
    return erc(G @ C @ G.T) @ G


def cluster(X, k):
    R = np.nan_to_num(np.corrcoef(X.T), nan=0)
    d = np.sqrt(np.clip((1 - R) / 2, 0, 1))
    np.fill_diagonal(d, 0)
    return fcluster(linkage(squareform(d, checks=False), "average"), min(k, len(R)), "maxclust")


def alloc(how, X, syms):
    """X：过去 252 天（天×标的）策略收益。"""
    n = X.shape[1]
    if n == 1:
        return np.ones(1)
    C = np.cov(X.T)
    C = .5 * C + .5 * np.diag(np.diag(C)) + np.eye(n) * 1e-12
    if how == "等权":
        return np.ones(n) / n
    if how == "等风险（ERC）":
        return erc(C)
    if how == "反波动":
        x = 1 / np.sqrt(np.diag(C))
        return x / x.sum()
    if how == "风险平价（只看波动和相关，按类别）":
        return groups_erc(C, [GROUP[s] for s in syms])
    if how == "HRP":
        return hrp(C)
    if how == "有上限的最小方差":
        top = min(max(2 / n, .25), 1)
        s = 1 / np.diag(C).mean()
        return minimize(lambda w: w @ C @ w * s, np.ones(n) / n, jac=lambda w: 2 * C @ w * s, bounds=[(0, top)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP").x.clip(0)
    if how == "固定类别风险预算":
        g = [GROUP[s] for s in syms]
        b = np.array([1 / len(set(g)) / g.count(x) for x in g])
        x = b / np.sqrt(np.diag(C))
        return x / x.sum()
    return groups_erc(C, list(cluster(X, 4)))


def picks(p, X, i):
    """P15、P16：每年第一天重选，只看昨天以前。"""
    sh = lambda a: a.mean() / a.std() if a.std() > 0 else -9
    past = X.iloc[max(0, i - (252 if p == "P15" else 504)):i]
    past = past.loc[:, past.notna().sum() >= 120]
    if p == "P15":
        lab = cluster(past.fillna(0).to_numpy(), 6)
        return [max([s for s, k in zip(past.columns, lab) if k == c], key=lambda s: sh(past[s].dropna())) for c in np.unique(lab)]
    out = []
    for s in past:
        a = past[s].dropna()
        h = len(a) // 2
        if sh(a) * 252 ** .5 > .5 and a[:h].mean() > 0 and a[h:].mean() > 0:
            out.append(s)
    return out or ["QQQ"]


def weights(p, kind="A2整套", how="等风险（ERC）", freq="月"):
    """→ 标的清单，份额 [标的, 全日历天]。"""
    syms = members(p)
    X = solo(kind)[syms]
    X = X[X.index >= M.CFG["cross_start"]]
    F = np.zeros((len(syms), len(DAYS)))
    per = LIVE.to_period({"周": "W", "月": "M", "季": "Q"}[freq])
    now, chosen, year = np.zeros(len(syms)), syms, None
    for j, d in enumerate(LIVE):
        if j == 0 or per[j] != per[j - 1]:
            i = X.index.get_loc(d)
            if p in ("P15", "P16") and d.year != year:
                chosen, year = picks(p, X, i), d.year
            past = X.iloc[max(0, i - 252):i]
            use = [s for s in chosen if past[s].notna().sum() >= 120 and past[s].std() > 0]
            now = np.zeros(len(syms))
            if use:
                now[[syms.index(s) for s in use]] = alloc(how, past[use].fillna(0).to_numpy(), use)
        F[:, DAYS.get_loc(d)] = now
    keep = F.sum(1) > 0
    return [s for s, k in zip(syms, keep) if k], F[keep]


def play(syms, F, kind="A2整套", **o):
    return E.run(syms, legs=E.FIRST, f=F, start=START, bp=o.pop("bp", None) or E.measured(), **(KIND[kind] | ({"gcap": 1.9} if len(syms) > 1 else {}) | o))  # 登记的口径：组合总敞口不超 1.9


_b = {}


def boot_sharpe(a, b, runs=10000, block=21):
    """配对重抽样：a 比 b 夏普高多少，单边 p，95% 区间。a、b 是日超额收益。"""
    n = len(a)
    if (n, block) not in _b:
        g = np.random.default_rng(SEED + block)
        s = g.integers(0, n, (runs, -(-n // block)))
        ix = ((s[:, :, None] + np.arange(block)) % n).reshape(runs, -1)[:, :n]
        _b[n, block] = np.stack([np.bincount(i, minlength=n) for i in ix]).astype(np.float32)
    w = _b[n, block]
    f = lambda x: (lambda m, s: m / np.sqrt(s - m * m) * 252 ** .5)(w @ x.astype(np.float32) / n, w @ (x * x).astype(np.float32) / n)
    d = f(a) - f(b)
    g = lambda x: x.mean() / x.std() * 252 ** .5
    return g(a) - g(b), float((d <= 0).mean()), *np.quantile(d, [.025, .975])


def line(T, p, syms, F, base=None):
    r = T.r
    q = E.stats(r, T)
    f = M.riskfree().reindex(r.index)
    x = r - f
    h = r.index < "2021"
    n0 = T.nav.shift().fillna(T.attrs["money"]).to_numpy()
    c = (p[:, :, :2].sum(2) - p[:, :, 2:].sum(2)) / n0[:, None]
    gain = c.sum(0) / c.sum()
    risk = np.array([np.cov(c[:, j], c.sum(1))[0, 1] for j in range(len(syms))]) / c.sum(1).var(ddof=1)
    ff = F[:, np.isin(DAYS, r.index)]
    q |= {"平均几只": (ff > .001).sum(0).mean(), "有效几份（按份额）": (1 / (ff ** 2).sum(0)).mean(), "2018年": (1 + r["2018"]).prod() - 1, "2022年": (1 + r["2022"]).prod() - 1, "QQQ平均份额": ff[syms.index("QQQ")].mean() if "QQQ" in syms else 0.0, "最大一只的风险占比": risk.max(), "最大风险是": syms[int(risk.argmax())], "科技风险占比": sum(k for s, k in zip(syms, risk) if s in TECH), "没成交的单": T.没成交的单.sum(), "夏普16-20": x[h].mean() / x[h].std() * 252 ** .5, "夏普21-26": x[~h].mean() / x[~h].std() * 252 ** .5}
    if base is not None:
        y = base - f
        d, pp, lo, hi = boot_sharpe(x.to_numpy(), y.to_numpy())
        s = lambda z: z.mean() / z.std() * 252 ** .5
        q |= {"夏普差": d, "p": pp, "差低": lo, "差高": hi, "夏普差16-20": s(x[h]) - s(y[h]), "夏普差21-26": s(x[~h]) - s(y[~h]), "相关": x.corr(y)}
    return q, pd.DataFrame({"标的": syms, "收益占比": gain, "风险占比": risk, "平均份额": ff.mean(1)})


def basic():
    one = np.zeros((1, len(DAYS)))
    one[0, DAYS >= START] = 1
    return one


if __name__ == "__main__":
    part = sys.argv[1]
    P = [f"P{i:02d}" for i in range(2, 18)]
    one = basic()
    rows, contrib, daily = [], [], {}
    T1, p1 = play(["QQQ"], one)
    base = T1.r
    if part == "formal":
        T0, p0 = play(["QQQ"], one, "六份整套")
        for nm, T, p, k in (("P00", T0, p0, "六份整套"), ("P01", T1, p1, "A2整套")):
            q, c = line(T, p, ["QQQ"], one, base if nm == "P00" else None)
            rows.append({"编号": nm, "组合": "单跑 QQQ", "逻辑": k, "口径": "正式", **q})
            daily[nm] = T.r
        for p in P:
            for k in KIND:
                ss, F = weights(p, k)
                T, pn = play(ss, F, k)
                b = base if k == "A2整套" else play(["QQQ"], one, k)[0].r
                q, c = line(T, pn, ss, F, b)
                rows.append({"编号": p, "组合": NAME[p], "逻辑": k, "口径": "正式" if k == "A2整套" else "探索（对同逻辑单跑 QQQ）", **q})
                daily[p if k == "A2整套" else f"{p}|{k}"] = T.r
                if k == "A2整套":
                    contrib.append(c.assign(编号=p))
                    w = pd.DataFrame(F[:, np.isin(DAYS, T.index)].T, T.index, ss)
                    w[w.index.to_series().dt.to_period("M").diff().ne(pd.tseries.offsets.MonthEnd(0))].to_csv(RAW / f"c6_weights_{p}.csv", encoding="utf-8-sig") if p in ("P09", "P10", "P15", "P16") else None
                    # 放到和单跑 QQQ 差不多的波动：份额×（QQQ 策略过去 252 天波动÷组合过去 252 天波动），每月定，最多 3 倍，总等效敞口不超 1.9
                    v = (base.rolling(252, min_periods=60).std() / T.r.rolling(252, min_periods=60).std()).clip(1 / 3, 3).shift().fillna(1.0)
                    v = v.groupby(v.index.to_period("M")).transform("first").reindex(DAYS).fillna(1.0).to_numpy()
                    T2, pn2 = play(ss, F * v, k, gcap=1.9)
                    q, _ = line(T2, pn2, ss, F * v, base)
                    rows.append({"编号": p, "组合": NAME[p], "逻辑": k, "口径": "放到同样波动（敞口不超1.9）", **q})
                    daily[f"{p}|同波动"] = T2.r
                    two = {a: tuple(np.array(x) * 2) for a, x in E.measured().items()}
                    T3 = play(ss, F, k, bp=two, fee=6e-5)[0]
                    rows[-2] |= {"成本翻倍年化": E.stats(T3.r)["年化"], "成本翻倍夏普": E.stats(T3.r)["夏普"]}
            print(p, NAME[p], {a: round(rows[-2][a] if False else [r for r in rows if r["编号"] == p and r["口径"] == "正式"][0][a], 3) for a in ("年化", "回撤", "夏普", "夏普差", "p")}, flush=True)
        t = pd.DataFrame(rows)
        m = t.index[(t.口径 == "正式") & ~t.编号.isin(["P00", "P01"])]
        from c3_general import bh, holm
        x = json_x = pd.read_csv(RAW / "c8_exec_tests.csv") if (RAW / "c8_exec_tests.csv").exists() else None
        ps = np.r_[t.p[m], x.p.to_numpy()] if x is not None else t.p[m].to_numpy()
        t.loc[m, "组内Holm p"], t.loc[m, "组内BH p"] = holm(ps)[:len(m)], bh(ps)[:len(m)]
        b0 = t[t.编号 == "P01"].iloc[0]
        both = (t.loc[m, "夏普差16-20"] >= 0) & (t.loc[m, "夏普差21-26"] >= 0)
        t.loc[m, "结论"] = np.where((t.loc[m, "组内Holm p"] < .05) & both, "可靠改进", np.where((t.loc[m, "夏普差"] >= .10) & both & (t.loc[m, "回撤"] <= .8 * b0.回撤), "有研究价值", "没通过"))
        t.to_csv(RAW / "c6_portfolios.csv", index=False, encoding="utf-8-sig")
        pd.concat(contrib).to_csv(RAW / "c6_contrib.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(daily).to_parquet(RAW / "c6_daily.parquet")
        print(t[t.逻辑 == "A2整套"][["编号", "组合", "口径", "年化", "回撤", "夏普", "卡玛", "夏普差", "p", "组内Holm p", "夏普差16-20", "夏普差21-26", "2018年", "2022年", "结论"]].round(3).to_string())
    elif part.startswith("alloc"):
        hows = ["等权", "等风险（ERC）", "反波动", "风险平价（只看波动和相关，按类别）", "HRP", "有上限的最小方差", "固定类别风险预算", "聚类后等风险"]
        for p in P[int(part[5:])::3]:
            for h in hows:
                for f in ("周", "月", "季"):
                    ss, F = weights(p, how=h, freq=f)
                    T, pn = play(ss, F)
                    s = E.stats(T.r, T)
                    rows.append({"编号": p, "组合": NAME[p], "分配": h, "调整": f, **{a: s[a] for a in ("年化", "回撤", "夏普", "卡玛", "换手", "成本年")}, "夏普差": s["夏普"] - E.stats(base)["夏普"]})
            print(p, flush=True)
        pd.DataFrame(rows).to_csv(RAW / f"c6_{part}.csv", index=False, encoding="utf-8-sig")
    else:
        for p in ("P01", "P07", "P09", "P10", "P13", "P14"):
            ss, F = weights(p) if p != "P01" else (["QQQ"], one)
            for m in (3000, 10000, 25000, 50000, 100000, 500000):
                T, pn = play(ss, F, money=m, part=.05)
                s = E.stats(T.r, T)
                rows.append({"编号": p, "组合": NAME[p], "试什么": "本金", "值": m, **{a: s[a] for a in ("年化", "回撤", "夏普", "换手")}, "收盘平均敞口": T.收盘等效倍.mean()})
            for g in (1.0, 1.25, 1.5, 1.75, 1.9):
                T, pn = play(ss, F, cap=g, gcap=g, strict=True, trim=True, mult=min(1.5, g))
                s = E.stats(T.r, T)
                rows.append({"编号": p, "组合": NAME[p], "试什么": "敞口上限", "值": g, **{a: s[a] for a in ("年化", "回撤", "夏普", "换手")}, "最大等效倍": T.最大等效倍.max()})
        t = pd.DataFrame(rows)
        t.to_csv(RAW / "c6_size.csv", index=False, encoding="utf-8-sig")
        print(t.round(3).to_string())
