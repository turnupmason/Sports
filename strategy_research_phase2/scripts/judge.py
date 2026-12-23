"""统一判定：和修正版 B+ 比，按 configs/acceptance.json 里事先写好的标准给结论，并回填登记表。"""
import fcntl

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import ev
from ev import HERE, RAW, SEED, V1

import sys  # noqa
sys.path.insert(0, str(ev.ROOT))
from health import after_tax  # noqa

REG = HERE / "Experiment_Registry.csv"


def boot(n, runs=10000, block=21, seed=SEED):
    """循环区块重抽样的下标，配对用同一套。"""
    g = np.random.default_rng(seed)
    s = g.integers(0, n, (runs, -(-n // block)))
    return ((s[:, :, None] + np.arange(block)) % n).reshape(runs, -1)[:, :n]


_ix = {}


def sharpe_diff(a, b, runs=10000, block=21):
    """a、b：日超额收益。返回夏普差、单边 p（a 不比 b 强）、90% 区间。"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    n = len(a)
    ix = _ix.setdefault((n, runs, block), boot(n, runs, block))
    f = lambda x: x.mean(-1) / x.std(-1) * 252 ** .5
    d = np.concatenate([f(a[i]) - f(b[i]) for i in np.array_split(ix, 10)])
    got = f(a) - f(b)
    return got, float((d <= 0).mean()), float(np.quantile(d, .05)), float(np.quantile(d, .95))


def row(desk, r, T=None, base=None, twice=None):
    """一条实验的全部数字。twice：成本翻倍时的日收益。"""
    rf = desk.rf.reindex(r.index)
    x = r - rf
    q = ev.stats(r, desk.rf, T)
    sh = lambda y: y.mean() / y.std() * 252 ** .5
    half = r.index < "2021-01-01"
    q |= {"税后年化": after_tax(r, ev.CFG["costs"]["tax_rate"]), "2022年": (1 + r["2022"]).prod() - 1, "夏普16-20": sh(x[half]), "夏普21-26": sh(x[~half])}
    if twice is not None:
        q["成本翻倍年化"] = ev.stats(twice)["年化"]
    if base is not None:
        y = base - rf
        d, p, lo, hi = sharpe_diff(x, y)
        q |= {"夏普差": d, "p": p, "差5%": lo, "差95%": hi, "夏普差16-20": sh(x[half]) - sh(y[half]), "夏普差21-26": sh(x[~half]) - sh(y[~half])}
    return q


def verdict(t, base):
    """t：一张实验表（index=编号，有列 方向）。加上 Holm p、结论。"""
    t = t.copy()
    t["Holm p"] = np.nan
    for _, g in t.groupby("方向"):
        p = g.p.sort_values()
        adj = np.maximum.accumulate(np.minimum(p.to_numpy() * np.arange(len(p), 0, -1), 1))
        t.loc[p.index, "Holm p"] = adj
    out = []
    for i, r in t.iterrows():
        near = t[(t.方向 == r.方向)].夏普差
        c22 = r["2022年"] >= base["2022年"] - .03
        solid = r["Holm p"] < .05 and r["夏普差16-20"] >= 0 and r["夏普差21-26"] >= 0 and c22 and (near > -.03).all()
        useful = r.换手 <= .7 * base["换手"] and r.夏普差 >= -.03 and c22 and r.成本翻倍年化 >= base["成本翻倍年化"] and min(r["夏普差16-20"], r["夏普差21-26"]) > -.10
        out.append("可靠改进" if solid else "有研究价值" if useful else "没通过")
    t["结论"] = out
    return t


def fill(t):
    """把结果写回登记表。几个脚本同时跑，写之前先锁住。"""
    with open(REG.with_suffix(".lock"), "w") as k:
        fcntl.flock(k, fcntl.LOCK_EX)
        _fill(t)


def _fill(t):
    g = pd.read_csv(REG)
    for c in ("结论", "夏普", "夏普差", "p", "Holm p", "年化", "回撤", "换手", "成本翻倍年化", "2022年", "备注"):
        if c not in g:
            g[c] = pd.Series(dtype=object)
        g[c] = g[c].astype(object)
    g["状态"] = g["状态"].astype(object)
    k = g.set_index("编号").index
    for i, r in t.iterrows():
        j = k.get_loc(i)
        for c in t.columns:
            if c in g and c not in ("方向", "状态"):
                v = r[c]
                g.at[j, c] = round(float(v), 4) if isinstance(v, (float, np.floating)) else v
        g.at[j, "状态"] = "已跑"
    g.to_csv(REG, index=False, encoding="utf-8-sig")


def psr(x, sr0=0.0):
    """真实夏普（日）大于 sr0 的把握，已算进偏度和厚尾。"""
    s, T = x.mean() / x.std(ddof=1), len(x)
    return norm.cdf((s - sr0) * (T - 1) ** .5 / np.sqrt(1 - skew(x) * s + (kurtosis(x, fisher=False) - 1) / 4 * s ** 2))


def sr0(sd, N):
    """试 N 次、各次夏普离散度 sd 时，纯靠运气的最高夏普。"""
    e = .5772156649
    return sd * ((1 - e) * norm.ppf(1 - 1 / N) + e * norm.ppf(1 - 1 / (N * np.e)))
