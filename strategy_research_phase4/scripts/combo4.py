"""把月末国债加到 A2、B+ 上。钱从哪来：只用当天本来放在短债里的那份，不多借、不挤日内的额度。
两种买法：①短债整份换成 TLT；②买三倍的 TMF，最多占本金 23%（≈ 0.7 倍 TLT），券商对它按 75% 收保证金，所以一块算 1.5 块额度。"""
import sys

import numpy as np
import pandas as pd

import prem as P

sys.path.insert(0, str(P.ROOT / "strategy_research_phase2/scripts"))
import ev  # noqa

A0, Z0 = "2016-02-01", "2026-12-22"
DESK = ev.Desk()
RF, PX = DESK.rf, P.etf().reindex(DESK.days)
HELD = (P.left(P.base().index) <= 5).reindex(DESK.days).fillna(False)


def layer(T, sym, most, marg, bp, k=None):
    """某天收盘定的仓位：明天在月末窗口里就拿，不超过短债那份。返回日超额收益。"""
    held = HELD if k is None else (P.left(P.base().index) <= k).reindex(DESK.days).fillna(False)
    on = held.shift(-1).fillna(False).reindex(T.index).astype(bool)
    start = on & ~on.shift().fillna(False).astype(bool)
    w = pd.Series(np.where(start, np.minimum(most, T.收盘短债倍 / marg), np.nan), T.index)
    w = w.where(start | ~on, w.ffill()).where(on, 0).fillna(0)
    x = PX[sym].pct_change(fill_method=None).reindex(T.index) - RF.reindex(T.index)
    return (w.shift() * x).fillna(0) - w.diff().abs().fillna(0) * bp * 1e-4, w


def show(r):
    q = ev.stats(r, RF)
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    return {k: q[k] for k in ("年化", "回撤", "夏普", "波动")} | {"最差月": m.min(), "亏钱月": (m < 0).mean(), "2022": (1 + r["2022"]).prod() - 1}


def sharpe(x):
    return x.mean(0) / x.std(0) * 252 ** .5


def ci(a, b, n=4000, block=21, seed=20261225):
    """b 减 a 的年化和夏普差，90% 区间（同一批整块）。"""
    rng, z = np.random.default_rng(seed), np.c_[a, b]
    N, k = len(z), len(z) // block
    i = (rng.integers(0, N - block, (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)
    y = z[i]
    s = y.mean(1) / y.std(1) * 252 ** .5
    d = (y[:, :, 1] - y[:, :, 0]).mean(1) * 252
    return np.quantile(d, [.05, .95]), np.quantile(s[:, 1] - s[:, 0], [.05, .95]), (s[:, 1] > s[:, 0]).mean()


if __name__ == "__main__":
    out = []
    for name, kw in {"A2": {"thr": .4}, "B+": {}, "七成A2": {"thr": .4}}.items():
        T = DESK.run(**kw, start=A0, end=Z0, money=10_000.0)
        f = .7 if name == "七成A2" else 1
        r = f * T.r + (1 - f) * RF.reindex(T.index)
        T = T.assign(收盘短债倍=f * T.收盘短债倍 + (1 - f))
        out.append({"账户": name, "加什么": "不加", **show(r)})
        for tag, a in {"短债换 TLT": ("TLT", 9, 1, 1), "短债换 IEF": ("IEF", 9, 1, 1), "TMF 最多 23%": ("TMF", .23, 1.5, 4)}.items():
            x, w = layer(T, *a)
            y = r + x
            e = r - RF.reindex(r.index)
            d, s, p = ci(e.to_numpy(), (e + x).to_numpy())
            out.append({"账户": name, "加什么": tag, **show(y), "每年多赚": x.mean() * 252, "多赚90%": f"{d[0]:.2%}..{d[1]:.2%}", "夏普差90%": f"{s[0]:.2f}..{s[1]:.2f}", "夏普更高的概率": p, "和账户相关": x.corr(r), "平均仓位(窗口内)": w[w > 0].mean(), "没钱可用的月": 1 - (w > 0).groupby([w.index.year, w.index.month]).any().mean()})
    t = pd.DataFrame(out)
    t.to_csv(P.ROOT / "strategy_research_phase4/results/combo_month_end.csv", index=False)
    print(t.round(4).to_string(index=False))
