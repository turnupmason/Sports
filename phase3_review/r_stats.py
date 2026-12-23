"""第 6、10、11 项：两个执行检验用修正引擎重算；22 个正式检验一起修正；DSR 对试验次数的敏感性；看多久才分得出来。约 1 分钟。"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import boot
from boot import E, M, OUT, P3, ROOT, RAW3
from c3_general import bh, holm
from c6_portfolio import START, boot_sharpe
from r_port import ex

sys.path.insert(0, str(ROOT / "strategy_research_phase2/scripts"))
sys.path.insert(0, str(P3 / "Forward_Testing"))
from judge import psr, sr0  # noqa
from power import line  # noqa

V = pd.read_parquet(OUT / "main_daily.parquet")
rf = M.riskfree()


def exec_tests():
    """X1：A2 用 QQQ 对用 TQQQ。X2：B+ 对“QQQ 成交＋短债”。两边都有短债。区间沿用原检验（E.run 默认起点）。"""
    Q = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}
    r = {k: E.run(["QQQ"], bp=E.measured(), **o)[0].r for k, o in {"A2Q": dict(legs=Q, thr=.4), "A2T": dict(legs=E.FIRST, thr=.4), "BQ": dict(legs=Q), "BT": dict(legs=E.FIRST)}.items()}
    rows = []
    for i, a, b, n in (("X1", "A2Q", "A2T", "A2 用 QQQ 比用 TQQQ"), ("X2", "BT", "BQ", "B+（TQQQ）比 B（QQQ＋短债）")):
        for blk in (5, 21, 63):
            d, p, lo, hi = boot_sharpe(ex(r[a]), ex(r[b]), block=blk)
            rows.append({"编号": i, "内容": n, "块": blk, "夏普差": d, "差低": lo, "差高": hi, "p": p})
    return pd.DataFrame(rows)


def all22(X):
    """第一组 G1 G2 G3，第二组 A2G，第三组 P02–P17、X1、X2。和预注册的分组一样。"""
    old = pd.read_csv(RAW3 / "c11_all_p.csv")
    g = pd.read_csv(OUT / "tests_general.csv").query("引擎 == '修正版' and 成本 == '报价＋规费' and 块 == 21")
    g = {x.split()[0]: (e, p) for x, e, p in zip(g.检验, g.估计, g.单边p)}
    P = pd.read_csv(OUT / "port_tables.csv").query("表.str.startswith('①') and 编号 != 'P01'").set_index("编号")
    x = X[X.块 == 21].set_index("编号")
    pick = lambda i: g[i] if i in g else (P.夏普差[i], P.单边p[i]) if i[0] == "P" else (x.夏普差[i], x.p[i])
    t = pd.DataFrame({"组": old.组, "编号": old.编号, "内容": old.内容, "原报告估计": old.估计, "原报告p": old.原始p, "复核估计": [pick(i)[0] for i in old.编号], "复核p": [pick(i)[1] for i in old.编号]})
    t["命中0次"] = t.复核p == 0
    for k, f in (("Holm", holm), ("BH", bh)):
        t[f"组内{k}"] = t.groupby("组").复核p.transform(lambda s: f(s))
        t[f"22个一起{k}"] = f(t.复核p)
    t["算不算成立（组内Holm<0.05）"] = t.组内Holm < .05
    assert len(t) == 22
    return t


def dsr():
    """试过多少次不好数，所以给一排次数和三种离散度，看结论稳不稳。它是“扣掉挑选运气后，真夏普大于 0 的统计把握”，不是赚钱概率。"""
    D = pd.read_parquet(OUT / "c2_daily.parquet").astype(float)
    def spread(tag):
        z = D[[c for c in D if c.endswith("|T16" + tag) and not c.startswith(("XLC|", "QQQ!"))]].dropna().sub(rf, axis=0).dropna()
        return (z.mean() / z.std()).std(), z.shape[1]
    S = {n: spread(k) for n, k in (("零滑点＋零规费", "|零滑点＋零规费"), ("零滑点＋规费，原报告口径", "|零滑点＋规费"), ("扣实测成本，过严", ""))}
    rows = []
    for v in ("B+", "A2", "七成A2", "A2用QQQ"):
        e = ex(V[v])
        s = e.mean() / e.std(ddof=1)
        for nm, sd in (("一开始就只做 QQQ：小改动之间的离散（年化 0.066，第二阶段口径）", .066 / 252 ** .5), *((f"从 {n} 只标的里挑出来的：各标的离散年化 {sd * 252 ** .5:.2f}（{k}）", sd) for k, (sd, n) in S.items())):
            for N in (1, 10, 43, 110, 200, 500, 1500, 5000):
                rows.append({"版本": v, "假设": nm, "试过几次": N, "DSR": psr(e, sr0(sd, N) if N > 1 else 0.0), "纯靠运气的最高夏普（年化）": sr0(sd, N) * 252 ** .5 if N > 1 else 0.0, "实际夏普": s * 252 ** .5})
    return pd.DataFrame(rows)


def power():
    rng = np.random.default_rng(boot.SEED)
    out = []
    for n, x in {"A2 减 B+ 日收益": V["A2"] - V["B+"], "A2 减 A2用QQQ": V["A2"] - V["A2用QQQ"], "B+ 超额收益（夏普>0）": pd.Series(ex(V["B+"])), "A2 超额收益（夏普>0）": pd.Series(ex(V["A2"])), "七成A2 超额收益（夏普>0）": pd.Series(ex(V["七成A2"])), "A2 减一直拿 QQQ": V["A2"] - V["一直拿 QQQ"], "A2 减一直拿 SPY": V["A2"] - V["一直拿 SPY"]}.items():
        for f in (1.0, .5):
            out.append(line(n, "实测成本（本轮日收益）", x, f, rng))
    t = pd.DataFrame(out)
    # 收益胜率是另一回事：随便挑一年，A2 赚得比 B+ 多的比例
    for a, b in (("A2", "B+"), ("A2", "一直拿 QQQ"), ("B+", "一直拿 QQQ")):
        for d in (20, 60, 126, 252, 504):
            w = np.log1p(V[a]).rolling(d).sum() - np.log1p(V[b]).rolling(d).sum()
            t.loc[t.比什么 == f"{a} 减 {b} 日收益", f"{d}天里{a}赚得多的比例（胜率）"] = (w.dropna() > 0).mean()
    return t


if __name__ == "__main__":
    X = boot.save(exec_tests(), "tests_exec")
    print(X.round(4).to_string())
    print(boot.save(all22(X), "tests_all22").round(4).to_string())
    print(boot.save(dsr(), "dsr_sensitivity").pivot_table(index=["版本", "假设"], columns="试过几次", values="DSR").round(3).to_string())
    print(boot.save(power(), "power").iloc[:, [0, 2, 11, 16, 17, *range(-8, 0)]].round(3).to_string())
