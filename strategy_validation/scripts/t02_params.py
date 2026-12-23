"""测试02：参数敏感性。单个、两个、全部一起扰动，局部和全局分层抽样，67 组逐个跑。"""
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

import engine as E
from common import quick

BASE = {"噪音回看天数": 14, "噪音区宽度": 1.0, "看盘间隔分钟": 30, "首次看盘分钟": 29, "最后看盘分钟": 384, "目标日波动": .02, "波动回看天数": 14, "日内最大倍数": 2.0, "合计上限倍数": 1.9,
        "波段倍数": 1.5, "RSI天数": 2, "RSI门槛": 10.0, "RSI离场均线": 5, "连跌天数": 3, "MACD快线": 12, "MACD慢线": 26, "长均线": 50, "调仓门槛": .1}
INT = {"噪音回看天数": 2, "看盘间隔分钟": 6, "首次看盘分钟": 5, "最后看盘分钟": 60, "波动回看天数": 3, "RSI天数": 2, "RSI离场均线": 2, "连跌天数": 2, "MACD快线": 2, "MACD慢线": 4, "长均线": 5}
WIDE = {"噪音回看天数": (5, 40), "噪音区宽度": (.4, 2), "看盘间隔分钟": (6, 60), "首次看盘分钟": (10, 120), "最后看盘分钟": (240, 384), "目标日波动": (.008, .04), "波动回看天数": (5, 60), "日内最大倍数": (1, 3), "合计上限倍数": (1, 2.5), "波段倍数": (.5, 2),
        "RSI天数": (2, 6), "RSI门槛": (3, 30), "RSI离场均线": (2, 15), "连跌天数": (2, 5), "MACD快线": (5, 20), "MACD慢线": (21, 60), "长均线": (20, 200), "调仓门槛": (0, .2)}
B_ = None


def book():
    global B_
    if B_ is None:
        B_ = E.Book()
    return B_


def legal(p):
    p = dict(p)
    for k, lo in INT.items():
        p[k] = max(int(round(p[k])), lo)
    p["最后看盘分钟"] = min(p["最后看盘分钟"], 384)
    p["MACD慢线"] = max(p["MACD慢线"], p["MACD快线"] + 1)
    p["RSI门槛"] = min(p["RSI门槛"], 95)
    return p


def evaluate(p, tranches=6, series=False, near=False):
    b, p = book(), legal(p)
    n = min(tranches, p["看盘间隔分钟"])
    off = sorted({int(p["看盘间隔分钟"] * i / n) for i in range(n)})
    leg = E.mean_leg([E.phase_leg(b.mk, o, p["看盘间隔分钟"], p["首次看盘分钟"], p["最后看盘分钟"], look=p["噪音回看天数"], wide=p["噪音区宽度"]) for o in off])
    w = b.sw.near() if near else b.sw.vote((p["RSI天数"], p["RSI门槛"], p["RSI离场均线"]), (p["连跌天数"], 0), (p["MACD快线"], p["MACD慢线"]), p["长均线"])
    r = b.run(leg, w, swing=p["波段倍数"], cap=p["合计上限倍数"], risk=p["目标日波动"], vol=p["波动回看天数"], most=p["日内最大倍数"], band=p["调仓门槛"])
    if series:
        return r
    q = quick(r, b.rf)
    y = (1 + r).groupby(r.index.year).prod() - 1
    return q | {f"y{k}": v for k, v in y.items()}


def job(a):
    return evaluate(*a)


def lhs(n, ranges, seed):
    u = qmc.LatinHypercube(len(ranges), seed=seed).random(n)
    return [{k: lo + (hi - lo) * x for (k, (lo, hi)), x in zip(ranges.items(), row)} for row in u]


if __name__ == "__main__":
    import sys
    part = sys.argv[1]
    v0 = evaluate(BASE)
    with Pool(4 if part != "small" else 2) as pool:
        if part == "small":
            rows, jobs, tag = [], [], []
            for ver, tr, near in (("A", 1, False), ("B", 6, False), ("C", 30, True)):
                for k in BASE:
                    if near and k in ("RSI天数", "RSI门槛", "RSI离场均线", "连跌天数", "MACD快线", "MACD慢线", "长均线"):
                        continue
                    for d in (-.5, -.3, -.25, -.2, -.15, -.1, -.05, -.01, 0, .01, .05, .1, .15, .2, .25, .3, .5):
                        p = legal(BASE | {k: BASE[k] * (1 + d)})
                        jobs.append((p, tr, False, near))
                        tag.append({"版本": ver, "参数": k, "扰动": d, "实际值": p[k], "取整后没变": d != 0 and p[k] == legal(BASE)[k]})
            t = pd.DataFrame([a | b for a, b in zip(tag, pool.map(job, jobs, chunksize=8))])
            E.save(t, "parameter_sensitivity", "single")
            s = t[~t.取整后没变 & (t.扰动 != 0)].groupby(["版本", "参数"]).agg(年化最低=("年化", "min"), 年化最高=("年化", "max"), 夏普最低=("夏普", "min"), 夏普最高=("夏普", "max"), 回撤最大=("最大回撤", "max"))
            base = t[t.扰动 == 0].groupby("版本").年化.first()
            s["年化变动幅度"] = s.年化最高 - s.年化最低
            s["最差时保留比例"] = s.年化最低 / base.reindex(s.index.get_level_values(0)).to_numpy()
            E.save(s.sort_values(["版本", "年化变动幅度"], ascending=[True, False]), "parameter_sensitivity", "ranking")
            print(s.loc["B"].sort_values("年化变动幅度", ascending=False).round(3).to_string())
            steps, out = (.5, .7, .85, 1, 1.15, 1.3, 1.5), []
            for a, c in (("噪音区宽度", "噪音回看天数"), ("噪音区宽度", "目标日波动"), ("RSI门槛", "RSI离场均线"), ("MACD快线", "MACD慢线"), ("长均线", "波段倍数"), ("看盘间隔分钟", "首次看盘分钟"), ("波段倍数", "合计上限倍数")):
                ps = [legal(BASE | {a: BASE[a] * x, c: BASE[c] * y}) for x, y in product(steps, steps)]
                for p, q in zip(ps, pool.map(job, [(p,) for p in ps], chunksize=8)):
                    out.append({"参数1": a, "参数2": c, "值1": p[a], "值2": p[c]} | q)
            E.save(pd.DataFrame(out), "parameter_sensitivity", "pairs")
        else:
            if part == "67":
                b, own = book(), book().sw.vote()
                zero = (np.zeros(b.mk.n),) * 3
                leg6 = E.mean_leg([E.phase_leg(b.mk, p) for p in E.SIX])
                rows = {}
                for k, (g, w) in b.sw.configs().items():
                    alone, joint = b.run(zero, w), b.run(leg6, w)
                    rows[k] = {"组": g} | {f"单独·{a}": v for a, v in quick(alone, b.rf).items()} | {f"配日内·{a}": v for a, v in quick(joint, b.rf).items()} | {f"y{y}": v for y, v in ((1 + joint).groupby(joint.index.year).prod() - 1).items()}
                t = pd.DataFrame(rows).T
                E.save(t, "parameter_sensitivity", "configs67")
                print(t.filter(like="配日内").astype(float).describe().round(3).to_string(), "\n单独赚钱", (t["单独·年化"] > 0).mean())
            else:
                n = E.CFG["random_params"]
                near = {k: (v * .5, v * 1.5) for k, v in BASE.items()} | {"最后看盘分钟": (300, 384), "RSI天数": (2, 3.49)}
                for name, ranges, m, tr, sd in (("local", near, n, 6, 1), ("global", WIDE, n, 6, 2)) if part == "B" else (("local_A", near, 4000, 1, 3), ("global_A", WIDE, 4000, 1, 4), ("local_C", near, 1200, 30, 5)):
                    ps = [legal(p) for p in lhs(m, ranges, E.SEED + sd)]
                    t = pd.DataFrame([p | q for p, q in zip(ps, pool.map(job, [(p, tr, False, tr == 30) for p in ps], chunksize=50))])
                    E.save(t, "parameter_sensitivity", f"random_{name}")
                    z = {"组数": len(t), "赚钱比例": (t.年化 > 0).mean(), "年化>10%": (t.年化 > .1).mean(), "年化>15%": (t.年化 > .15).mean(), "回撤<20%": (t.最大回撤 < .2).mean(), "现在年化": v0["年化"], "年化分位": t.年化.quantile([0, .01, .05, .25, .5, .75, .95, 1]).round(4).to_dict(), "夏普分位": t.夏普.quantile([.05, .5, .95]).round(3).to_dict(), "回撤分位": t.最大回撤.quantile([.05, .5, .95]).round(3).to_dict(), "现在的夏普超过多少组": (t.夏普 < v0["夏普"]).mean(), "中位保留比例": t.年化.median() / v0["年化"]}
                    corr = pd.DataFrame({k: {m_: spearmanr(t[k], t[m_])[0] for m_ in ("年化", "夏普", "最大回撤")} for k in BASE}).T
                    E.save(corr, "parameter_sensitivity", f"spearman_{name}")
                    y = [c for c in t if c.startswith("y20")]
                    top = pd.DataFrame({c: t.nlargest(max(len(t) // 50, 10), c)[list(BASE)].median() for c in y}).T
                    E.save(top, "parameter_sensitivity", f"yearly_best_{name}")
                    rk = t[y].rank()
                    z["相邻年份参数排名相关"] = {f"{a[1:]}→{b_[1:]}": round(rk[a].corr(rk[b_]), 2) for a, b_ in zip(y, y[1:])}
                    x = t[list(BASE)].rank(pct=True) - .5
                    inter = {f"{a}×{c}": round(float((x[a] * x[c]).corr(t.夏普)), 3) for i, a in enumerate(BASE) for c in list(BASE)[i + 1:]}
                    z["最强的两两相互影响"] = dict(sorted(inter.items(), key=lambda q: -abs(q[1]))[:5])
                    E.save(z, "parameter_sensitivity", f"summary_{name}")
                    print(name, z, "\n", corr.round(2).to_string())
