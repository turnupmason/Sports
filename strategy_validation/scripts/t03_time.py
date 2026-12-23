"""测试03：交易时间。整体平移、随机偏移、30 个时刻单独跑、30 选 6 全部穷举、不同份数。所有组合共用一份本金：各份方向取平均后只下一份仓位。"""
from itertools import combinations

import numba as nb
import numpy as np
import pandas as pd

import engine as E
from common import SETS, quick

rng = np.random.default_rng(E.SEED + 3)
Q = [.01, .05, .1, .25, .5, .75, .9, .95, .99]


@nb.njit(parallel=True, cache=True)
def grade(u, combos, fit, base, rf):
    """每个组合的年化、回撤、夏普。u[天,时刻] 是 1 倍名义的日内净收益。"""
    n, k = u.shape[0], combos.shape[1]
    out = np.empty((len(combos), 3))
    for i in nb.prange(len(combos)):
        e, top, dd, s, s2 = 1.0, 1.0, 0.0, 0.0, 0.0
        for d in range(n):
            x = 0.0
            for j in range(k):
                x += u[d, combos[i, j]]
            r = fit[d] * x / k + base[d]
            e *= 1 + r
            top = max(top, e)
            dd = max(dd, 1 - e / top)
            z = r - rf[d]
            s += z
            s2 += z * z
        m = s / n
        out[i] = (e ** (252 / n) - 1, dd, m / np.sqrt(s2 / n - m * m) * np.sqrt(252))
    return out


def summary(x, now):
    t = pd.DataFrame(x, columns=["年化", "最大回撤", "夏普"])
    return {"组合数": len(t), "分位": {c: dict(zip([f"P{int(q * 100)}" for q in Q], t[c].quantile(Q).round(4))) for c in t}, "赚钱比例": (t.年化 > 0).mean(), "年化>10%": (t.年化 > .1).mean(), "年化>15%": (t.年化 > .15).mean(), "年化>20%": (t.年化 > .2).mean(), "回撤<15%": (t.最大回撤 < .15).mean(), "回撤<20%": (t.最大回撤 < .2).mean(), "回撤<25%": (t.最大回撤 < .25).mean(),
            "现在这 6 份的百分位": {"年化": (t.年化 < now[0]).mean(), "夏普": (t.夏普 < now[2]).mean(), "回撤（越高越好）": (t.最大回撤 > now[1]).mean()}}


def matrix_leg(mk, full, at, fill, day0):
    """at、fill：每天各不相同的看盘分钟和成交分钟。"""
    n = np.arange(mk.n)[:, None]
    order = np.argsort(at, 1)
    at, fill = np.take_along_axis(at, order, 1), np.take_along_axis(fill, order, 1)
    fill = np.maximum.accumulate(np.clip(np.maximum(fill, at + 1), 1, 389), 1)
    return E.legpnl(full[n, at], mk.o[n, fill], mk.o[:, 389], mk.o0)


if __name__ == "__main__":
    b = E.Book()
    V, legs = E.versions(b)
    mk, k = b.mk, b.ok
    rf = b.rf[k].to_numpy()
    _, T = b.run(V["B"][0], V["B"][1], table=True)
    fit = T["日内倍数"].to_numpy()
    U = np.column_stack([legs[p][0] - legs[p][1] * 1e-4 - legs[p][2] * 3e-5 for p in range(30)])[k]
    r = b.run(*V["B"][:2])
    base = r.to_numpy() - fit * U[:, list(E.SIX)].mean(1)
    # 一、30 个时刻单独
    alone = {}
    for p in range(30):
        x = b.run(legs[p], V["B"][1])
        z = pd.Series(fit * U[:, p], mk.days[k])
        alone[p] = {"看盘时刻": f"第一次 {10 + p // 60}:{p % 60:02d}，之后每半小时"} | quick(x, b.rf) | {"只做日内·年化": quick(z)["年化"], "只做日内·夏普": quick(z)["夏普"], "只做日内·回撤": quick(z)["最大回撤"], "2016–2021 日内夏普": quick(z[:"2021"])["夏普"], "2022 起日内夏普": quick(z["2022":])["夏普"], "现在用的": p in E.SIX}
    alone = pd.DataFrame(alone).T
    E.save(alone, "time_sensitivity", "each_of_30")
    print(alone.to_string())
    # 二、穷举 30 选 6
    now = grade(U, np.array([E.SIX]), fit, base, rf)[0]
    exact = quick(r, b.rf)
    combos = np.array(list(combinations(range(30), 6)), np.int64)
    G = grade(U, combos, fit, base, rf)
    E.save(pd.DataFrame(np.c_[combos, G], columns=[f"时刻{i}" for i in range(1, 7)] + ["年化", "最大回撤", "夏普"]).astype("float32"), "time_sensitivity", "all_593775")
    s = summary(G, now)
    s["线性近似误差（年化）"] = now[0] - exact["年化"]
    # 三、不同份数
    rows = {}
    for n in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30):
        c = np.array(list(combinations(range(30), n))) if n in (1, 2, 3, 30) else np.array([rng.choice(30, n, False) for _ in range(10000)])
        g = grade(U, c.astype(np.int64), fit, base, rf)
        rows[n] = {"组合数": len(c), "年化中位": np.median(g[:, 0]), "年化P5": np.quantile(g[:, 0], .05), "年化P95": np.quantile(g[:, 0], .95), "回撤中位": np.median(g[:, 1]), "回撤P95": np.quantile(g[:, 1], .95), "夏普中位": np.median(g[:, 2]), "夏普P5": np.quantile(g[:, 2], .05)}
    rows = pd.DataFrame(rows).T
    E.save(rows, "time_sensitivity", "by_count")
    print(rows.round(4).to_string())
    E.save(s, "time_sensitivity", "exhaustive_summary")
    print(s)
    # 四、整体平移
    out = []
    for ver in ("A", "B", "C"):
        for d in (-15, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 15):
            leg = E.mean_leg([E.phase_leg(mk, p, start=29 + d, stop=min(384 + d, 387)) for p in SETS[ver]])
            out.append({"版本": ver, "平移分钟": d} | quick(b.run(leg, V[ver][1]), b.rf))
    keep = b.sw, b.p_in
    for d in (-60, -30, -15, -10, -5, -3, -1, 0, 1, 3, 5):
        b.sw, b.p_in = E.Swing(mk, 380 + d), mk.o[:, 381 + d]
        out.append({"版本": "B，只移波段", "平移分钟": d} | quick(b.run(V["B"][0], b.sw.vote()), b.rf))
    b.sw, b.p_in = keep
    out = pd.DataFrame(out)
    E.save(out, "time_sensitivity", "shift")
    print(out.round(4).to_string())
    # 五、随机偏移和随机延迟
    full = mk.state(np.arange(390)).astype(np.float64)
    sims = []
    for ver, runs in (("A", 1000), ("B", 1000), ("C", 150)):
        for kind in ("每个时刻各自随机 ±5 分钟", "每天整体随机 ±15 分钟", "每单随机晚 0–5 分钟成交"):
            for i in range(runs):
                parts = []
                shift_day = rng.integers(-15, 16, (mk.n, 1))
                for p in SETS[ver]:
                    at = np.broadcast_to(E.looks(p), (mk.n, len(E.looks(p))))
                    late = np.zeros(at.shape, int)
                    if kind.startswith("每个"):
                        at = np.clip(at + rng.integers(-5, 6, at.shape), 5, 387)
                    elif kind.startswith("每天"):
                        at = np.clip(at + shift_day, 5, 387)
                    else:
                        late = rng.integers(0, 6, at.shape)
                    parts.append(matrix_leg(mk, full, at, at + 1 + late, None))
                sims.append({"版本": ver, "方式": kind} | quick(b.run(E.mean_leg(parts), V[ver][1]), b.rf))
        print(ver, "完成", flush=True)
    sims = pd.DataFrame(sims)
    E.save(sims, "time_sensitivity", "random_offsets")
    print(sims.groupby(["版本", "方式"])[["年化", "夏普", "最大回撤"]].describe(percentiles=[.05, .5, .95]).round(4).to_string())
