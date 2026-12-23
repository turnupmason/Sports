"""测试09：延迟和执行故障。日内按 5 分钟一格重放：目标仓位（六份平均）和实际仓位分开记，故障只影响实际仓位，下一格再补（机器人就是这么做的）。"""
from multiprocessing import Pool

import numba as nb
import numpy as np
import pandas as pd

import engine as E
from common import quick

AT = np.arange(29, 385, 5)
RUNS = 1000


@nb.njit(cache=True)
def play(tar, px, o0, nxt, miss, part, dup, stale, retry, off0, off1, flat_miss, seed):
    """返回 1 倍名义的 毛利、成交额、卖出额、最大绝对仓位。px 多一列是收盘前平仓价；nxt 次日开盘。"""
    np.random.seed(seed)
    n, k = tar.shape
    g, t, s, big = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        p, last, seen = 0.0, 0.0, 0.0
        for j in range(k + 1):
            end = j == k
            out = off0[i] <= j < off1[i]
            want = 0.0 if end else tar[i, j]
            if not end and stale > 0 and np.random.random() < stale:
                want = seen
            seen = want
            if out or want == p or (not retry and want == last and not end):
                continue
            last = want
            if np.random.random() < (flat_miss if end else miss):
                continue
            d = (want - p) * (part if not end else 1.0)
            if dup > 0 and not end and np.random.random() < dup:
                d *= 2
            g[i] -= d * px[i, j]
            t[i] += abs(d) * px[i, j]
            s[i] += max(-d, 0) * px[i, j]
            p += d
            big[i] = max(big[i], abs(p))
        if p != 0:  # 收盘没平掉：扛到第二天开盘
            g[i] += p * nxt[i]
            t[i] += abs(p) * nxt[i]
            s[i] += max(p, 0) * nxt[i]
        g[i] /= o0[i]; t[i] /= o0[i]; s[i] /= o0[i]
    return g, t, s, big


def setup():
    global b, tar, px, nxt, none, V
    b = E.Book()
    V, _ = E.versions(b)
    tar = np.zeros((b.mk.n, len(AT)))
    for p in E.SIX:
        a = E.looks(p)
        s, j = b.mk.state(a), np.searchsorted(a, AT, side="right") - 1
        tar += np.where(j >= 0, s[:, np.maximum(j, 0)], 0) / 6
    px = np.c_[b.mk.o[:, AT + 1], b.mk.o[:, 389]]
    nxt = np.r_[b.mk.o0[1:], b.mk.close[-1]]
    none = np.full(b.mk.n, 999)


def one(a):
    name, seed, k = a
    rng = np.random.default_rng(seed)
    q = dict(miss=0.0, part=1.0, dup=0.0, stale=0.0, retry=True, flat_miss=0.0) | {x: y for x, y in k.items() if x not in ("cut", "dayoff", "swing", "keep")}
    off0, off1 = none.copy(), none.copy()
    t = tar
    if "cut" in k:  # 每年 12 次断线，持续几格
        hit = rng.choice(b.mk.n, 12 * 11, False)
        off0[hit] = rng.integers(0, len(AT), len(hit))
        off1[hit] = off0[hit] + k["cut"]
    w = V["B"][1].copy()
    if "dayoff" in k:  # 每年 5 天整天没开机：波段也不调
        hit = np.sort(rng.choice(b.mk.n - 1, 55, False)) + 1
        off0[hit], off1[hit] = 0, 998
        for h in hit:
            w[h] = w[h - 1]
    if "swing" in k:
        for h in np.flatnonzero(rng.random(len(w)) < k["swing"]):
            w[h] = w[max(h - 1, 0)]
    g, tt, s, big = play(t, px, b.mk.o0, nxt, q["miss"], q["part"], q["dup"], q["stale"], q["retry"], off0, off1, q["flat_miss"], seed)
    r = b.run((g, tt, s), w)
    return {"故障": name} | quick(r, b.rf) | {"最大日内仓位（满仓=1）": big.max()}


if __name__ == "__main__":
    setup()
    leg, w, _ = V["B"]
    rows = []
    for v in ("A", "B", "C"):
        for d in (0, 1, 2, 3, 5, 10, 15, 30):
            ph = {"A": (0,), "B": E.SIX, "C": range(30)}[v]
            l = E.mean_leg([E.phase_leg(b.mk, p, delay=d) for p in ph])
            rows.append({"版本": v, "每单晚几分钟": d, "说明": "基准" if d == 0 else "再晚一根 30 分钟线" if d == 30 else ""} | quick(b.run(l, V[v][1]), b.rf))
    t = pd.DataFrame(rows)
    E.save(t, "execution_failure", "minute_delay")
    print(t.pivot(index="每单晚几分钟", columns="版本", values=["年化", "夏普", "最大回撤"]).round(4).to_string())
    one(("热身", 1, {}))
    jobs = {"没有故障": {}} | {f"{int(p * 100)}% 的单没下成，5 分钟后补": {"miss": p} for p in (.01, .02, .05, .1, .2)} | {f"{int(p * 100)}% 的单没下成，不补（等下次信号变化）": {"miss": p, "retry": False} for p in (.05, .2)}
    jobs |= {f"每单只成交 {int(p * 100)}%，5 分钟后补": {"part": p} for p in (.25, .5, .75, .9)} | {f"每年 12 次断线 {m} 分钟": {"cut": m // 5} for m in (5, 30, 60)} | {"每年随机 5 天整天没开机": {"dayoff": 1}}
    jobs |= {"1% 的单重复下了两次": {"dup": .01}, "5% 的单重复下了两次": {"dup": .05}, "5% 的行情没更新，用上次判断": {"stale": .05}, "20% 的行情没更新，用上次判断": {"stale": .2}, "1% 的收盘平仓没成，扛过夜": {"flat_miss": .01}, "5% 的收盘平仓没成，扛过夜": {"flat_miss": .05}, "5% 的波段调仓没成": {"swing": .05}, "20% 的波段调仓没成": {"swing": .2}}
    jobs |= {"一起来：5% 漏单、每年 12 次断线 1 小时、1% 重复、2% 平仓失败、5% 波段没调": {"miss": .05, "cut": 12, "dup": .01, "flat_miss": .02, "swing": .05, "stale": .05}}
    with Pool(3, setup) as pool:
        todo = [(n, E.SEED + 1000 * i + r, k) for i, (n, k) in enumerate(jobs.items()) for r in range(1 if n == "没有故障" or set(k) == {"part"} else RUNS)]
        T = pd.DataFrame(pool.map(one, todo, chunksize=100))
    s = T.groupby("故障", sort=False).agg(次数=("年化", "size"), 年化P5=("年化", lambda x: x.quantile(.05)), 年化中位=("年化", "median"), 年化P95=("年化", lambda x: x.quantile(.95)), 夏普中位=("夏普", "median"), 回撤中位=("最大回撤", "median"), 回撤P95=("最大回撤", lambda x: x.quantile(.95)), 最大日内仓位=("最大日内仓位（满仓=1）", "max"))
    s["年化少了"] = s.年化中位.iloc[0] - s.年化中位
    E.save(s, "execution_failure", "failures")
    print(s.round(4).to_string())
    # 只有几份在跑：其余份的钱空着
    from itertools import combinations
    L = {p: E.phase_leg(b.mk, p) for p in E.SIX}
    rows = []
    for k_ in range(1, 7):
        for c in combinations(E.SIX, k_):
            l = tuple(x * k_ / 6 for x in E.mean_leg([L[p] for p in c]))
            rows.append({"还在跑几份": k_, "哪几份": str(c)} | quick(b.run(l, w), b.rf))
    x = pd.DataFrame(rows)
    E.save(x, "execution_failure", "partial_tranches")
    print(x.groupby("还在跑几份")[["年化", "夏普", "最大回撤"]].agg(["min", "median", "max"]).round(4).to_string())
