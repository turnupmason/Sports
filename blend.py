"""指标的所有搭配。分钟级：任意两个、任意三个指标同向才进场（每个都可以反着用），规则和成本同 sweep.py。
再测“自动挑选”：每年年初按以前的成绩从 sweep.py 的全部规则里挑最好的一批，拿到年底，全程只用当时看得到的数据。
python blend.py QQQ 15 [3]     某个品种某个周期的两两（写 3 则三三）搭配：用 2016–2021 排名，看前 100 名 2022 年以后怎样
python blend.py --walk         自动挑选"""
import itertools
import sys

import numpy as np
import pandas as pd
from numba import njit, prange

import day
import sweep

COST = 0.5e-4


@njit(parallel=True, fastmath=True)
def pairs(S, step, b, cut, three, combos):
    """S：[规则, 根数] 的 -1/0/1。返回每个搭配在 cut 之前、之后的 (日均, 日标准差)。"""
    n = S.shape[1] // b
    out = np.zeros((len(combos), 4))
    for z in prange(len(combos)):
        i, j, k, p, q = combos[z, 0], combos[z, 1], combos[z, 2], combos[z, 3], combos[z, 4]
        s1 = s2 = 0.0
        for d in range(n):
            if d == cut:
                out[z, 0], out[z, 1] = s1 / cut, np.sqrt(max(s2 / cut - (s1 / cut) ** 2, 0))
                s1 = s2 = 0.0
            held, x = 0, 0.0
            for t in range(b - 1):
                a = S[i, d * b + t]
                w = a if a != 0 and S[j, d * b + t] * p == a and (not three or S[k, d * b + t] * q == a) else 0
                if w != held:
                    x -= abs(w - held) * COST
                    held = w
                x += held * step[d * b + t + 1]
            x -= abs(held) * COST
            s1 += x
            s2 += x * x
        r = n - cut
        out[z, 2], out[z, 3] = s1 / r, np.sqrt(max(s2 / r - (s1 / r) ** 2, 0))
    return out


def both(name, k, three):
    d = day.Day(name, "2016-01-04", "2027-01-01")
    n, b = len(d.c), 390 // k
    cut = lambda x: x.reshape(n, b, k)
    o, h, l, c, v = (pd.Series(x.ravel()) for x in (cut(d.o)[:, :, 0], cut(d.h).max(2), cut(d.l).min(2), cut(d.c)[:, :, -1], cut(d.v).sum(2)))
    s = sweep.indicators(o, h, l, c, v)
    O, C = o.to_numpy().reshape(n, b), c.to_numpy().reshape(n, b)
    step = (np.c_[O[:, 1:], C[:, -1]] / O - 1).ravel()
    names = list(s)
    S = np.array([np.sign(s[x]) for x in names], np.int8)
    if three:  # 三三搭配太多，先去掉彼此几乎一样的
        keep = []
        r = np.corrcoef(S.astype(np.float32))
        for i in range(len(names)):
            if all(abs(r[i, j]) < .7 for j in keep):
                keep.append(i)
        names, S = [names[i] for i in keep], S[keep]
    old = int((d.days < sweep.SEALED).sum())
    m, sides = range(len(names)), list(itertools.product((1, -1), repeat=2 if three else 1))
    meta = np.array([(*x, *([] if three else [0]), *(q if three else (*q, 1))) for x in itertools.combinations(m, 3 if three else 2) for q in sides])
    r = pairs(S, step, b, old, three, meta)
    r2 = pairs((-S).astype(np.int8), step, b, old, three, meta)  # 整体反着做
    t = np.vstack([r, r2])
    tag = [(tuple(x), g) for g in (1, -1) for x in meta]
    a = np.where(t[:, 1] > 0, t[:, 0] / np.maximum(t[:, 1], 1e-12), 0) * 252 ** .5
    z = np.where(t[:, 3] > 0, t[:, 2] / np.maximum(t[:, 3], 1e-12), 0) * 252 ** .5
    best = np.argsort(-a)[:100]
    label = lambda q: f"{'反 ' if tag[q][1] < 0 else ''}{names[tag[q][0][0]]} ＋ {'反' if tag[q][0][3] < 0 else ''}{names[tag[q][0][1]]}" + (f" ＋ {'反' if tag[q][0][4] < 0 else ''}{names[tag[q][0][2]]}" if three else "")
    print(f"{name} {k}分 {'三三' if three else '两两'}：{len(names)} 个指标，{len(a)} 种搭配。前后夏普相关 {np.corrcoef(a, z)[0, 1]:.2f}；前 100 名 2016–2021 平均夏普 {a[best].mean():.2f}，2022 年以后 {z[best].mean():.2f}（赚钱的 {(z[best] > 0).mean():.0%}）；全部平均 {z.mean():.2f}")
    for q in best[:3]:
        print(f"   {label(q)}：{a[q]:.2f} → {z[q]:.2f}")


def walk():
    """每年年初在各自的池子里按以往 t 挑前 20，要求彼此相关低于 0.7，等波动率合起来。"""
    for title, files in {"QQQ 分钟级": ["QQQ_5", "QQQ_15", "QQQ_30"], "SPY 分钟级": ["SPY_5", "SPY_15", "SPY_30"], "四个指数分钟级": [f"{a}_{k}" for a in ("QQQ", "SPY", "IWM", "DIA") for k in (5, 15, 30)], "27 只基金日线（扣掉大盘）": [f"{a}_1d" for a in sweep.DAILY[:-2]]}.items():
        pool = []
        for f in files:
            x = pd.read_parquet(sweep.FOLDER / f"{f}.parquet")
            if "一直拿着" in x:
                hold = x.pop("一直拿着")
                past = hold.index < sweep.SEALED
                beta = x[past].sub(x[past].mean()).mul(hold[past] - hold[past].mean(), axis=0).mean() / hold[past].var()
                x = x - np.outer(hold, beta)
            pool.append(x.add_prefix(f + " "))
        x = pd.concat(pool, axis=1, sort=True).fillna(0)
        x = x.loc[:, x.std() > 0]
        out = []
        for y in range(2019, 2027):
            old, new = x[x.index.year < y], x[x.index.year == y]
            order = (old.mean() / old.std()).sort_values(ascending=False).index[:400]
            r, take = np.corrcoef(old[order].T), []
            for i in range(len(order)):
                if all(r[i, j] < .7 for j in take):
                    take.append(i)
                if len(take) == 20:
                    break
            pick = order[take]
            out.append((new[pick] / old[pick].std()).mean(axis=1))
        z = pd.concat(out)
        s = lambda q: q.mean() / q.std() * 252 ** .5
        print(f"{title}：{x.shape[1]} 条里每年挑 20，2019–2026 夏普 {s(z):.2f}（t {s(z) * (len(z) / 252) ** .5:.1f}），每年 {z.groupby(z.index.year).apply(s).astype(float).round(1).to_dict()}")


if __name__ == "__main__":
    if "--walk" in sys.argv:
        walk()
    else:
        both(sys.argv[1], int(sys.argv[2]), len(sys.argv) > 3)
