"""测试05：蒙特卡洛，每种情景 10 万条路径、最长 10 年。抽的是整个账户的每日收益，各份之间的同步关系原样保留。
所有概率都只是“假如未来像这段历史（或按情景变差）”的条件估计。"""
import sys

import numba as nb
import numpy as np
import pandas as pd

import engine as E
from common import quick

YEARS = E.CFG["mc"]["years"]
STOPS = np.array([y * 252 for y in YEARS])
PATHS = E.CFG["mc"]["paths"]
Q = [.01, .05, .1, .25, .5, .75, .9, .95, .99]


@nb.njit(parallel=True, cache=True)
def sim(r, paths, stops, block, mode, reg, nxt_ptr, nxt_ix, bad, p_bad, se, seed):
    """mode 0 定长区块，1 平稳自助（区块长随机），2 按市场状态接着抽，3 坏时段多抽。se>0：每条路径的平均收益再随机偏一点（不知道真实均值）。
    返回 [路径, 期限, (期末倍数, 最大回撤, 最长连亏天数, 最长水下天数, 最差 21 天, 最差 252 天)]。"""
    n, H = len(r), stops[-1]
    out = np.empty((paths, len(stops), 6), np.float32)
    for p in nb.prange(paths):
        np.random.seed(seed + p)
        lift = np.random.normal() * se if se > 0 else 0.0
        e, top, dd = 1.0, 1.0, 0.0
        lose = bestlose = under = longest = 0
        wm, wy, em, ey = 1.0, 9.0, 1.0, 1.0
        left, i, h = 0, 0, 0
        for t in range(H):
            if left == 0:
                if mode == 2 and t > 0:
                    s = reg[(i + 1) % n]
                    i = nxt_ix[nxt_ptr[s] + np.random.randint(0, nxt_ptr[s + 1] - nxt_ptr[s])]
                elif mode == 3 and np.random.random() < p_bad:
                    i = bad[np.random.randint(0, len(bad))]
                else:
                    i = np.random.randint(0, n)
                left = block if mode != 1 else 1 + int(np.log(1 - np.random.random()) / np.log(1 - 1 / block))
            else:
                i = (i + 1) % n
            left -= 1
            x = r[i] + lift
            e *= 1 + x
            if e > top:
                top, under = e, 0
            else:
                under += 1
                longest = max(longest, under)
            dd = max(dd, 1 - e / top)
            lose = lose + 1 if x < 0 else 0
            bestlose = max(bestlose, lose)
            if t % 21 == 20:
                wm = min(wm, e / em)
                em = e
            if t % 252 == 251:
                wy = min(wy, e / ey)
                ey = e
            if t + 1 == stops[h]:
                o = out[p, h]
                o[0], o[1], o[2], o[3], o[4], o[5] = e, dd, bestlose, longest, wm - 1, wy - 1
                h += 1
    return out


@nb.njit(parallel=True, cache=True)
def fan(r, paths, H, block, seed, step):
    out = np.empty((paths, H // step + 1), np.float32)
    n = len(r)
    for p in nb.prange(paths):
        np.random.seed(seed + p)
        e, i, left = 1.0, 0, 0
        out[p, 0] = 1
        for t in range(H):
            if left == 0:
                i, left = np.random.randint(0, n), block
            else:
                i = (i + 1) % n
            left -= 1
            e *= 1 + r[i]
            if (t + 1) % step == 0:
                out[p, (t + 1) // step] = e
    return out


def table(o, money=1e4):
    rows = {}
    for h, y in enumerate(YEARS):
        x = o[:, h].astype(float)
        d = {"期末资金": x[:, 0] * money, "年化": x[:, 0] ** (1 / y) - 1, "最大回撤": x[:, 1], "最长连亏天数": x[:, 2], "最长没新高月数": x[:, 3] / 21, "最差单月": x[:, 4], "最差一年": x[:, 5]}
        rows[y] = {f"{a}·P{int(q * 100)}": v for a, z in d.items() for q, v in zip(Q, np.quantile(z, Q))}
        rows[y] |= {"期末亏本概率": (x[:, 0] < 1).mean(), "亏掉80%以上概率": (x[:, 0] < .2).mean()} | {f"回撤超{int(l * 100)}%概率": (x[:, 1] > l).mean() for l in (.1, .15, .2, .25, .3, .4, .5)}
    return rows


if __name__ == "__main__":
    b = E.Book()
    V, _ = E.versions(b)
    none = np.zeros(1, np.int64)
    res, tag = [], []

    def go(r, name, ver, block=21, mode=0, se=0.0, money=1e4, **k):
        r = np.asarray(r, float)
        v = pd.Series(r).rolling(20).std().bfill().to_numpy()
        reg = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
        ix = np.argsort(reg, kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(reg, minlength=3))]
        fwd = pd.Series(r).rolling(block).sum().shift(-block + 1)
        bad = np.flatnonzero((fwd <= fwd.quantile(.25)).to_numpy())
        o = sim(r, PATHS, STOPS, block, mode, reg.astype(np.int64), ptr.astype(np.int64), ix.astype(np.int64), bad, .3, se, E.SEED)
        for y, d in table(o, money).items():
            res.append(d)
            tag.append({"版本": ver, "情景": name, "年数": y, "本金": money})
        return o

    for ver, (leg, w, o) in V.items():
        r = b.run(leg, w, **o)
        x, m = r.to_numpy(), r.mean()
        se = x.std() / len(x) ** .5
        base = go(x, "基准：21 天区块", ver)
        if ver == "B":
            np.save(E.CKPT / "mc_base_B.npy", base)
            f = fan(x, 20000, 2520, 21, E.SEED, 21)
            pd.DataFrame(np.quantile(f, [.01, .05, .25, .5, .75, .95, .99], axis=0).T, columns=["P1", "P5", "P25", "P50", "P75", "P95", "P99"]).to_csv(E.RES / "monte_carlo/fan_B.csv")
            pd.DataFrame(f[:60].T).to_csv(E.RES / "monte_carlo/sample_paths_B.csv")
        go(x, "5 天区块", ver, 5)
        go(x, "63 天区块", ver, 63)
        go(x, "平稳自助（平均 21 天）", ver, 21, 1)
        go(x, "按波动状态接着抽", ver, 21, 2)
        go(x, "坏时段扎堆：三成区块只从最差四分之一里抽", ver, 21, 3)
        for d in (.1, .2, .3, .4, .5):
            go(x - m * d, f"平均收益少 {int(d * 100)}%", ver)
        go(x, "不知道真实均值（按标准误随机）", ver, se=se)
        go(x - m * .5, "收益减半，且不知道真实均值", ver, se=se)
        cut = np.quantile(x, .01)
        go(np.where(x <= cut, x * 2, x), "最惨的 1% 日子亏损翻倍", ver)
        go(m + 1.5 * (x - m), "波动放大 1.5 倍", ver)
        go(m + 2 * (x - m), "波动放大 2 倍", ver)
        go(b.run(leg, w, bp=2, **o), "成交成本翻倍", ver)
        go(m * .5 + 1.5 * (np.where(x <= cut, x * 1.5, x) - m), "几样一起坏：收益减半、波动 1.5 倍、大跌再放大 1.5 倍", ver, 21, 3)
        print(ver, "完成", flush=True)
    for money in E.CFG["mc"]["capitals"]:
        leg, w, o = V["B"]
        go(b.run(leg, w, money=money, integer=True), "基准：21 天区块，整股", "B", money=float(money))
        leg, w, o = V["B+"]
        go(b.run(leg, w, money=money, integer=True, **o), "基准：21 天区块，整股", "B+", money=float(money))
    # 单笔交易打乱（辅助）
    t = pd.read_csv(E.RES / "baseline/trades_B.csv", index_col=0)
    x = t.占净值.to_numpy()
    per = round(len(x) / 10.87)
    rng = np.random.default_rng(E.SEED)
    fin = []
    for _ in range(5000):
        e = np.cumprod(1 + rng.permutation(x))
        fin.append((e[-1], (1 - e / np.maximum.accumulate(e)).max()))
    fin = np.array(fin)
    E.save({"每年笔数": per, "打乱 5000 次最大回撤": dict(zip(["P5", "P50", "P95"], np.quantile(fin[:, 1], [.05, .5, .95]))), "说明": "单笔打乱会拆散同一天的相关性，回撤偏小，只作辅助"}, "monte_carlo", "trade_shuffle")
    T = pd.concat([pd.DataFrame(tag), pd.DataFrame(res)], axis=1)
    E.save(T, "monte_carlo", "all_scenarios")
    s = T[(T.版本 == "B") & (T.年数.isin([1, 5, 10]))][["情景", "年数", "本金", "年化·P5", "年化·P50", "年化·P95", "最大回撤·P50", "最大回撤·P95", "期末亏本概率", "回撤超20%概率", "回撤超30%概率"]]
    print(s.round(3).to_string())
