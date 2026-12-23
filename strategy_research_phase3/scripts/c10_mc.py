"""阶段九：蒙特卡洛，每格 10 万条。所有版本用同一套抽到的日期（同日同抽，相关性不破坏）。
这些是“如果以后像历史这样重排”的条件估计；收益打折、波动放大是人为压力，不是预测概率。"""
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import market as M  # noqa
from market import RAW, SEED  # noqa

nb.set_num_threads(3)
RUNS = 100_000


@nb.njit(parallel=True, cache=True)
def sim(r, days, runs, block, kind, seed, state, order, first, count, heavy):
    """kind 0 定长区块循环；1 平稳自助（区块长度随机，平均 block）；2 按高低波动状态接续：下一块从“前一天状态相同”的日子里抽；3 极端行情扎堆：以 heavy 里的日子（最差 5% 前后）开头的概率放大三倍。
    → 每条：终值、最大回撤、最长水下天数、最长连亏天数"""
    n = len(r)
    out = np.empty((runs, 4))
    for p in nb.prange(runs):
        np.random.seed(seed + p)
        e = peak = 1.0
        dd, under, most, lose, worst = 0.0, 0, 0, 0, 0
        i, left = 0, 0
        for t in range(days):
            if left <= 0:
                if kind == 2 and t:
                    s = state[i]
                    i = order[first[s] + np.random.randint(count[s])]
                elif kind == 3 and np.random.random() < .15:
                    i = heavy[np.random.randint(len(heavy))]
                else:
                    i = np.random.randint(n)
                left = block if kind != 1 else 1 + int(np.log(np.random.random()) / np.log(1 - 1 / block))
            x = r[i]
            e *= 1 + x
            if e >= peak:
                peak, under = e, 0
            else:
                under += 1
                most = max(most, under)
                dd = max(dd, 1 - e / peak)
            lose = lose + 1 if x < 0 else 0
            worst = max(worst, lose)
            i = i + 1 if i + 1 < n else 0
            left -= 1
        out[p, 0], out[p, 1], out[p, 2], out[p, 3] = e, dd, most, worst
    return out


def summary(o, days):
    y = days / 252
    c = o[:, 0] ** (1 / y) - 1
    q = lambda x, *k: np.quantile(x, k)
    a = dict(zip(("终值P5", "终值P25", "终值中位", "终值P75", "终值P95"), q(o[:, 0], .05, .25, .5, .75, .95) * 10000))
    a |= dict(zip(("年化P5", "年化P25", "年化中位", "年化P75", "年化P95"), q(c, .05, .25, .5, .75, .95)))
    a |= dict(zip(("回撤P50", "回撤P90", "回撤P95", "回撤P99"), q(o[:, 1], .5, .9, .95, .99)))
    a |= {"期末亏本": (o[:, 0] < 1).mean(), **{f"回撤超{k}%": (o[:, 1] > k / 100).mean() for k in (15, 20, 25, 30, 40, 50)}, "最多亏掉80%以上": (o[:, 1] > .8).mean(), "最长水下中位天": np.median(o[:, 2]), "最长水下P95天": np.quantile(o[:, 2], .95), "最长连亏P95天": np.quantile(o[:, 3], .95)}
    return a


def setup(ix):
    v = pd.to_numeric(pd.read_csv(M.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(ix, method="ffill").shift().bfill()
    s = (v > v.median()).to_numpy().astype(np.int64)
    order = np.argsort(s, kind="stable")
    return s, order, np.array([0, (s == 0).sum()]), np.array([(s == 0).sum(), (s == 1).sum()])


def pick():
    """要模拟的版本：从 configs/versions.json 读（s12 汇总时写），日收益在 Raw_Results/versions_daily.parquet。"""
    return pd.read_parquet(RAW / "versions_daily.parquet").dropna()


if __name__ == "__main__":
    R = pick()
    meta = pd.read_csv(RAW / "versions.csv", index_col=0)
    ix = R.index
    st = setup(ix)
    rf = M.riskfree().reindex(ix).to_numpy()
    mkt = R[[c for c in R if "一直拿 QQQ" in c][0]].to_numpy()
    heavy = np.flatnonzero(mkt <= np.quantile(mkt, .05))
    rows = []
    go = lambda r, d, b=21, k=0: sim(r.astype(float), d, RUNS, b, k, SEED, *st, heavy)
    path = {}
    for v in R:
        r = R[v].to_numpy()
        ex = (r - rf).mean()
        for d, y in ((252, 1), (756, 3), (1260, 5), (2520, 10)):
            for dec in (0, .2, .3, .4, .5, .7) if y in (5, 10) else (0, .5):
                o = go(r - dec * ex, d)
                rows.append({"版本": v, "年数": y, "办法": "21天区块", "情景": f"超额收益少{dec:.0%}" if dec else "历史收益维持", **summary(o, d)})
                if y in (5, 10) and dec in (0, .5):
                    path[f"{v}|{y}|{dec}"] = np.quantile(o[:, 0], np.linspace(.005, .995, 199))
                    path[f"{v}|{y}|{dec}|dd"] = np.quantile(o[:, 1], np.linspace(.005, .995, 199))
        for nm, b, k in (("5天区块", 5, 0), ("63天区块", 63, 0), ("平稳自助", 21, 1), ("按波动状态接续", 21, 2), ("极端行情扎堆", 21, 3)):
            rows.append({"版本": v, "年数": 5, "办法": nm, "情景": "历史收益维持", **summary(go(r, 1260, b, k), 1260)})
        m = r.mean()
        cost, up = meta.成本年.get(v, 0), meta.相关升高波动倍数.get(v, 1)
        cost = 0 if np.isnan(cost) else cost
        up = 1 if np.isnan(up) else up
        bad = np.where(r <= np.quantile(r, .01), r * 1.5, r)
        for nm, x in {"波动大25%": m + (r - m) * 1.25, "波动大50%": m + (r - m) * 1.5, "波动翻倍": m + (r - m) * 2, "成本翻倍": r - cost / 252, "资产相关升高0.3": m + (r - m) * up, "最差1%的日子亏损大一半": bad, "收益减半＋波动大25%＋成本翻倍": m - .5 * ex - cost / 252 + (r - m) * 1.25}.items():
            rows.append({"版本": v, "年数": 5, "办法": "21天区块", "情景": nm, **summary(go(x, 1260), 1260)})
    t = pd.DataFrame(rows)
    t.to_csv(RAW / "c10_mc.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(path, np.linspace(.5, 99.5, 199)).to_csv(RAW / "c10_quantiles.csv", encoding="utf-8-sig")
    # 画图用的 60 条样子路径（A2，5 年）
    g = np.random.default_rng(SEED)
    i = ((g.integers(0, len(ix), (400, 60))[:, :, None] + np.arange(21)) % len(ix)).reshape(400, -1)
    e = np.cumprod(1 + R[[c for c in R if c.startswith("A2")][0]].to_numpy()[i], 1)
    pd.DataFrame(np.vstack([np.quantile(e, [.05, .25, .5, .75, .95], 0), e[:40]]).T[::5]).to_csv(RAW / "c10_paths.csv", index=False)
    print(t[(t.年数 == 5)][["版本", "办法", "情景", "年化P5", "年化中位", "回撤P50", "回撤P95", "回撤P99", "期末亏本", "回撤超20%", "回撤超30%"]].round(3).to_string())
