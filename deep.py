"""深度学习快线：和 fast.py 同一份数据、同一套成本和进场规则，只换预测模型。
表格网络用 fast.py 的 35 个特征；卷积网络直接看每个货币对过去 8 小时的 5 分钟走势。
每年只用以前的数据训练，网络结构和训练轮数写死，不按成绩调。
python deep.py fit 表格 2015 2019    python deep.py fit 卷积 2015 2019    python deep.py report 2015 2019
定稿（2015–2019 年选的）：树和表格网络取平均。python deep.py final 只看它在 2020–2026 年的成绩，及格线净夏普 0.5"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

import fast
import minute

BACK, WIDTH = 96, 8
KINDS = {"表格": (4096, 3), "卷积": (1024, 3)}  # 批量、种子数；小批量和单种子会背数据


def init(key, sizes):
    p = [(jax.random.normal(k, s) * np.sqrt(2 / np.prod(s[:-1])), jnp.zeros(s[-1])) for k, s in zip(jax.random.split(key, len(sizes)), sizes)]
    return p[:-1] + [(p[-1][0] * 0, p[-1][1])]  # 从"没有信号"出发


def drop(key, x, rate=0.2):
    return x if key is None else x * jax.random.bernoulli(key, 1 - rate, x.shape) / (1 - rate)


def table(params, x, _, key):
    for i, (w, b) in enumerate(params):
        x = x @ w + b
        if i < len(params) - 1:
            x = drop(None if key is None else jax.random.fold_in(key, i), jax.nn.relu(x))
    return x


def conv(params, x, clock, key):
    """先每 6 根、再每 4 根线性压缩，96 根变 4 段，再接时间特征和两层网络。结构用人造弱信号挑的：深卷积学不出这么弱的信号。"""
    for (w, b), s in zip(params, (6, 4)):
        x = jax.lax.conv_general_dilated(x, w, (s,), "SAME", dimension_numbers=("NWC", "WIO", "NWC")) + b
    return table(params[2:], jnp.concatenate([x.reshape(len(x), -1), clock], 1), None, key)


def train(net, sizes, kind, rows, take):
    """每个种子各训 4 轮。take(行号) 给出 (x, clock, y)，目标缺失的不计误差。返回各种子的参数。"""
    batch, seeds = KINDS[kind]
    found = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(rows) for _ in range(4)])
        steps = len(order) // batch
        found.append(descend(net, init(jax.random.PRNGKey(seed), sizes), (take(k) for k in order[:steps * batch].reshape(steps, batch)), steps))
    return [[(np.asarray(w), np.asarray(b)) for w, b in p] for p in found]


def descend(net, params, batches, steps):
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(3e-3, steps), weight_decay=1e-1))

    @jax.jit
    def step(params, state, key, x, clock, y):
        def loss(p):
            ok = jnp.isfinite(y)
            return (jnp.where(ok, net(p, x, clock, key) - jnp.where(ok, y, 0), 0) ** 2).sum() / ok.sum()
        g = jax.grad(loss)(params)
        move, state = opt.update(g, state, params)
        return optax.apply_updates(params, move), state
    state, key = opt.init(params), jax.random.PRNGKey(1)
    for i, (x, clock, y) in enumerate(batches):
        params, state = step(params, state, jax.random.fold_in(key, i), x, clock, y)
    return params


def clocks(info):
    a = 2 * np.pi * info.ny.to_numpy() / 1440
    return np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1).astype("float32")


def ready(x, clock, mean, std):
    """35 个特征标准化，加时间和品种，共 49 个输入。"""
    v = np.nan_to_num(np.clip((x - mean) / std, -5, 5)).astype("float32")
    return np.concatenate([v, clock, np.eye(10, dtype="float32")[x[:, 34].astype(int)]], 1)


def table_model(year):
    """只用 year 前一年年底以前的数据。返回 (各种子的参数, 均值, 标准差)。"""
    info = pd.read_pickle(fast.DIR / "info.pkl")
    x, y = np.load(fast.DIR / "x.npy", mmap_mode="r"), info[[f"y{h}" for h in fast.AHEAD]].to_numpy("float32")
    old = np.flatnonzero(info.index < pd.Timestamp(f"{year - 1}-12-28", tz="UTC"))
    old = np.sort(old[np.random.default_rng(0).random(len(old)) < 0.6])
    a = np.asarray(x[old])
    mean, std = np.nanmean(a, 0), np.nanstd(a, 0) + 1e-6
    a, b = ready(a, clocks(info.iloc[old]), mean, std), y[old]
    return train(table, [(49, 128), (128, 64), (64, 4)], "表格", np.arange(len(a)), lambda k: (a[k], a[k][:, :0], b[k])), mean, std


def mean_of(net, found):
    return jax.jit(lambda x, clock: sum(net(p, x, clock, None) for p in found) / len(found))


def fit_table(year):
    found, mean, std = table_model(year)
    info, x, run = pd.read_pickle(fast.DIR / "info.pkl"), np.load(fast.DIR / "x.npy", mmap_mode="r"), mean_of(table, found)
    now = np.flatnonzero(info.year.to_numpy() == year)
    return np.concatenate([np.asarray(run(ready(np.asarray(x[k]), clocks(info.iloc[k]), mean, std), None)) for k in np.array_split(now, 50)])


def fit_conv(year):
    """每个样本是一个货币对过去 96 根的四条线：自己的涨跌、波动状态、基础币强弱、报价币强弱。所有货币对共用参数。"""
    info = pd.read_pickle(fast.DIR / "info.pkl")
    index = info.index.unique().sort_values()
    code, pair = index.get_indexer(info.index), info.pair.map({n: i for i, n in enumerate(minute.PAIRS)}).to_numpy()
    x = np.load(fast.DIR / "x.npy", mmap_mode="r")
    seq = np.zeros((len(index), 10, 4), "float32")
    for i, k in enumerate((0, 29, 10, 11)):
        seq[code, pair, i] = np.nan_to_num(np.clip(x[:, k], -5, 5)) - (k == 29)
    y = info[[f"y{h}" for h in fast.AHEAD]].to_numpy("float32")
    side = np.concatenate([clocks(info), np.eye(10, dtype="float32")[pair]], 1)
    old = np.flatnonzero((info.index < pd.Timestamp(f"{year - 1}-12-28", tz="UTC")) & (code >= BACK))
    old = old[np.random.default_rng(0).random(len(old)) < 0.6]
    back = np.arange(BACK)[::-1]

    def take(k):
        return seq[code[k][:, None] - back, pair[k][:, None]]
    sizes = [(6, 4, WIDTH), (4, WIDTH, WIDTH), (4 * WIDTH + 14, 32), (32, 4)]
    run = mean_of(conv, train(conv, sizes, "卷积", old, lambda k: (take(k), side[k], y[k])))
    now = np.flatnonzero(info.year.to_numpy() == year)
    return np.concatenate([np.asarray(run(take(k), side[k])) for k in np.array_split(now, 100)])


def predictions(kind, first, last):
    info = pd.read_pickle(fast.DIR / "info.pkl")
    p = np.full((len(info), 4), np.nan, "float32")
    for y in range(first, last + 1):
        p[np.flatnonzero(info.year.to_numpy() == y)] = np.load(fast.DIR / f"{kind}_{y}.npy")
    ok = np.isfinite(p).all(1)
    return info[ok], {h: p[ok, i] for i, h in enumerate(fast.AHEAD)}


def report(first, last, final=False):
    info, tree = fast.predictions(first, last)
    sets = {"树": tree} | {k: predictions(k, first, last)[1] for k in (["表格"] if final else KINDS)}
    sets["树和表格平均"] = {h: (tree[h] + sets["表格"][h]) / 2 for h in fast.AHEAD}
    if not final:
        sets["三种平均"] = {h: (tree[h] + sets["表格"][h] + sets["卷积"][h]) / 3 for h in fast.AHEAD}
    daily = {}
    for name, p in ({"树和表格平均": sets["树和表格平均"]} if final else sets).items():
        ic = np.mean([np.corrcoef(p[h][ok], info[f"y{h}"][ok])[0, 1] for h in fast.AHEAD for ok in [np.isfinite(info[f"y{h}"].to_numpy())]])
        for label, kw in (("", {}), ("，晚 5 分钟", {"delay": 1}), ("，佣金滑点 0.5bp", {"slip": 0.5e-4})):
            net, gross, trips = fast.book(info, p, **kw)
            x = net.mean(axis=1)
            daily[name + label] = x
            print(f"{name}{label}：相关 {ic:.4f}，净夏普 {fast.sharpe(x):+.2f}（t={fast.sharpe(x) * (len(x) / 252) ** 0.5:.1f}），毛 {fast.sharpe(gross.mean(axis=1)):+.2f}，{trips:.0f} 趟，每年",
                  " ".join(f"{y}:{fast.sharpe(v):+.1f}" for y, v in x.groupby(x.index.year) if len(v) > 50))
    print(pd.DataFrame({k: v for k, v in daily.items() if "，" not in k}).corr().round(2).to_string())


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "fit":
        kind, first, last = rest[0], int(rest[1]), int(rest[2])
        for y in range(first, last + 1):
            began = time.time()
            p = {"表格": fit_table, "卷积": fit_conv}[kind](y)
            np.save(fast.DIR / f"{kind}_{y}.npy", p)
            print(kind, y, f"{time.time() - began:.0f} 秒", flush=True)
    elif what == "final":
        report(2020, 2026, final=True)
    else:
        report(int(rest[0]), int(rest[1]))
