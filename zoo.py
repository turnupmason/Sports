"""八类模型，同一份数据、同一套成本，按美国平台的真实成本（每边佣金 0.7bp 加滑点 0.1bp）评。
输入：最近 8 小时的 5 分钟走势、最近 5 天的小时走势、fast.py 的 35 个特征。目标：之后 2 小时、8 小时、1 天的涨跌。
换日前后（纽约 16:25–18:30）点差乱跳，不拿来训练，也不交易。最后用全部模型的平均，不挑单个最好的。
python zoo.py plant GRU            先看能不能学出埋进去的弱信号
python zoo.py fit GRU 2015 2019    训练
python zoo.py report 2015 2019     成绩"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

import deep
import fast
import minute

DIR = minute.CACHE / "zoo"
AHEAD = (24, 96, 288)
KINDS = ["线性", "表格", "卷积", "GRU", "LSTM", "Transformer", "跨品种", "树"]
COST = 0.8e-4
D, TAB = 24, 49
MINUTES, HOURS = np.arange(96)[::-1], 12 * np.arange(120)[::-1]


class Data:
    def __init__(self, last, plant=False):
        """只载入 last 年为止的行，省内存。at 是这些行在原表里的位置。"""
        info = pd.read_pickle(fast.DIR / "info.pkl")
        self.at = np.flatnonzero(info.year.to_numpy() <= last)
        self.info = info = info.iloc[self.at][["pair", "v", "op", "half", "day", "ny", "year", "expect"]]
        index = info.index.unique().sort_values()
        self.code = index.get_indexer(info.index)
        self.pair = info.pair.map({n: i for i, n in enumerate(minute.PAIRS)}).to_numpy()
        self.whole = np.load(fast.DIR / "x.npy", mmap_mode="r")
        self.seq = np.zeros((len(index), 10, 7), "float32")
        for i, k in enumerate((0, 29, 10, 11, 4, 16, 17)):  # 5 分钟的涨跌、波动、两边货币强弱；1 小时的涨跌、两边强弱
            self.seq[self.code, self.pair, i] = np.nan_to_num(np.clip(self.whole[self.at, k], -5, 5)) - (k == 29)
        self.clock = deep.clocks(info)
        self.year = info.year.to_numpy()
        self.row = np.full((len(index), 10), -1)
        self.row[self.code, self.pair] = np.arange(len(info))
        op = np.full((len(index) + 400, 10), np.nan)
        op[self.code, self.pair] = info.op
        op = pd.DataFrame(op).bfill(limit=3).to_numpy()
        ny = info.ny.to_numpy()
        self.quiet = (ny >= 985) & (ny < 1110)
        self.y = np.empty((len(info), 3), "float32")
        for i, h in enumerate(AHEAD):
            move = op[self.code + 1 + h, self.pair] / op[self.code + 1, self.pair] - 1
            end = (ny + 5 * (h + 1)) % 1440
            self.y[:, i] = np.where((end >= 1000) & (end < 1100) & (h < 288) | self.quiet, np.nan, np.clip(move / (info.v * h ** 0.5), -4, 4))
        if plant:  # 一半来自最近一小时的反转，一半来自前两天的趋势，总强度 0.05
            slow = sum(self.seq[np.maximum(self.code - 12 * j, 0), self.pair, 4] for j in range(24, 48)) / 24 ** 0.5
            self.truth = (-np.nan_to_num(np.clip(self.whole[self.at, 4], -3, 3)) + slow) / 2 ** 0.5
            self.y = (0.05 * self.truth[:, None] + np.random.default_rng(0).normal(0, 1, self.y.shape)).astype("float32")

    def x(self, k):
        return np.asarray(self.whole[self.at[k]])

    def scale(self, rows):
        a = self.x(np.sort(rows[::10]))
        self.mean, self.std = np.nanmean(a, 0), np.nanstd(a, 0) + 1e-6

    def take(self, k):
        c, p = self.code[k][:, None], self.pair[k][:, None]
        a = self.seq[c - MINUTES, p][..., :4].reshape(len(k), 8, 48)    # 8 段，每段 12 根
        b = self.seq[c - HOURS, p][..., 4:].reshape(len(k), 20, 18)     # 20 段，每段 6 小时
        return a, b, deep.ready(self.x(k), self.clock[k], self.mean, self.std)


def linear(p, x):
    return x @ p[0] + p[1]


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-3)


def rnn(p, x, kind):
    """最后一步的隐藏状态。"""
    start = jnp.zeros((x.shape[0], D))

    def gru(h, v):
        z, r = jnp.split(jax.nn.sigmoid(linear(p[0], jnp.concatenate([v, h], 1))), 2, 1)
        return (1 - z) * h + z * jnp.tanh(linear(p[1], jnp.concatenate([v, r * h], 1))), None

    def lstm(s, v):
        h, c = s
        i, f, o = jnp.split(jax.nn.sigmoid(linear(p[0], jnp.concatenate([v, h], 1)) + 0.5), 3, 1)
        c = f * c + i * jnp.tanh(linear(p[1], jnp.concatenate([v, h], 1)))
        return (o * jnp.tanh(c), c), None
    if kind == "GRU":
        return jax.lax.scan(gru, start, x.transpose(1, 0, 2))[0]
    return jax.lax.scan(lstm, (start, start), x.transpose(1, 0, 2))[0][0]


def attend(p, x):
    """一层两头注意力加前馈。"""
    n, t, _ = x.shape
    q, k, v = (linear(w, norm(x)).reshape(n, t, 2, D // 2).transpose(0, 2, 1, 3) for w in p[:3])
    a = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / (D / 2) ** 0.5)
    x = x + linear(p[3], (a @ v).transpose(0, 2, 1, 3).reshape(n, t, D))
    return x + linear(p[5], jax.nn.relu(linear(p[4], norm(x))))


BLOCK = [(D, D)] * 4 + [(D, 2 * D), (2 * D, D)]


def sizes(kind):
    embed = [(48, D), (18, D)]
    body = {"卷积": [(3, D, D)] * 3, "GRU": [(2 * D, 2 * D), (2 * D, D)], "LSTM": [(2 * D, 3 * D), (2 * D, D)], "Transformer": BLOCK * 2 + [(28, D)]}
    if kind == "线性":
        return [(8 * 48 + 20 * 18 + TAB, 3)]
    if kind == "表格":
        return [(TAB, 128), (128, 64), (64, 3)]
    if kind == "跨品种":
        return [(TAB, D)] + BLOCK * 2 + [(D + TAB, 32), (32, 3)]
    return embed + body[kind] + [(D + TAB, 32), (32, 3)]


def net(kind, p, a, b, tab, key):
    if kind == "线性":
        return linear(p[0], jnp.concatenate([a.reshape(len(a), -1), b.reshape(len(b), -1), tab], 1))
    if kind == "表格":
        return deep.table(p, tab, None, key)
    if kind == "跨品种":  # 每 10 行是同一时刻的 10 个货币对
        x = linear(p[0], tab.reshape(-1, 10, TAB))
        for i in range(2):
            x = attend(p[1 + 6 * i:7 + 6 * i], x)
        x = x.reshape(-1, D)
    else:
        x = jnp.concatenate([linear(p[1], b), linear(p[0], a)], 1)  # 28 段，旧的在前
        if kind == "卷积":
            for i, w in enumerate(p[2:5]):  # 间隔 1、2、4 的因果卷积，带残差
                gap = 2 ** i
                x = x + jax.nn.relu(jax.lax.conv_general_dilated(x, w[0], (1,), [(2 * gap, 0)], rhs_dilation=(gap,), dimension_numbers=("NWC", "WIO", "NWC")) + w[1])
            x = x[:, -1]
        elif kind == "Transformer":
            x = x + p[14][0]
            for i in range(2):
                x = attend(p[2 + 6 * i:8 + 6 * i], x)
            x = x.mean(1)
        else:
            x = rnn(p[2:4], x, kind)
    return deep.table(p[-2:], jnp.concatenate([x, tab], 1), None, key)


def descend(kind, data, rows):
    """4 轮，批量 1024。跨品种按时刻取样，其他按行取样。"""
    batch = 1024 if kind != "跨品种" else 1000
    rng = np.random.default_rng(0)
    if kind == "跨品种":
        full = data.row[np.unique(data.code[rows])]
        full = full[(full >= 0).all(1)]
        order = np.concatenate([full[rng.permutation(len(full))].ravel() for _ in range(4)])
    else:
        order = np.concatenate([rng.permutation(rows) for _ in range(4)])
    steps = len(order) // batch
    p = deep.init(jax.random.PRNGKey(0), sizes(kind))
    if kind == "Transformer":
        p[14] = (p[14][0] * 0.1, p[14][1])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(3e-4 if kind == "线性" else 2e-3, steps), weight_decay=1e-1))
    state = opt.init(p)

    @jax.jit
    def step(p, state, key, x, y):
        def loss(p):
            ok = jnp.isfinite(y)
            return (jnp.where(ok, net(kind, p, *x, key) - jnp.where(ok, y, 0), 0) ** 2).sum() / ok.sum()
        move, state = opt.update(jax.grad(loss)(p), state, p)
        return optax.apply_updates(p, move), state
    for i, k in enumerate(order[:steps * batch].reshape(steps, batch)):
        p, state = step(p, state, jax.random.PRNGKey(i), data.take(k), data.y[k])
    return p


def fit(kind, data, year):
    old = (data.info.index < pd.Timestamp(f"{year - 1}-12-25", tz="UTC")) & (data.code >= 1440) & np.isfinite(data.y).any(1)
    old = np.flatnonzero(old)
    old = old[np.random.default_rng(1).random(len(old)) < 0.3]
    now = np.flatnonzero((data.year == year) & (data.code >= 1440))
    out = np.full((len(now), 3), np.nan, "float32")
    if kind == "树":
        for i in range(3):
            k = old[np.isfinite(data.y[old, i])]
            out[:, i] = fast.model().fit(data.x(k), data.y[k, i]).predict(data.x(now))
        return now, out
    data.scale(old)
    p = descend(kind, data, old)
    run = jax.jit(lambda *x: net(kind, p, *x, None))
    if kind == "跨品种":
        full = data.row[np.unique(data.code[now])]
        spot = np.zeros(len(data.info), int)
        spot[now] = np.arange(len(now))
        for k in np.array_split(full, len(full) // 800 + 1):
            ok = (k >= 0).ravel()
            tab = np.zeros((k.size, TAB), "float32")  # 缺报价的货币对填 0
            r = k.ravel()[ok]
            tab[ok] = data.take(r)[2]
            out[spot[r]] = np.asarray(run(np.zeros((1, 8, 48)), np.zeros((1, 20, 18)), tab))[ok]
        return now, out
    size = 8192
    for i in range(0, len(now), size):
        out[i:i + size] = np.asarray(run(*data.take(now[i:i + size])))
    return now, out


def predictions(kind, rows, first, last):
    """rows：原表的行数。"""
    p = np.full((rows, 3), np.nan, "float32")
    for y in range(first, last + 1):
        p[np.load(DIR / f"行_{y}.npy")] = np.load(DIR / f"{kind}_{y}.npy")
    return p


def book(info, p, edge, slip=COST, delay=0):
    """三个时长的预期收益取平均，超过来回成本 edge 倍才进场，预测反向离场。"""
    ok = np.isfinite(p).all(1)
    e = (p[ok] * np.sqrt(AHEAD)).mean(1) / 24 ** 0.5  # fast.book 里会乘回 √24
    return fast.book(info[ok], dict.fromkeys(fast.AHEAD, e * fast.EDGE / edge), slip=slip, delay=delay, scale=0.002, cap=1.0)


def report(first, last):
    data = Data(last)
    p = {k: predictions(k, len(data.whole), first, last)[data.at] for k in KINDS if (DIR / f"{k}_{last}.npy").exists()}
    p["全部平均"] = np.mean(list(p.values()), axis=0)
    for name, q in p.items():
        ic = [np.corrcoef(q[o, i], data.y[o, i])[0, 1].round(4) for i in range(3) for o in [np.isfinite(q[:, i]) & np.isfinite(data.y[:, i])]]
        print(f"{name}：相关 2时 {ic[0]} 8时 {ic[1]} 1天 {ic[2]}")
        for edge in (1, 2, 3) if name == "全部平均" else (2,):
            for label, kw in (("0.8bp", {}), ("0.3bp", {"slip": 0.3e-4})):
                net_, gross, trips = book(data.info, q, edge, **kw)
                x = net_.sum(axis=1)
                print(f"   门槛 {edge} 每边 {label}：净夏普 {fast.sharpe(x):+.2f} 毛 {fast.sharpe(gross.sum(axis=1)):+.2f} 年化 {x.mean() * 252:+.1%} 波动 {x.std() * 252 ** 0.5:.1%} {trips:.0f} 趟，每年",
                      " ".join(f"{y}:{fast.sharpe(v):+.1f}" for y, v in x.groupby(x.index.year) if len(v) > 50), flush=True)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    what, *rest = sys.argv[1:]
    if what == "plant":
        data = Data(2015, plant=True)
        for kind in rest:
            began = time.time()
            now, p = fit(kind, data, 2015)
            ok = np.isfinite(p).all(1)
            print(kind, "学到的和埋的相关", np.corrcoef(p[ok].mean(1), data.truth[now][ok])[0, 1].round(3), f"{time.time() - began:.0f} 秒", flush=True)
    elif what == "fit":
        for y in range(int(rest[1]), int(rest[2]) + 1):
            if (DIR / f"{rest[0]}_{y}.npy").exists():  # 断了接着跑
                continue
            data = Data(y)
            began = time.time()
            now, p = fit(rest[0], data, y)
            np.save(DIR / f"行_{y}.npy", data.at[now])
            np.save(DIR / f"{rest[0]}_{y}.npy", p)
            print(rest[0], y, f"{time.time() - began:.0f} 秒", flush=True)
    else:
        report(int(rest[0]), int(rest[1]))
