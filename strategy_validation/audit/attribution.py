"""把研究回测（honest.book，六个时刻平均，原版投票，1.5 倍）一步一步改成独立重放，每步只改一处，看差别从哪来。
python3 strategy_validation/audit/attribution.py（先跑 independent_replay.py）"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "strategy_validation/audit")]
os.chdir(ROOT)
import numpy as np
import pandas as pd

import combo
import day as daymod
import honest
import independent_replay as R
from options import series

OUT = R.OUT
z = combo.legs(1)
luck = pd.read_pickle("cache/us/luck.pkl")["QQQ"].reindex(z.index).fillna(0)
sd = series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index)
size = (.02 / sd).clip(upper=2).fillna(0)
mine, near = (v.shift().reindex(z.index).fillna(0) for v in honest.votes())
six = luck[[0, 5, 10, 15, 20, 25]].mean(axis=1)
B0, A0 = honest.book(z, six, mine, size, 1.5), honest.book(z, luck[0], mine, size, 1.5)
C0 = honest.book(z, luck.mean(axis=1), near, size, 1.5)
PHANTOM = pd.Timestamp("2019-04-19")  # 耶稣受难日不开市，FRED 指数文件却有一行；逐日对照时去掉
z, six, mine, size = (v.drop(PHANTOM) for v in (z, six, mine, size))

data = R.load()
dates, x, c, nxt, count, half, raw, div = data
sig = R.signals(data)
idx = dates.tz_localize(None)
T = {d: i for i, d in enumerate(idx)}
row = np.array([T[d] for d in z.index])
prev = row - 1
o = pd.DataFrame(np.where(np.isfinite(x["o"]), x["o"], np.c_[c[:, :1], c[:, :-1]])).to_numpy()


def swing_votes(late):
    """QQQ 自己的价算投票。late：今天的价用 15:50 收盘（第 380 分钟），否则用官方收盘。"""
    s = R.index_tail()
    old = s[s.index < idx[0]] * raw[0] / s.loc[idx[0]]
    hist = np.r_[old.to_numpy(), raw]
    out, have = {}, 0.0
    for t in range(T[z.index[0]] - 1, len(idx)):
        if late and half[t]:
            out[t] = have
            continue
        j = len(old) + t
        now = c[t, 380] if late else raw[t]
        have = out[t] = R.vote([*hist[max(j - 760, 0):j], now])
    return out


ends, lates = swing_votes(False), swing_votes(True)


def fast(own, fixed_shares, fee):
    """日内每天收益，和 luck.py 同一套算法，但方向来自独立重放。返回和收益对应的日内倍数。"""
    r, k = np.zeros(len(row)), np.zeros(len(row))
    for n, t in enumerate(row):
        if t not in sig or (not own and count[t] <= 380):
            continue
        size_, way, _, _ = sig[t]
        want = np.zeros(391)
        for m, v in sorted(way.items()):
            want[m + 1:390] = v
        want[389:] = 0  # 第 389 分钟开盘平
        h = want[:390]
        base = o[t, 0] if fixed_shares else o[t]
        step = (np.r_[o[t, 1:], c[t, 389]] - o[t]) / base
        chg = np.diff(np.r_[0, h])
        px = o[t] / o[t, 0] if fixed_shares else 1
        r[n] = size_ * ((h * step).sum() - (np.abs(chg) * px).sum() * 1e-4 - fee * (np.maximum(-chg, 0) * px).sum())
        k[n] = size_
    return r, k


def model(etf=0, late=0, dividend=0, calendar=0, own_days=0, shares=0, fee=0):
    """全部为 0 时就是 honest.book。"""
    if own_days or shares or fee:
        d, sz = fast(own_days, shares, 3e-5 * fee)
    else:
        d, sz = six.to_numpy(), size.to_numpy()
    r = z.纳指 + z.现金
    if etf or late or dividend:
        w = np.array([(lates if late else ends)[p] for p in prev]) if etf or late else mine.to_numpy()
        new = np.array([(lates if late else ends)[t] for t in row]) if etf or late else None
        r = pd.Series(raw[row] / raw[prev] - 1, z.index) if etf or late else r
    else:
        w = mine.to_numpy()
    w = np.minimum(w * 1.5, 1.9)
    if late:
        new = np.minimum(new * 1.5, 1.9)
        fill = nxt[row, 381]
        fill = np.where(half[row], raw[row], fill)
        a = w * (fill / raw[prev] - 1)
        got = a + new * (raw[row] / fill - 1)
        cost = np.abs(new - w) * 1e-4 + np.maximum(w - new, 0) * 3e-5 * fee
    else:
        got = w * r.to_numpy()
        chg = np.diff(np.r_[w[0], w])
        cost = np.abs(chg) * 1e-4 + np.maximum(-chg, 0) * 3e-5 * fee
    if dividend:
        got = got + w * div[row] / raw[prev]
    days = (idx[row] - idx[prev]).days.to_numpy()
    loan = np.maximum(w - 1, 0) * (.0675 / 360 * days if calendar else np.maximum(.0675 / 252, z.现金.to_numpy()))
    with np.errstate(divide="ignore"):
        k = np.minimum(1, np.where(sz > 0, (1.9 - w) / np.where(sz > 0, sz, 1), 0))
    return pd.Series(d * k + got - cost - loan, z.index)


def grade(s):
    e = np.r_[1, (1 + s).cumprod()]
    return {"cagr": e[-1] ** (252 / len(s)) - 1, "max_dd_close": (e / np.maximum.accumulate(e) - 1).min(), "sharpe": s.mean() / s.std() * 252 ** .5, "vol": s.std() * 252 ** .5}


def ledger(**kw):
    d, _ = R.replay(data, sig, keep_trades=False, **kw)
    nav = pd.Series(d.nav.to_numpy(), pd.to_datetime(d.date))
    return nav.pct_change().fillna(nav.iloc[0] / kw.get("start", 1e4) - 1).reindex(z.index)


if __name__ == "__main__":
    off = np.abs(model() - B0.reindex(z.index))
    assert off.drop(pd.Timestamp("2019-04-22")).max() < 1e-9, off.nlargest(5)
    final = ledger()
    steps = [("研究回测 B（六时刻平均+原版投票）", {}), ("波段改用 QQQ 实际价格（信号和涨跌）", {"etf": 1}), ("波段 15:51 定信号，15:51 分钟开盘成交", {"late": 1}), ("加分红", {"dividend": 1}), ("借款改 /360 按自然日", {"calendar": 1}),
             ("日内按券商日历决定做哪些天", {"own_days": 1}), ("日内固定股数（按开盘价折）", {"shares": 1}), ("加卖出规费 0.3bp", {"fee": 1})]
    rows, on = [], {}
    base = grade(B0)
    for name, add in steps:
        on |= add
        s = model(**on)
        alone = grade(model(**add))
        rows.append({"step": name} | grade(s) | {"alone_cagr_change": alone["cagr"] - base["cagr"], "alone_dd_change": alone["max_dd_close"] - base["max_dd_close"], "corr_replay": s.corr(final), "corr_backtest": s.corr(B0)})
    for name, kw in (("换成现金账本（零碎股，每天调准）", {"whole": False, "band": 0}), ("波段差不到一成不动", {"whole": False}), ("整数股 = 独立重放", {})):
        s = ledger(**kw)
        rows.append({"step": name} | grade(s) | {"corr_replay": s.corr(final), "corr_backtest": s.corr(B0)})
    t = pd.DataFrame(rows)
    t.insert(2, "cagr_change", t.cagr.diff())
    t.insert(4, "dd_change", t.max_dd_close.diff())
    t.to_csv(OUT / "attribution.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string())
    ys = pd.DataFrame({"backtest_B": B0, "replay": final, "A": A0, "C": C0})
    y = (1 + ys).groupby(ys.index.year).prod() - 1
    y.to_csv(OUT / "yearly_compare.csv")
    print(y.round(3).to_string())
    print(pd.DataFrame({k: grade(v) for k, v in ys.items()}).round(4).to_string(), "\n相关\n", ys.corr().round(3).to_string())
    d, _ = R.replay(data, sig, keep_trades=False, legs="day")
    print("只做日内相关", pd.Series(d.nav.to_numpy(), z.index.append(pd.DatetimeIndex([idx[-1]]))).pct_change().reindex(z.index).corr(six * np.minimum(1, 1.9 / size)))
    gap = (final - B0)
    print("差最大的日子\n", gap[gap.abs().sort_values().index[-12:]].round(4).to_string())
