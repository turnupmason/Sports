"""23 小时交易能不能多赚，用 QQQ 盘前盘后 1 分钟线（2016 年起，4:00–20:00）。20:00 到次日 4:00 没有长历史，只能当一整段测。
一、日内噪音区规则提前到盘前开始、延长到盘后结束，8 种开始结束时间（基准是昨收，均价从 4:00 算起）。
二、一天切成 盘后、夜里、盘前、白天 四段，每段：一直做多、跟着前面的方向、反着做。
成本每边：白天 1bp，盘前盘后 PRE bp（2 倍真实半个价差，按报价量的），夜里按盘前盘后算。
python allday.py           2016–2021
python allday.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import combo
import day
import fx
from options import stats

PRE = 2.2  # 盘前 1.0/0.8bp、盘后 1.5bp 半个价差，平均约 1.1
LATE = "--final" in sys.argv


def load():
    d = pd.read_pickle(fx.CACHE / "us" / "QQQ_ext.pkl")
    m = d.index.hour * 60 + d.index.minute - 240
    d, m = d[(m >= 0) & (m < 960)], m[(m >= 0) & (m < 960)]
    t = {k: pd.Series(d[k].to_numpy(), [d.index.normalize().tz_localize(None), m]).unstack().reindex(columns=range(960)) for k in "ohlcv"}
    full = t["c"].loc[:, 330:719].notna().sum(axis=1) > 380
    t = {k: v[full] for k, v in t.items()}
    c = t["c"].ffill(axis=1)
    c = c.where(c.notna(), pd.concat([c[959].shift()] * 960, axis=1, keys=range(960)))  # 当天还没成交就用昨晚的价
    o = t["o"].where(t["o"].notna(), c.shift(axis=1).fillna(t["o"]).fillna(c))
    return c, o, t["h"].fillna(c), t["l"].fillna(c), t["v"].fillna(0)


def early(c, o, h, l, v, start, end):
    C, O = c.to_numpy(), o.to_numpy()
    base = c[719].shift().to_numpy()[:, None]
    noise = pd.DataFrame(np.abs(C / base - 1)).rolling(14).mean().shift().to_numpy()
    total = np.cumsum(v.to_numpy(), 1)
    vwap = np.where(total > 0, np.cumsum(((h + l + c) / 3 * v).to_numpy(), 1) / np.maximum(total, 1), C)
    up, dn = np.maximum(base * (1 + noise), vwap), np.minimum(base * (1 - noise), vwap)
    at = (np.arange(960) % 30 == 29) & (np.arange(960) >= start - 1) & (np.arange(960) < end - 1)
    state = np.where(C > up, 1.0, np.where(C < dn, -1.0, 0.0))
    want = pd.DataFrame(np.where(at, state, np.nan)).ffill(axis=1).fillna(0).to_numpy().copy()
    want[:, end - 1:] = 0
    vol = c[719].pct_change().rolling(14).std().shift().to_numpy()
    want = want * np.nan_to_num(np.minimum(.02 / vol, 2))[:, None]
    held = np.c_[np.zeros(len(want)), want[:, :-1]]
    step = np.c_[O[:, 1:], C[:, -1]] / O - 1
    price = np.where((np.arange(960) >= 330) & (np.arange(960) < 720), 1.0, PRE) * 1e-4
    return pd.Series(np.nansum(held * step, 1) - (np.abs(np.diff(np.c_[np.zeros(len(held)), held], axis=1)) * price).sum(1), c.index)


def parts(c, o):
    seg = pd.DataFrame({"盘后": (c[959] / c[719] - 1).shift(), "夜里": o[0] / c[959].shift() - 1, "盘前": c[329] / o[0] - 1, "白天": c[719] / c[329] - 1})
    before = pd.DataFrame({"盘后": seg.白天.shift(), "夜里": seg.盘后, "盘前": seg.夜里, "白天": seg.盘前})
    out = {}
    for k in seg:
        cost = {"盘后": 1 + PRE, "夜里": 2 * PRE, "盘前": PRE + 1, "白天": 2}[k] * 1e-4
        for name, w in {"一直做多": 1, "跟着前一段": np.sign(before[k]), "和前一段反着": -np.sign(before[k]), "跟着昨天白天": np.sign(seg.白天.shift()), "和昨天白天反着": -np.sign(seg.白天.shift())}.items():
            out[f"{k} {name}"] = w * seg[k] - np.abs(w) * cost
    return out


if __name__ == "__main__":
    c, o, h, l, v = load()
    rules = {f"噪音区 {a // 60 + 4}:{a % 60:02d} 起，{'盘后 19:59 平' if b == 959 else '15:59 平'}": early(c, o, h, l, v, a, b) for a in (30, 180, 240, 360) for b in (719, 959)}
    rules |= parts(c, o)
    z = combo.legs(1)
    ours, hold = z.日内 + z.波段, z.纳指

    def table(first, last):
        rows = {}
        for k, x in ({"现在的综合": ours} | rules).items():
            x = x.reindex(ours.index).fillna(0)[first:last]
            n = len(x) // 2
            s = stats(x, ours[first:last], 0, 252)
            rows[k] = {"年化": s["年化"], "夏普": s["夏普"], "t": s["夏普"] * (len(x) / 252) ** .5, "回撤": s["回撤"], "前半": x[:n].mean() * 252, "后半": x[n:].mean() * 252, "扣掉我们的 αt": s["αt"], "扣掉纳指的 αt": stats(x, hold[first:last], 0, 252)["αt"]}
        return pd.DataFrame(rows).T.astype(float).round(3)
    t = table("2016-02-01", "2021-12-31")
    good = [k for k in rules if t.t[k] > 2 and t["扣掉我们的 αt"][k] > 2 and t["扣掉纳指的 αt"][k] > 2 and t.前半[k] > 0 and t.后半[k] > 0]
    print(f"{len(rules)} 条，过关 {len(good)}\n" + t.sort_values("夏普", ascending=False).to_string())
    if LATE and good:
        print("\n2022 年以后\n" + table("2022-01-01", "2026-12-31").loc[["现在的综合", *good]].to_string())
