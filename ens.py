"""不挑一个参数，把日内策略的几十个相近版本按平均仓位一起做：观察天数 10–90、看盘时刻错开 0–25 分钟、两种离场。版本是事先列好的，不按成绩挑。
要求同 tune.py：和波段（1.5 倍）合起来，2016–2021 夏普高 0.1 以上、前后两半都不差才算过关。
python ens.py           2016–2021
python ens.py --final   加上 2022 年以后（参考）"""
import sys

import numpy as np
import pandas as pd

import combo
import day
from calm import pain
from options import series

D = day.Day("QQQ", "2015-07-01", "2027-01-01")
Z = combo.legs(1)
C, first, AT = D.c, D.o[:, :1], np.arange(390)
base = np.nan_to_num(D.before, nan=first[0, 0])[:, None]
SIZE = np.nan_to_num(np.minimum(.02 / D.vol, 2))[:, None]
LOOKS, SHIFTS = (10, 14, 21, 30, 60, 90), (0, 5, 10, 15, 20, 25)


def want(look=14, shift=0, sticky=False):
    noise = pd.DataFrame(np.abs(C / first - 1)).rolling(look, min_periods=10).mean().shift().to_numpy()
    top, low = np.maximum(np.maximum(first, base) * (1 + noise), D.vwap), np.minimum(np.minimum(first, base) * (1 - noise), D.vwap)
    state = np.where(C > top, 1.0, np.where(C < low, -1.0, 0.0))
    at = ((AT - shift) % 30 == 29) & (AT >= 29) & (AT <= 384)
    if sticky:
        w = day.carry(np.where(at, state, 0.0), lambda i, now: at[i] & (now * (C[:, i] - D.vwap[:, i]) < 0))
    else:
        w = pd.DataFrame(np.where(at, state, np.nan)).ffill(axis=1).fillna(0).to_numpy().copy()
    w[:, 388:] = 0
    return w


if __name__ == "__main__":
    all_ = {(a, b, c): want(a, b, c) for a in LOOKS for b in SHIFTS for c in (False, True)}
    pick = lambda f: np.mean([w for k, w in all_.items() if f(*k)], axis=0)
    sets = {"原版": all_[14, 0, False], "错开看盘时刻": pick(lambda a, b, c: a == 14 and not c), "不同天数": pick(lambda a, b, c: b == 0 and not c), "两种离场": pick(lambda a, b, c: a == 14 and b == 0),
            "天数＋时刻": pick(lambda a, b, c: not c), "时刻＋离场": pick(lambda a, b, c: a == 14), "天数＋离场": pick(lambda a, b, c: b == 0), "三样全用，72 个": pick(lambda a, b, c: True)}
    vix = series("VIXCLS").shift().reindex(D.days, method="ffill").between(15, 30).to_numpy()[:, None]
    sets |= {f"{k}，VIX 15–30 才做": sets[k] * vix for k in ("原版", "三样全用，72 个")}
    legs = {k: D.result(w * SIZE, 1e-4)[0].reindex(Z.index).fillna(0) for k, w in sets.items()}
    s = lambda x: x.mean() / x.std() * 252 ** .5
    one = pd.Series({k: s(D.result(w * SIZE, 1e-4)[0]["2016":"2021"]) for k, w in all_.items()})
    print("72 个版本单独的日内夏普（2016–21）：最低 {:.2f}，中位 {:.2f}，最高 {:.2f}；原版 {:.2f}".format(one.min(), one.median(), one.max(), one[14, 0, False]))
    print("只差看盘时刻：", {30 + b: round(one[14, b, False], 2) for b in SHIFTS})
    swing = 1.5 * Z.波段
    good = None
    for tag, (a, b) in {"2016–2021": ("2016", "2021"), "2022 起": ("2022", "2026"), "全部": ("2016", "2026")}.items():
        if tag != "2016–2021" and "--final" not in sys.argv:
            break
        rows = {}
        for k, x in legs.items():
            x, both = x[a:b], (x + swing)[a:b]
            n = len(both) // 2
            rows[k] = {"日内夏普": s(x), "前半": s(both[:n]), "后半": s(both[n:])} | pain(both)
        t = pd.DataFrame(rows).T
        print(f"\n{tag}\n" + t.round(3).to_string())
        if good is None:
            o = t.loc["原版"]
            good = [k for k in t.index if t.夏普[k] > o.夏普 + .1 and t.前半[k] >= o.前半 and t.后半[k] >= o.后半]
            print("过关：", good)
