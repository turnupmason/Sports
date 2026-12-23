"""2.3–2.5 零调整迁移：每只 ETF 跑 T01–T16，全部成本情景、去杠杆版、波动率目标版。参数一个不改。
python3 c2_transfer.py [成本名]   成本名写 1bp 时主成本先用 1bp（试跑）"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa

warnings.filterwarnings("ignore")
NO = dict(swing=False, bills=False)
SW = dict(intraday=False, bills=False)
T = {"T03": dict(kind="one", **NO), "T04": NO, "T05": dict(thr=.4, **NO), "T06": dict(side=1, **NO), "T07": dict(side=-1, **NO), "T08": SW, "T09": dict(w=0, **SW), "T10": dict(w=1, **SW), "T11": dict(w=2, **SW), "T12": dict(w=3, **SW),
     "T13": dict(bills=False), "T14": dict(bills=False, thr=.4), "T15": {}, "T16": dict(thr=.4)}
NAME = {"T01": "长期持有", "T02": "长期持有加短债（同波动）", "T03": "半点整日内", "T04": "六份日内", "T05": "A2 日内", "T06": "日内只多", "T07": "日内只空", "T08": "波段四条", "T09": "RSI2", "T10": "连跌三天", "T11": "MACD", "T12": "50日线", "T13": "六份＋波段", "T14": "A2＋波段", "T15": "六份＋波段＋短债", "T16": "A2＋波段＋短债"}
GRID = [0, .5, 1, 2, 3, 5, 10]


def pieces(L, leg):
    """一段持仓＝从空仓到再次空仓（多空直接翻过去也算两段）。返回每段：盈亏（占开仓净值）、天数或分钟、毛利、成本。"""
    x = L[L.腿 == leg]
    out, pos, cash, cost, t0, e0 = [], 0.0, 0.0, 0.0, None, 1.0
    for d, m, q, p, s, f, c in zip(x.日期.to_numpy(), x.成交分钟.to_numpy(), x.股数.to_numpy(), x.价.to_numpy(), x.滑点.to_numpy(), x.规费.to_numpy(), x.现金后.to_numpy()):
        new = pos + q
        if pos == 0:
            t0, cash, cost, e0 = (d, m), 0.0, 0.0, 0.0
        if pos != 0 and new * pos < 0:  # 翻仓：先按比例算平掉那段
            k = abs(pos) / abs(q)
            out.append((cash + pos * p, cost + (s + f) * k, t0, (d, m), e0))
            t0, cash, cost, e0 = (d, m), -new * p, (s + f) * (1 - k), abs(new) * p
        else:
            cash -= q * p
            cost += s + f
            e0 = max(e0, abs(new) * p)
            if abs(new) < 1e-9:
                out.append((cash, cost, t0, (d, m), e0))
                new = 0.0
        pos = new
    if not out:
        return None
    a = pd.DataFrame(out, columns=["毛利", "成本", "开", "平", "本金"])
    a["分钟"] = [(b[1] - o[1]) if o[0] == b[0] else np.nan for o, b in zip(a.开, a.平)]
    a["天"] = [(b[0] - o[0]) / np.timedelta64(1, "D") for o, b in zip(a.开, a.平)]
    return a


def trade_stats(L, leg, years):
    a = pieces(L, leg)
    if a is None:
        return {}
    r = (a.毛利 - a.成本) / a.本金
    w = r > 0
    return {"段数": len(a), "段/年": len(a) / years, "段胜率": w.mean(), "段赔率": r[w].mean() / -r[~w].mean(), "每段毛利bp": a.毛利.sum() / a.本金.sum() * 1e4, "每段净利bp": (a.毛利 - a.成本).sum() / a.本金.sum() * 1e4, "成本占毛利": a.成本.sum() / a.毛利.sum() if a.毛利.sum() > 0 else np.nan, "持仓中位分钟": a.分钟.median() if leg == 0 else np.nan, "持仓中位天": a.天.median() if leg else np.nan, "单子/年": (L.腿 == leg).sum() / years}


def zero_at(xs, ys):
    """收益随成本下降，算到 0 的成本；网格里都不为负就写 >10。"""
    if ys[0] <= 0:
        return 0.0
    for a, b, p, q in zip(xs, xs[1:], ys, ys[1:]):
        if q <= 0:
            return a + (b - a) * p / (p - q)
    return 10.0


def scaled(s, o, target, bp, start):
    """波动率目标：份额＝目标÷过去 60 天自己这套策略的实际波动（只用昨天以前），最多 4 倍，等效总敞口不超 1.9。"""
    r0 = E.run([s], bp=bp, start=start, **o)[0].r
    v = r0.rolling(60, min_periods=20).std().shift() * 252 ** .5
    f = (target / v).clip(0, 4).reindex(M.cal()[0]).fillna(0.0).to_numpy()
    return E.run([s], f=f[None], bp=bp, start=start, gcap=1.9, **o)[0]


def quick(T, b):
    """只算几个数，成本网格用。"""
    r, f = T.r.to_numpy(), M.riskfree().reindex(T.index).to_numpy()
    x, y, e = r - f, b.to_numpy() - f, np.cumprod(1 + r)
    k = np.cov(x, y)[0, 1] / y.var(ddof=1)
    n = len(r) / 252
    return {"年化": e[-1] ** (1 / n) - 1, "夏普": x.mean() / x.std(ddof=1) * 252 ** .5, "回撤": (1 - e / np.maximum(np.maximum.accumulate(e), 1)).max(), "阿尔法": (x - k * y).mean() * 252, "换手": (T[["日内成交额", "波段成交额", "短债成交额"]].sum(axis=1).to_numpy() / np.r_[1e4, T.nav.to_numpy()[:-1]]).sum() / n}


def one(s, main):
    st = M.start_of(s)
    b = E.hold(s)[st:]
    rows, daily = [], {}
    q = E.stats(b)
    rows.append({"标的": s, "版本": "T01", "成本": "主", **q})
    daily[f"{s}|T01"] = b
    f = M.riskfree()
    for t, o in T.items():
        X, p, L = E.run([s], bp=main, start=st, log=True, **o)
        q = E.stats(X.r, X, b)
        n0 = X.nav.shift().fillna(1e4)
        y = q["年数"]
        q |= {"日内贡献": (p[:, 0, 0] / n0).sum() / y, "日内成本": (p[:, 0, 2] / n0).sum() / y, "波段贡献": (p[:, 0, 1] / n0).sum() / y, "波段成本": (p[:, 0, 3] / n0).sum() / y, "短债贡献": (X.短债毛利 / n0).sum() / y, "利息": (X.利息 / n0).sum() / y, "没成交的单": X.没成交的单.sum()}
        if t in ("T03", "T04", "T05", "T06", "T07"):
            q |= trade_stats(L, 0, y)
        elif t in ("T08", "T09", "T10", "T11", "T12"):
            q |= trade_stats(L, 1, y)
        rows.append({"标的": s, "版本": t, "成本": "主", **q})
        daily[f"{s}|{t}"] = X.r
        g = {}
        for c in GRID:
            Y = E.run([s], bp=float(c), start=st, **o)[0]
            z = quick(Y, b)
            g[c] = (z["年化"], z["夏普"])
            rows.append({"标的": s, "版本": t, "成本": f"{c}bp", **{k: z[k] for k in ("年化", "夏普", "回撤", "阿尔法", "换手")}})
            if c in (0, 1):
                daily[f"{s}|{t}|{c}bp"] = Y.r
        two = {k: tuple(np.array(v) * 2) for k, v in main.items()} if isinstance(main, dict) else main * 2
        Y = E.run([s], bp=two, start=st, fee=6e-5, **o)[0]
        z = quick(Y, b)
        rows.append({"标的": s, "版本": t, "成本": "主×2", **{k: z[k] for k in ("年化", "夏普", "回撤", "阿尔法", "换手")}})
        rows[-(len(GRID) + 2)] |= {"盈亏平衡成本bp": zero_at(GRID, [g[c][0] for c in GRID]), "夏普赢过持有的成本上限bp": zero_at(GRID, [g[c][1] - rows[0]["夏普"] for c in GRID])}
        if t in ("T04", "T05", "T08", "T13", "T14", "T15", "T16"):
            Y = E.run([s], bp=main, start=st, cap=1.0, mult=1.0, **o)[0]
            z = E.stats(Y.r, Y, b)
            rows.append({"标的": s, "版本": t, "成本": "无杠杆", **{k: z[k] for k in ("年化", "夏普", "回撤", "波动", "阿尔法", "换手", "最大等效倍")}})
        if t in ("T04", "T08", "T15", "T16"):
            for v in M.CFG["vol_targets"]:
                Y = scaled(s, o, v, main, st)
                z = E.stats(Y.r, Y, b)
                rows.append({"标的": s, "版本": t, "成本": f"目标波动{v:.0%}", **{k: z[k] for k in ("年化", "夏普", "回撤", "波动", "阿尔法", "换手", "最大等效倍")}})
    # T02：把长期持有调到和 T15 一样的波动（事后的尺子，只用来比）
    fr = f.reindex(b.index)
    k = daily[f"{s}|T15"].std() / b.std()
    m = fr + k * (b - fr)
    rows.insert(1, {"标的": s, "版本": "T02", "成本": "主", **E.stats(m), "持有比例": k})
    daily[f"{s}|T02"] = m
    return rows, daily


if __name__ == "__main__":
    main = 1.0 if "1bp" in sys.argv else E.measured()
    syms = [s for s in M.SYMS if (M.CK / f"px_{s}.npz").exists()] if "part" in sys.argv else M.SYMS
    E.run(["QQQ"], log=True)
    rows, daily = [], {}
    with ProcessPoolExecutor(3) as p:
        for a, b in p.map(one, syms, [main] * len(syms)):
            rows += a
            daily |= b
    t = pd.DataFrame(rows)
    t.insert(1, "类别", t.标的.map(M.GROUP))
    t.insert(3, "名称", t.版本.map(NAME))
    t.to_csv(RAW / "c2_transfer.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily).astype("float32").to_parquet(RAW / "c2_daily.parquet")
    x = t[t.成本 == "主"]
    for c in ("年化", "夏普", "回撤", "阿尔法t"):
        print(c, "\n", x.pivot(index="标的", columns="版本", values=c).reindex(syms).round(2).to_string())
