"""QQQ 期权策略，用真实成交价（Alpaca，2024 年 1 月起，数据由 cache/us/opt_*.pkl|parquet 提供）。
隔夜的：每周最后一个交易日开仓，拿到 7、28、84 天后到期，按到期日收盘结算。行权价按 VXN 算出的标准差倍数 z 选。
当天到期的：10:00 开仓拿到收盘；另把 QQQ 日内策略改成买期权。
每条腿成本：每股 0.02 美元加权利金的 1%。真实数据太短，隔夜的另用 VXN 建模回到 2001 年，看大跌时怎么样。
python options.py           2025 年 6 月以前，加 2001 年起的模型
python options.py --final   再看 2025 年 7 月以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import day
import fx

FOLDER = fx.CACHE / "us"
SEALED = pd.Timestamp("2025-07-01")
# 每条腿：(正数买负数卖, C/P/S, z)。S 是正股
SETS = {
    "买平值认购": [(1, "C", 0)], "买虚值认购": [(1, "C", .5)], "买平值认沽": [(1, "P", 0)], "买跨式": [(1, "C", 0), (1, "P", 0)], "买宽跨式0.5": [(1, "C", .5), (1, "P", -.5)], "买宽跨式1": [(1, "C", 1), (1, "P", -1)],
    "备兑0.5": [(1, "S", 0), (-1, "C", .5)], "备兑1": [(1, "S", 0), (-1, "C", 1)], "正股加保险0.5": [(1, "S", 0), (1, "P", -.5)], "正股加保险1": [(1, "S", 0), (1, "P", -1)],
    "卖认沽0": [(-1, "P", 0)], "卖认沽0.5": [(-1, "P", -.5)], "卖认沽1": [(-1, "P", -1)], "卖认沽价差0.5/1.5": [(-1, "P", -.5), (1, "P", -1.5)], "卖认沽价差1/2": [(-1, "P", -1), (1, "P", -2)],
    "卖认购价差0.5/1.5": [(-1, "C", .5), (1, "C", 1.5)], "卖认购价差1/2": [(-1, "C", 1), (1, "C", 2)], "买认购价差0/1": [(1, "C", 0), (-1, "C", 1)], "买认沽价差0/1": [(1, "P", 0), (-1, "P", -1)],
    "铁鹰1/2": [(-1, "P", -1), (1, "P", -2), (-1, "C", 1), (1, "C", 2)], "铁鹰0.5/1.5": [(-1, "P", -.5), (1, "P", -1.5), (-1, "C", .5), (1, "C", 1.5)], "铁蝶0/1": [(-1, "P", 0), (1, "P", -1), (-1, "C", 0), (1, "C", 1)],
    "卖跨式": [(-1, "C", 0), (-1, "P", 0)], "卖宽跨式1": [(-1, "C", 1), (-1, "P", -1)],
}


TODAY = ["铁鹰0.5/1.5", "卖认购价差1/2"]  # 当天到期的，2025 年 6 月以前每条腿 0.02 美元成本后 α 的 t 超过 2 的全部


def paid(cp, spot, k):
    return np.maximum(spot - k, 0) if cp == "C" else np.maximum(k - spot, 0)


def black(cp, s, k, t, v, r):
    a = (np.log(s / k) + (r + v * v / 2) * t) / (v * t ** .5)
    b = a - v * t ** .5
    return s * norm.cdf(a) - k * np.exp(-r * t) * norm.cdf(b) if cp == "C" else k * np.exp(-r * t) * norm.cdf(-b) - s * norm.cdf(-a)


def profit(legs, price, strike, s0, s1, cents=0.02, part=0.01):
    """一组腿每 1 美元名义的到期盈亏。price、strike 按 (C/P, z) 取。"""
    out = 0
    for side, cp, z in legs:
        if cp == "S":
            out = out + side * (s1 - s0)
        else:
            p = price[cp, z]
            out = out + side * (paid(cp, s1, strike[cp, z]) - p) - cents - part * p
    return out / s0


def stats(x, base, lags, per):
    """x、base：每期盈亏和同期 QQQ 涨跌。per 是一年能不重叠地做几期。α 是扣掉跟着大盘涨跌的部分，t 按重叠期数修正。"""
    ok = x.notna() & base.notna()
    x, base = x[ok], base[ok]
    if len(x) < 15:
        return {}
    beta = np.cov(x, base)[0, 1] / base.var()
    alpha = x.mean() - beta * base.mean()
    e = (x - x.mean() - beta * (base - base.mean())).to_numpy()
    var = e @ e + 2 * sum((1 - k / (lags + 1)) * e[k:] @ e[:-k] for k in range(1, lags + 1))
    fall = (x.cumsum().cummax() - x.cumsum()).max()
    return {"期数": len(x), "年化": x.mean() * per, "夏普": x.mean() / x.std() * per ** .5, "β": beta, "α年化": alpha * per, "αt": alpha * len(x) / var ** .5, "最惨一期": x.min(), "回撤": fall / (lags + 1), "胜率": (x > 0).mean()}


def spot():
    z = pd.read_pickle(FOLDER / "QQQ.pkl")["c"]
    return z.groupby(z.index.normalize().tz_localize(None)).last()


def overnight():
    """真实价格的每周盈亏：{(名字, 天数): 序列}，还有隐含波动率相对 VXN 的倍数。"""
    q, plan, bars = spot(), pd.read_pickle(FOLDER / "opt_plan.pkl"), pd.read_parquet(FOLDER / "opt_day.parquet")
    bars["d"] = bars.t.dt.normalize().dt.tz_localize(None)
    plan = plan.merge(bars[["s", "d", "c"]], on=["s", "d"], how="left").drop_duplicates(["d", "n", "z", "cp"])
    vix, r = series("VXNCLS").reindex(q.index, method="ffill") / 100, series("DGS3MO").reindex(q.index, method="ffill") / 100
    out, base, smile = {}, {}, {}
    for n, x in plan.groupby("n"):
        p, k = x.pivot(index="d", columns=["cp", "z"], values="c"), x.pivot(index="d", columns=["cp", "z"], values="K")
        s0, s1 = q[p.index], q.reindex(x.groupby("d").e.first()).set_axis(p.index)
        base[n] = s1 / s0 - 1
        for name, legs in SETS.items():
            out[name, n] = profit(legs, p, k, s0, s1)
        grid = np.linspace(.03, 1.5, 295)
        for z in (-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2):  # 用虚值那边反推波动率
            cp = "C" if z >= 0 else "P"
            t = (x.groupby("d").e.first() - p.index).dt.days / 365
            m = np.array([np.interp(p[cp, z].iloc[i], black(cp, s0.iloc[i], k[cp, z].iloc[i], t.iloc[i], grid, r[p.index[i]]), grid) for i in range(len(p))])
            smile[n, z] = np.nanmedian(m / vix[p.index])
    return out, base, smile


def series(name):
    return pd.to_numeric(pd.read_csv(fx.CACHE / "long" / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()


def modelled(smile):
    """2001 年起：纳指 100 加 VXN，按真实数据量出来的微笑定价。"""
    q, vix, rate = series("NASDAQ100"), series("VXNCLS"), series("DGS3MO")
    q = q[q.index >= vix.index[0]]
    days = q.index
    week = pd.Series(days, days).groupby(days.to_period("W")).last()
    v, r = (x.reindex(days, method="ffill") / 100 for x in (vix, rate))
    out, base = {}, {}
    for n in (7, 28, 84):
        d = pd.DatetimeIndex(week[week + pd.Timedelta(days=n + 4) <= days[-1]])
        e = days[days.searchsorted(d + pd.Timedelta(days=n), side="right") - 1]
        s0, s1, vol, rr = (pd.Series(x, d) for x in (q[d].to_numpy(), q[e].to_numpy(), v[d].to_numpy(), r[d].to_numpy()))
        k = {(cp, z): s0 * np.exp(z * vol * (n / 365) ** .5) for cp in "CP" for z in (-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2)}
        p = {(cp, z): black(cp, s0, x, n / 365, vol * smile[n, z], rr) for (cp, z), x in k.items()}
        base[n] = s1 / s0 - 1
        for name, legs in SETS.items():
            # 指数点位比 QQQ 大约高 40 倍，成本按比例放大
            out[name, n] = profit(legs, p, k, s0, s1, cents=0.02 / 500 * s0)
    return out, base


def zero(cents=0.02):
    """当天到期：{名字: 每天盈亏（占名义）}，基准是 10:00 到收盘的 QQQ。日内策略那几条是占权利金的收益，另存。"""
    plan, bars = pd.read_pickle(FOLDER / "opt0_plan.pkl"), pd.read_parquet(FOLDER / "opt_min.parquet")
    m = bars.t.dt.hour * 60 + bars.t.dt.minute - 570
    bars = bars.assign(m=m)[(m >= 0) & (m < 390)]
    close = bars.pivot_table(index="s", columns="m", values="c").reindex(columns=range(390)).ffill(axis=1)
    opened = bars.pivot_table(index="s", columns="m", values="o").reindex(columns=range(390))
    fill = opened.where(opened.notna(), close.shift(axis=1))  # 该分钟第一笔成交，没有就用之前最近的
    d = day.Day("QQQ", "2023-12-01", "2026-12-23")
    where = {t: i for i, t in enumerate(d.days)}
    x = plan[plan.m == "fix"]
    x = x.assign(p=[fill.at[s, 30] if s in fill.index else np.nan for s in x.s]).drop_duplicates(["d", "z", "cp"])
    p, k = x.pivot(index="d", columns=["cp", "z"], values="p"), x.pivot(index="d", columns=["cp", "z"], values="K")
    i = [where[t] for t in p.index]
    s0, s1 = pd.Series(d.o[i, 30], p.index), pd.Series(d.c[i, -1], p.index)
    out = {n: profit(legs, p, k, s0, s1, cents) for n, legs in SETS.items()}
    want = np.nan_to_num(day.rules(d)["噪音区突破 30分"])
    rows = []
    for t, a, off, s in plan[plan.m != "fix"][["d", "m", "z", "s"]].itertuples(index=False):
        row = want[where[t]]
        end = next((j for j in range(a + 1, 389) if row[j] != row[a]), None)
        if s not in fill.index:
            continue
        buy, sell = fill.at[s, a + 1], close.at[s, 389] if end is None else fill.at[s, end + 1]
        rows.append((t, off, buy, sell, (sell - buy - 2 * cents - .01 * (buy + sell)) / (buy + cents), row[a] * ((d.c[where[t], -1] if end is None else d.o[where[t], end + 1]) / d.o[where[t], a + 1] - 1)))
    return out, s1 / s0 - 1, pd.DataFrame(rows, columns=["d", "off", "buy", "sell", "ret", "stock"]).dropna()


def table(out, base, part):
    rows = {f"{k[0]} {k[1]}天" if isinstance(k, tuple) else k: stats(part(x), part(base[k[1]] if isinstance(k, tuple) else base), {7: 0, 28: 3, 84: 11}[k[1]] if isinstance(k, tuple) else 0, 365 / k[1] if isinstance(k, tuple) else 252) for k, x in out.items()}
    return pd.DataFrame(rows).T.sort_values("αt", ascending=False).round(3)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    real, base, smile = overnight()
    print("隐含波动率是 VXN 的几倍\n", pd.Series(smile).unstack().round(2).to_string())
    long, lbase = modelled(smile)
    late = "--final" in sys.argv
    part = (lambda x: x[x.index >= SEALED]) if late else (lambda x: x[x.index < SEALED])
    a, b = table(real, base, part), table(long, lbase, lambda x: x)
    print("\n隔夜，真实价格" + ("（2025 年 7 月以后）" if late else "（2025 年 6 月以前）") + "，右边是 2001 年起的模型\n", a.join(b[["年化", "夏普", "α年化", "αt", "最惨一期", "回撤"]], rsuffix="·模型").to_string())
    out, today, trades = zero()
    print("\n当天到期，10:00 开仓\n", table(out, today, part).to_string())
    trades = trades[(trades.d >= SEALED) == late]
    print("\nQQQ 日内策略改买期权（收益占权利金，off 正数为虚值几美元）")
    print(trades.groupby("off").agg(笔数=("ret", "size"), 平均=("ret", "mean"), t=("ret", lambda r: r.mean() / r.std() * len(r) ** .5), 胜率=("ret", lambda r: (r > 0).mean()), 权利金=("buy", "median"), 正股平均=("stock", "mean")).round(4).to_string())
