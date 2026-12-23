"""第 1、5 项：44 只 ETF（另加用 TQQQ 成交的 QQQ!）用修正版引擎重算每日收益，四种成本口径分开。约 2 分钟。
写 results/c2_daily.parquet（检验、组合都读它）、cross_stats.csv、cross_costs.parquet（每天滑点、规费、利息占前一日净值）。"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import boot
from boot import E, M, OUT
from c2_transfer import NAME, T

COST = {"报价＋规费": dict(), "零滑点＋规费": dict(bp=0.0), "零滑点＋零规费": dict(bp=0.0, fee=0.0), "只有滑点": dict(fee=0.0)}
KEY = ("T04", "T05", "T08", "T13", "T14", "T15", "T16")  # 正式检验用到的几套，四种成本都跑


def one(s):
    k, legs = s.strip("!"), E.FIRST if s == "QQQ!" else {}
    st = M.start_of(k)
    b = E.hold(k)[st:]
    rows, daily, cost = [{"标的": s, "版本": "T01", "成本": "—", **E.stats(b)}], {f"{s}|T01": b}, {}
    for t, o in T.items():
        for c, x in COST.items():
            if c != "报价＋规费" and t not in KEY:
                continue
            X = E.run([k], start=st, legs=legs, **({"bp": E.measured()} | x | o))[0]
            n0 = X.nav.shift().fillna(1e4)
            fee, slip = X.规费.sum(), X.滑点.sum()
            assert (fee == 0) == ("零规费" in c or c == "只有滑点") and (slip == 0) == ("零滑点" in c), (s, t, c)
            q = E.stats(X.r, X, b)
            rows.append({"标的": s, "版本": t, "成本": c, **q, "滑点/年": (X.滑点 / n0).mean() * 252, "规费/年": (X.规费 / n0).mean() * 252, "融资利息/年": (X.利息 / n0).mean() * 252, "作废的单": X.作废的单.sum(), "补平的单": X.补平的单.sum(), "残留过夜天数": (X.收盘残留日内倍 > 0).sum(), "最大残留倍": X.收盘残留日内倍.max()})
            daily[f"{s}|{t}" + ("" if c == "报价＋规费" else f"|{c}")] = X.r
            if t in KEY and c == "报价＋规费":
                for a in ("滑点", "规费", "利息"):
                    cost[f"{s}|{t}|{a}"] = X[a] / n0
        if t in KEY:  # 原版引擎，同一口径，看修正改了多少
            X = E.run([k], start=st, legs=legs, bp=E.measured(), fix=False, **o)[0]
            rows.append({"标的": s, "版本": t, "成本": "报价＋规费（原版引擎）", **E.stats(X.r, X, b), "按估值价成交": X.没成交的单.sum()})
    return rows, daily, cost


if __name__ == "__main__":
    E.run(["QQQ"], log=True)
    with ProcessPoolExecutor(3) as p:
        got = list(p.map(one, M.SYMS + ["QQQ!"]))
    t = pd.DataFrame([r for g in got for r in g[0]])
    t.insert(1, "类别", t.标的.str.strip("!").map(M.GROUP))
    t.insert(3, "名称", t.版本.map(NAME))
    boot.save(t, "cross_stats")
    pd.DataFrame({k: v for g in got for k, v in g[1].items()}).astype("float32").to_parquet(OUT / "c2_daily.parquet", compression="zstd")
    pd.DataFrame({k: v for g in got for k, v in g[2].items()}).astype("float32").to_parquet(OUT / "cross_costs.parquet", compression="zstd")
    a = t[t.成本 == "报价＋规费（原版引擎）"].set_index(["标的", "版本"])
    z = t[t.成本 == "报价＋规费"].set_index(["标的", "版本"]).loc[a.index]
    d = pd.DataFrame({"按估值价成交": a.按估值价成交, "年化变化": z.年化 - a.年化, "夏普变化": z.夏普 - a.夏普, "回撤变化": z.回撤 - a.回撤, "残留过夜天数": z.残留过夜天数, "最大残留倍": z.最大残留倍})
    x = d.xs("T16", level="版本").sort_values("按估值价成交", ascending=False)
    print(x.head(20).round(4).to_string(), "\n", d.groupby("版本")[["按估值价成交", "残留过夜天数"]].sum(), "\n", d.夏普变化.describe())
