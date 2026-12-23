"""问题02、03：把真实买卖报价变成成本。唯一的成本来源：configs/cost_model.json（报告、表格、看板、前向都读它）。
成本＝下单后 5 秒按对手价成交，比回测用的“那一分钟开盘价”贵多少（价差的一半＋这几秒的价格移动）。标准误、区间按交易日整块重抽。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SEED, SYMS, UNI, US  # noqa
from quotes3 import SEC, VER, orders  # noqa

days = M.cal()[0]
q = pd.read_csv(US / "phase3_quotes.csv")
q = q[q.代码 != "无"].drop_duplicates(["键", "代码", "秒"])
all_ = len(q)
q["半价差bp"] = (q.卖价 - q.买价) / (q.卖价 + q.买价) * 1e4
bad = (q.买价 <= 0) | (q.卖价 <= q.买价) | (q.半价差bp > 100)
q = q[~bad].copy()
q["日期"] = pd.to_datetime(q.日期)
i = days.get_indexer(q.日期)
q["成交价"] = np.nan
for s in q.代码.unique():
    k = (q.代码 == s).to_numpy()
    q.loc[k, "成交价"] = E.px(s)["o"][i[k], q.分钟.to_numpy()[k]]
q["中间价"] = (q.买价 + q.卖价) / 2
off = (q.中间价 / q.成交价 - 1).abs() > .05  # 和分钟线差 5% 以上：复权或错价，不用
print("报价行", all_, "剔除坏报价", int(bad.sum()), "剔除对不上分钟线的", int(off.sum()), q[off].代码.value_counts().to_dict())
q = q[~off]


def kind(L):
    a, b, late = L.原仓.abs(), L.目标.abs(), L.成交分钟 == 389
    x = np.where(L.腿 == 0, np.where(late, "15:59日内强平", np.where(L.原仓 == 0, "开仓", np.where(L.原仓 * L.目标 < 0, "多空反转", np.where(L.目标 == 0, "平仓", np.where(b > a, "加仓", "减仓"))))), np.where(L.成交分钟 == 381, "15:51波段调仓", "15:59补波段"))
    return x


ret, vix = E.hold("QQQ"), pd.to_numeric(pd.read_csv(M.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(days, method="ffill")
wild, hot = set(days[(ret.abs() > .03) | (vix > 35)]), set(days[vix.shift() > vix.quantile(.8)])
O = {}
for v in VER:
    L = orders(v)
    L["类"] = kind(L)
    L["金额"] = L.股数.abs() * L.价
    nav = E.run(["QQQ"], **({"legs": E.FIRST} | VER[v]))[0].nav.shift().fillna(1e4)
    L["占本金"] = L.金额 / nav.reindex(L.日期).to_numpy()
    O[v] = L
rng = np.random.default_rng(SEED)


def ci(x, d, w, n=2000):
    """按日整块重抽的 95% 区间和标准误（比率估计）。"""
    g = pd.DataFrame({"a": x * w, "b": w}).groupby(d).sum().to_numpy()
    k = rng.integers(0, len(g), (n, len(g)))
    z = g[k].sum(1)
    z = z[:, 0] / z[:, 1]
    return z.std(), *np.quantile(z, [.025, .975])


def line(z, **tag):
    x, one = z.成本.to_numpy(), np.ones(len(z))
    se, lo, hi = ci(x, z.日期.to_numpy(), one)
    se2, lo2, hi2 = ci(x, z.日期.to_numpy(), z.金额.to_numpy())
    return tag | {"样本": len(z), "天数": z.日期.nunique(), "按单平均": x.mean(), "标准误": se, "低95": lo, "高95": hi, "按金额平均": np.average(x, weights=z.金额), "金额口径标准误": se2, "金额口径低95": lo2, "金额口径高95": hi2, "按占本金平均": np.average(x, weights=z.占本金), "中位": np.median(x), "P75": np.quantile(x, .75), "P90": np.quantile(x, .9), "P95": np.quantile(x, .95), "P99": np.quantile(x, .99), "平均半价差": z.半价差bp.mean(), "中位半价差": z.半价差bp.median(), "平均价格移动": z.移动.mean(), "对手盘够不够（按 1 万本金下单量）": (z.对手量 >= z.股数.abs()).mean()}


def join(v, s, sec=5):
    L = O[v][O[v].代码 == s]
    a = q[(q.代码 == s) & (q.秒 == sec) & (q.键.str[0] != "X")]
    z = L.merge(a, left_on=["日期", "成交分钟"], right_on=["日期", "分钟"], suffixes=("", "_q"))
    z = z[z.成交价.notna()].copy()
    g = np.sign(z.股数)
    z["成本"] = g * (np.where(g > 0, z.卖价, z.买价) / z.成交价 - 1) * 1e4
    z["移动"] = g * (z.中间价 / z.成交价 - 1) * 1e4
    z["对手量"] = np.where(g > 0, z.卖量, z.买量) * np.where(z.日期 >= "2025-11-03", 1, 100)  # 2025-11-03 起报价量按股计，以前按手
    return z


rows, dly = [], []
PAIR = [("B+", "TQQQ"), ("A2", "TQQQ"), ("B", "QQQ"), ("A2-QQQ", "QQQ"), ("B+", "QQQM"), ("A2", "QQQM"), ("B+", "SGOV"), ("A2", "SGOV")]
for v, s in PAIR:
    z = join(v, s)
    nor = z[z.成交分钟 < 381] if s in ("TQQQ", "QQQ") else z[z.成交分钟 == 381]
    rows.append(line(z[z.成交分钟 < 389] if s in ("TQQQ", "QQQ") else z, 版本=v, 代码=s, 类="盘中合计（不含15:59）" if s in ("TQQQ", "QQQ") else "合计"))
    for k, g in z.groupby("类"):
        if len(g) > 9:
            rows.append(line(g, 版本=v, 代码=s, 类=k))
    if s in ("TQQQ", "QQQ"):
        vol = pd.Series(E.px(s)["v"][days.get_indexer(z.日期), z.成交分钟.astype(int)] * z.价.to_numpy(), z.index)
        for k, m in {"异常行情（QQQ 涨跌超3%或 VIX>35）": z.日期.isin(wild), "高波动日（VIX 前两成）": z.日期.isin(hot), "低流动性分钟（成交额最低一成）": vol <= vol.quantile(.1), **{f"{a}–{b}年": z.日期.dt.year.between(a, b) for a, b in ((2016, 2018), (2019, 2021), (2022, 2024), (2025, 2026))}, "买": z.股数 > 0, "卖": z.股数 < 0, "上午10–12点": z.成交分钟.between(30, 149), "中午12–14点": z.成交分钟.between(150, 269), "下午14–15:50": z.成交分钟.between(270, 380)}.items():
            rows.append(line(z[m & (z.成交分钟 < 389)], 版本=v, 代码=s, 类=k))
        for sec in SEC:
            for nm, m in (("盘中", lambda y: y.成交分钟 < 389), ("15:59", lambda y: y.成交分钟 == 389)):
                y = join(v, s, sec)
                y = y[m(y)]
                se, lo, hi = ci(y.成本.to_numpy(), y.日期.to_numpy(), np.ones(len(y)))
                dly.append({"版本": v, "代码": s, "时段": nm, "延迟秒": sec, "样本": len(y), "平均成本": y.成本.mean(), "标准误": se, "低95": lo, "高95": hi, "平均半价差": y.半价差bp.mean()})
C = pd.DataFrame(rows)
C.to_csv(RAW / "p2_costs.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(dly).to_csv(RAW / "p2_delay.csv", index=False, encoding="utf-8-sig")
# 每单原始成本留一份（不含报价原文）给画图
pd.concat([join(v, s).assign(版本=v)[["版本", "代码", "日期", "成交分钟", "类", "成本", "半价差bp", "移动", "金额"]] for v, s in PAIR]).to_parquet(RAW / "p2_orders.parquet")
# 普通 ETF：同一批随机时刻的半价差；价格移动只在“那一刻这只真有单”的样本上量，全部标的合起来按各自波动折算
x = q[(q.键.str[0] == "X") & (q.秒 == 5)].copy()
sgn = {}
for s in x.代码.unique():
    if s in GROUP:
        L = E.run([s], bills=False, start=M.start_of(s), log=True)[2]
        L = L[L.腿 == 0].groupby(["日期", "成交分钟"]).股数.sum()
        sgn[s] = np.sign(L)
x = x[x.代码.isin(GROUP) | x.代码.isin([s for v in UNI["leveraged"].values() for s in v])]
key = pd.MultiIndex.from_arrays([x.日期, x.分钟])
x["向"] = 0.0
for s, L in sgn.items():
    k = (x.代码 == s).to_numpy()
    x.loc[k, "向"] = L.reindex(key[k]).fillna(0).to_numpy()
sd = {s: E.hold(s)["2016-04-01":].std() for s in x.代码.unique()}
x["移动"] = x.向 * (x.中间价 / x.成交价 - 1) * 1e4 / x.代码.map(sd) / 100  # 每 1% 日波动折多少 bp
g = x[(x.向 != 0) & x.移动.notna()].copy()
g = g[g.移动.abs() < g.移动.abs().quantile(.999)]
D = {}
for nm, m in (("normal", g.分钟 < 389), ("flat_1559", g.分钟 == 389)):
    y = g[m]
    se, lo, hi = ci(y.移动.to_numpy(), y.日期.to_numpy(), np.ones(len(y)))
    D[nm] = (y.移动.mean(), se, lo, hi, len(y))
print("价格移动（每 1% 日波动多少 bp）", D)
X, model, high, low = [], {}, {}, {}
for s in sorted(x.代码.unique(), key=lambda s: (s not in GROUP, list(GROUP).index(s) if s in GROUP else 99, s)):
    y = x[x.代码 == s]
    v = sd[s] * 100
    r = {"代码": s, "样本": len(y), "天数": y.日期.nunique()}
    b, hh, ll = {}, {}, {}
    for c, m in (("normal", y.分钟 < 381), ("swing_1551", y.分钟 == 381), ("flat_1559", y.分钟 == 389)):
        h = y[m].半价差bp
        se, lo, hi = ci(h.to_numpy(), y[m].日期.to_numpy(), np.ones(len(h)))
        mv = D["flat_1559" if c == "flat_1559" else "normal"]
        b[c], hh[c], ll[c] = h.mean() + max(mv[0], 0) * v, hi + max(mv[3], 0) * v, lo + max(mv[2], 0) * v
        r |= {f"半价差 {c}": h.mean(), f"半价差中位 {c}": h.median(), f"半价差P95 {c}": h.quantile(.95), f"成本 {c}": b[c], f"成本高95 {c}": hh[c]}
    for a, z in ((2016, 2018), (2019, 2021), (2022, 2024), (2025, 2026)):
        r[f"半价差 {a}–{z}"] = y[y.日期.dt.year.between(a, z)].半价差bp.mean()
    r["对手盘中位（万美元）"] = (np.minimum(y.买量, y.卖量) * np.where(y.日期 >= "2025-11-03", 1, 100) * y.中间价).median() / 1e4
    X.append(r)
    model[s], high[s], low[s] = b, hh, ll
pd.DataFrame(X).to_csv(RAW / "p2_etf_spreads.csv", index=False, encoding="utf-8-sig")
# 主策略四只用自己真实下单时刻量的；日内按金额加权（和 1% 本金亏多少对得上），波段、短债按单平均
g = C.set_index(["版本", "代码", "类"])
for s, v in (("TQQQ", "B+"), ("QQQ", "B")):
    a, b = g.loc[(v, s, "盘中合计（不含15:59）")], g.loc[(v, s, "15:59日内强平")]
    k = g.loc[("B+", "QQQM", "合计")]
    for d, c, e in ((model, "按金额平均", "按金额平均"), (high, "金额口径高95", "金额口径高95"), (low, "金额口径低95", "金额口径低95")):
        d[s] = {"normal": a[c], "swing_1551": a[c], "flat_1559": b[e]}
for s in ("QQQM", "SGOV"):
    a = g.loc[("B+", s, "合计")]
    for d, c in ((model, "按单平均"), (high, "高95"), (low, "低95")):
        d[s] = dict.fromkeys(("normal", "swing_1551", "flat_1559"), a[c])
a2 = {}
for s, v in (("TQQQ", "A2"), ("QQQ", "A2-QQQ")):
    a, b = g.loc[(v, s, "盘中合计（不含15:59）")], g.loc[(v, s, "15:59日内强平")]
    a2[s] = {"normal": a.按金额平均, "swing_1551": a.按金额平均, "flat_1559": b.按金额平均}
rd = lambda d: {k: {c: round(float(max(z, 0)), 3) for c, z in v.items()} for k, v in d.items()}
(HERE / "configs/cost_model.json").write_text(json.dumps({"生成": "scripts/c0_costs.py，读 cache/us/phase3_quotes.csv", "口径": "每边、每 1 美元真实成交金额的 bp；下单后 5 秒按对手价；normal 盘中，swing_1551 是 15:51 那一分钟，flat_1559 是 15:59 那一分钟。TQQQ、QQQ 按成交金额加权；其他 ETF＝半价差＋按波动折算的价格移动", "样本截止": str(q.日期.max().date()), "bp": rd(model), "bp_high": rd(high), "bp_low": rd(low), "bp_A2自己的单": rd(a2)}, ensure_ascii=False, indent=1))
print(C[["版本", "代码", "类", "样本", "天数", "按单平均", "标准误", "按金额平均", "金额口径低95", "金额口径高95", "中位", "P95", "平均半价差", "平均价格移动"]].round(3).to_string())
print(pd.DataFrame(dly).round(3).to_string())
print(pd.DataFrame(X)[["代码", "样本", "半价差 normal", "半价差 swing_1551", "半价差 flat_1559", "成本 normal", "成本 flat_1559", "半价差 2025–2026", "对手盘中位（万美元）"]].round(2).to_string())
