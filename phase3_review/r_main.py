"""第 1、2、12 项和“别只跟 QQQ 比”：主版本修正前后、上下情景、全程和共同区间、多把尺子、平不掉的隔夜风险、1986 年起的波段。约 1 分钟。"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import boot
from boot import COMMON, E, FULL, M, OUT, RAW3
from c6_portfolio import START, boot_sharpe  # noqa
from r_port import diff

Q = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}
RUN = {"B+": dict(legs=E.FIRST), "A2": dict(legs=E.FIRST, thr=.4), "七成A2": dict(legs=E.FIRST, thr=.4, f=[.7]), "A2用QQQ": dict(legs=Q, thr=.4), "B（QQQ成交、无短债）": dict(legs=Q, bills=False)}
OLD_NAME = {"B+": "B+（TQQQ＋短债）", "A2": "A2（TQQQ＋短债）", "七成A2": "A2 只用七成本金（探索）", "A2用QQQ": "A2 配 QQQ（＋短债）", "B（QQQ成交、无短债）": "B（QQQ 成交）"}
days, rf, bp = M.cal()[0], M.riskfree(), E.measured()
SC = {"原版（按估值价补）": dict(fix=False), "修正·主（没成交就不成交，不超过那分钟全市场量）": {}, "修正·不限量": dict(part=0.0), "修正·参与率5%": dict(part=.05), "情景·按当时真实对手价和对手量成交": "报价", "情景·上（按当天最有利的价成交）": "上", "情景·下（按当天最不利的价成交）": "下", "压力·15:59的单都晚1分钟": dict(delay=1)}


def patch(how):
    """把 34 个缺成交的 SGOV 15:59 填上指定的价和量，只为算上下界；不写进主口径。"""
    t = pd.read_csv(OUT / "fallback_34.csv").query("版本=='B+'").set_index("日期")
    p = {k: v.copy() for k, v in E.px("SGOV").items()}
    d = M.table("SGOV", True)
    for day, r in t.iterrows():
        i, buy = days.get_loc(pd.Timestamp(day)), r.买卖 == "买"
        if how == "报价":
            if np.isnan(r.对手价):
                continue
            p["o"][i, 389], p["v"][i, 389] = r.对手价, r["对手量（股）"]
        else:
            p["o"][i, 389], p["v"][i, 389] = (np.nanmin(d["l"][i]) if buy == (how == "上") else np.nanmax(d["h"][i])), 1e6
    return p


def one(a):
    k, sc = a
    o = SC[sc]
    if isinstance(o, str):
        E._px["SGOV"], o = patch(o), {}
        E.block.cache_clear()
    T, _, L = E.run(["QQQ"], bp=bp, log=True, **RUN[k] | o)
    s = E.stats(T.r, T)
    n0 = T.nav.shift().fillna(1e4)
    return k, sc, T, {"版本": k, "情景": sc, **{c: s[c] for c in ("年化", "回撤", "夏普", "波动", "最大等效倍")}, "最差一天": T.r.min(), "最差一天日期": str(T.r.idxmin().date()), "最差隔夜盈亏": T.隔夜盈亏.min(), "最大隔夜等效倍": (T.收盘等效倍 + T.收盘残留日内倍).max(), "终值": T.nav.iloc[-1],
                      "按估值价成交的单": int(T.没成交的单.sum()), "收盘作废的单": int(T.作废的单.sum()), "部分成交次数": int(T.部分成交的单.sum()), "次日补平的单": int(T.补平的单.sum()), "日内仓过夜的天数": int((T.收盘残留日内倍 > 0).sum()), "规费/年": (T.规费 / n0).mean() * 252, "滑点/年": (T.滑点 / n0).mean() * 252, "融资利息/年": (T.利息 / n0).mean() * 252}, L


def mix(w, start=FULL):
    """每月第一个交易日调回比例。w：{日收益: 比例}"""
    R = pd.DataFrame({k: E.hold(k)[start:M.END] for k in w})
    mo, x, out = R.index.to_period("M"), np.array(list(w.values())), []
    for i, r in enumerate(R.to_numpy()):
        if i and mo[i] != mo[i - 1]:
            x = x.sum() * np.array(list(w.values()))
        a = x.sum()
        x = x * (1 + r)
        out.append(x.sum() / a - 1)
    return pd.Series(out, R.index)


def rulers(V):
    """多把尺子：不只跟 QQQ 比，先看自己赚不赚、跌多深、多久回本。"""
    top = E.stats(V["A2"])["回撤"]
    lo, hi = 0.0, 1.0
    for _ in range(25):  # 事后找出“和 A2 跌得一样深”的 QQQ 仓位
        m = (lo + hi) / 2
        lo, hi = (m, hi) if E.stats(mix({"QQQ": m, "SGOV": 1 - m}))["回撤"] < top else (lo, m)
    B = {"只拿短债（SGOV）": E.hold("SGOV")[FULL:M.END], "六成标普＋四成中期国债": mix({"SPY": .6, "IEF": .4}), "一直拿 SPY": E.hold("SPY")[FULL:M.END], "三分之二 QQQ＋短债": mix({"QQQ": 2 / 3, "SGOV": 1 / 3}), f"{lo:.0%} QQQ＋短债（和 A2 跌得一样深）": mix({"QQQ": lo, "SGOV": 1 - lo}), "一直拿 QQQ": E.hold("QQQ")[FULL:M.END]}
    V = V | B
    rows, pair = [], []
    q = B["一直拿 QQQ"]
    for k, r in V.items():
        for seg, a in (("全程 2016-02-01 起", FULL), ("共同 2016-10-03 起", COMMON)):
            x = r[a:]
            s, e = E.stats(x), (1 + x).cumprod()
            g = lambda y: (1 + x[y]).prod() - 1
            up = q.reindex(x.index)
            m = pd.DataFrame({"a": (1 + x).groupby(x.index.to_period("Q")).prod() - 1, "b": (1 + up).groupby(x.index.to_period("Q")).prod() - 1})
            beta = np.cov(x - rf.reindex(x.index), up - rf.reindex(x.index))[0, 1] / (up - rf.reindex(x.index)).var()
            rows.append({"版本": k, "区间": seg, "天数": len(x), **{c: s[c] for c in ("年化", "波动", "回撤", "夏普", "卡玛")}, "终值": 1e4 * e.iloc[-1], "最长多少交易日没创新高": s["最长水下"], "最差12个月": s["最差12月"], "最差一年": s["最差年"], "赚钱的年份比例": s["盈利年比"], "2018年": g("2018"), "2020年": g("2020"), "2022年": g("2022"), "对QQQ的贝塔": beta, "和QQQ相关": x.corr(up), "QQQ 跌的季度里平均": m.a[m.b < 0].mean(), "QQQ 涨的季度里平均": m.a[m.b >= 0].mean()})
        for y, n in (("一直拿 QQQ", "一直拿 QQQ"), ("一直拿 SPY", "一直拿 SPY"), ("六成标普＋四成中期国债", "六成标普＋四成中期国债"), ("只拿短债（SGOV）", "只拿短债（SGOV）"), ("三分之二 QQQ＋短债", "三分之二 QQQ＋短债"), (list(B)[4], list(B)[4]), ("B+", "B+")):
            if k in ("B+", "A2", "七成A2", "A2用QQQ") and k != y:
                pair.append({"谁": k, "减谁": n, **diff(r, V[y])})
    boot.save(pd.DataFrame(rows), "main_table")
    boot.save(pd.DataFrame(pair), "main_pairs")
    pd.DataFrame(V).to_parquet(OUT / "main_daily.parquet")
    pd.DataFrame(V).assign(国债日利率=rf).rename_axis("日期").round(8).to_csv(OUT / "main_daily.csv", encoding="utf-8-sig")
    return pd.DataFrame(rows), pd.DataFrame(pair)


def stuck(logs):
    """假如某一天 15:59 真的平不掉：那天的日内仓拿到第二天第一笔成交，账户多亏多少。每个有仓的日子都试一遍。"""
    rows, out = [], []
    for k, (T, L) in logs.items():
        s = "QQQ" if k == "A2用QQQ" else "TQQQ"
        p = E.px(s)
        x = L[(L.腿 == 0) & (L.成交分钟 == 389) & (L.状态 != 3)].groupby("日期").agg(q=("股数", "sum"), p=("价", "mean"))
        i = days.get_indexer(x.index)
        keep = i + 1 < len(days)
        x, i = x[keep], i[keep]
        o = pd.DataFrame(p["o"][i + 1]).bfill(axis=1)[0].to_numpy()
        loss = -x.q * (o * p["ratio"][i + 1] + p["div"][i + 1] - x.p) / T.nav.reindex(x.index)
        swing = T.隔夜盈亏.reindex(days[i + 1]).to_numpy()
        both = loss + swing
        out.append(pd.DataFrame({"版本": k, "日期": x.index, "没平掉的股数": -x.q.to_numpy(), "多出来的隔夜盈亏": loss.to_numpy(), "连波段一起的隔夜盈亏": both.to_numpy()}))
        rows.append({"版本": k, "收盘前还有日内仓的天数": len(x), "平均多出来": loss.mean(), "最差多亏": loss.min(), "最差是哪天": str(loss.idxmin().date()), "最差1%平均": loss[loss <= loss.quantile(.01)].mean(), "连波段一起最差": both.min(), "多亏超过2%的天数": int((loss < -.02).sum())})
    boot.save(pd.concat(out).round(6), "stuck_daily")
    return boot.save(pd.DataFrame(rows), "stuck_overnight")


def long_swing():
    """固定的四条波段规则放回 1986 年起的纳指 100 日线（指数没有分红，按收盘信号收盘成交，每边 1bp，借钱＝国债利率＋2.5%）。
    只有波段腿：日内腿要分钟行情，2016 年以前没有，这部分缺，不能当通过。"""
    p = M.V1.index_history()[:M.END]
    s = M.V1.Swing.__new__(M.V1.Swing)
    s.c = s.live = p
    s.days, s.k, s.memo = p.index, 0, {}
    v = pd.Series(np.mean([np.nan_to_num(x) for x in (s.oversold(), s.drops(), s.macd(), s.above())], axis=0) * 1.5, p.index)
    y = pd.to_numeric(pd.read_csv(M.ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(p.index, method="ffill").shift().bfill() / 100 / 252
    w = v.shift().fillna(0)
    r = w * p.pct_change().fillna(0) + (1 - w).clip(lower=0) * y - (w - 1).clip(lower=0) * (y + .025 / 252) - v.diff().abs().shift().fillna(0) * 1e-4
    h = p.pct_change().fillna(0)
    D = pd.DataFrame({"波段规则": r, "一直拿纳指100": h})["1987":]
    rows = []
    for n, a, b in (("1987–1999", "1987", "1999"), ("2000–2002 泡沫破裂", "2000", "2002"), ("2000–2009 失落的十年", "2000", "2009"), ("2007-11 至 2009-03 金融危机", "2007-11", "2009-03"), ("2010–2015", "2010", "2015"), ("2016–2026（选规则用的一段）", "2016", "2026"), ("1987–2026", "1987", "2026")):
        for k in D:
            x = D[k][a:b]
            e = (1 + x).cumprod()
            dd = 1 - e / e.cummax().clip(lower=1)
            ex_ = x - y.reindex(x.index)
            rows.append({"时段": n, "拿法": k, "年化": e.iloc[-1] ** (252 / len(x)) - 1, "最大回撤": dd.max(), "夏普": ex_.mean() / ex_.std() * 252 ** .5, "最长多少交易日没创新高": int((dd > 0).groupby((dd == 0).cumsum()).sum().max())})
    D.rename_axis("日期").to_csv(OUT / "long_swing_daily.csv", encoding="utf-8-sig")
    return boot.save(pd.DataFrame(rows), "long_swing")


if __name__ == "__main__":
    E.run(["QQQ"], log=True)
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as p:
        got = list(p.map(one, [(k, sc) for k in RUN for sc in SC]))
    t = boot.save(pd.DataFrame([g[3] for g in got]), "main_scenarios")
    main = {g[0]: (g[2], g[4]) for g in got if g[1].startswith("修正·主")}
    was = {g[0]: g[2] for g in got if g[1].startswith("原版")}
    old = pd.read_parquet(RAW3 / "versions_daily.parquet")
    for k in RUN:
        assert np.abs(was[k].r - old[OLD_NAME[k]].dropna()).max() < 1e-12, k  # 原版模式和第三阶段原结果逐日相同
    pd.concat([L.assign(版本=k, 状态=L.状态.map({0: "全部成交", 1: "部分成交", 3: "收盘没成交作废", 4: "次日补平"})) for k, (T, L) in main.items()]).assign(占那分钟成交量=lambda d: d.股数.abs() / d.那分钟成交量.clip(lower=1)).drop(columns="那分钟成交量").round(6).to_parquet(OUT / "main_orders.parquet")
    pd.concat([T.assign(版本=k) for k, (T, _) in main.items()]).round(8).to_parquet(OUT / "main_ledger.parquet")
    r, pr = rulers({k: T.r for k, (T, _) in main.items()})
    z = stuck({k: v for k, v in main.items() if k != "B（QQQ成交、无短债）"})
    g = long_swing()
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
    print(t[["版本", "情景", "年化", "回撤", "夏普", "最差一天", "最差隔夜盈亏", "最大隔夜等效倍", "终值", "按估值价成交的单", "收盘作废的单", "部分成交次数", "日内仓过夜的天数"]].round(5).to_string())
    print(r[r.区间.str.startswith("全程")].round(3).T.to_string(), "\n", pr.round(4).to_string(), "\n", z.round(4).T.to_string(), "\n", g.round(3).to_string())
