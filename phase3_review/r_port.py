"""第 8 项：17 个组合三张表（原规则复现、统一限仓、统一波动），P07 对同期七成 A2，H18/H19/H20 配对。约 1 分钟。
不加新组合、不调权重。权重算法照旧：等风险、每月初、只看昨天以前。"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import boot
from boot import E, M, OUT, RAW3
import c6_portfolio as P
import c13_hold as H
from c3_general import bh, holm

days, rf = M.cal()[0], M.riskfree()
PS = [f"P{i:02d}" for i in range(1, 18)]
ex = lambda r: (r - rf.reindex(r.index)).to_numpy()
WAY = {"①原规则（P01 没有总上限）": {}, "②统一：下单时总敞口都不超 1.9": dict(gcap=1.9), "②b 严守：每次判断都压回 1.9": dict(gcap=1.9, strict=True, trim=True)}


def over(T, L=None):
    n0 = T.nav.shift().fillna(T.attrs["money"])
    return {"计划上限": 1.9, "真实峰值": T.最大等效倍.max(), "超1.9的分钟": int(T["超1.9分钟"].sum()), "超1.9的天数": int((T["超1.9分钟"] > 0).sum()), "超限时的盈亏合计": (T.超限盈亏 / n0).sum(), "最大收盘倍": T.收盘等效倍.max(), "作废的单": T.作废的单.sum(), "收盘残留日内的天数": int((T.收盘残留日内倍 > 0).sum())}


def one(p):
    ss, F = (["QQQ"], P.basic()) if p == "P01" else P.weights(p)
    rows, con, R = [], [], {}
    for k, o in WAY.items():
        T, pn = P.play(ss, F, **o)
        q, c = P.line(T, pn, ss, F)
        rows.append({"表": k, "编号": p, "组合": P.NAME[p], **{x: q[x] for x in ("年化", "波动", "回撤", "夏普", "换手", "成本年", "2018年", "2022年")}, **over(T)})
        con.append(c.assign(表=k, 编号=p))
        R[p, k] = T.r
    return rows, con, R


def diff(a, b):
    """a 比 b：年化收益差、夏普差，都是同一天一起按 21 天块重抽。"""
    d, p, lo, hi = P.boot_sharpe(ex(a), ex(b))
    w = P._b[len(a), 21] / len(a)
    z = (w @ np.log1p(np.c_[a, b]).astype(np.float32)) * 252
    g = np.expm1(z[:, 0]) - np.expm1(z[:, 1])
    y = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
    return {"夏普差": d, "夏普差95%低": lo, "夏普差95%高": hi, "单边p": p, "年化差": y(a) - y(b), "年化差95%低": np.quantile(g, .025), "年化差95%高": np.quantile(g, .975), "年化差≤0的比例": (g <= 0).mean()}


def tables():
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(one, PS))
    t = pd.DataFrame([r for g in got for r in g[0]])
    R = {k: v for g in got for k, v in g[2].items()}
    old = pd.read_csv(RAW3 / "c6_portfolios.csv").query("口径=='正式' and 逻辑=='A2整套' or 编号=='P01'").set_index("编号")
    rows = []
    for k in WAY:
        b = R["P01", k]
        vol = ex(b).std()
        x = t[t.表 == k].copy()
        for i, r in x.iterrows():
            a = R[r.编号, k]
            m = {} if r.编号 == "P01" else diff(a, b)
            if k[0] == "①":
                m |= {"原报告年化": old.年化[r.编号], "原报告夏普": old.夏普[r.编号]}
            rows.append(r.to_dict() | m)
            if k.startswith("②统一"):  # ③统一波动：事后把每条线的超额收益放大缩小到和 P01 一样的波动，只用来比，不是能照着做的仓位
                s = vol / ex(a).std()
                z = rf.reindex(a.index) + (a - rf.reindex(a.index)) * s
                q = E.stats(z)
                rows.append({"表": "③统一波动（②放到 P01 的波动）", "编号": r.编号, "组合": r.组合, "放大倍数": s, **{c: q[c] for c in ("年化", "波动", "回撤", "夏普")}, **({} if r.编号 == "P01" else diff(z, b))})
    t = pd.DataFrame(rows)
    for k, x in t[t.编号 != "P01"].groupby("表"):
        t.loc[x.index, "16个组合内Holm"], t.loc[x.index, "16个组合内BH"] = holm(x.单边p), bh(x.单边p)
    t = t.sort_values(["表", "编号"])
    boot.save(t, "port_tables")
    boot.save(pd.concat([c for g in got for c in g[1]])[["表", "编号", "标的", "收益占比", "风险占比", "平均份额"]], "port_contrib")
    pd.DataFrame({f"{p}|{k[0] + ('b' if 'b' in k[:2] else '')}": r for (p, k), r in R.items()}).to_parquet(OUT / "port_daily.parquet")
    return t, R


def gold(R):
    """两件事分开：策略跑在黄金上（P07 的一半），和一直拿着黄金（H18 的一份）。"""
    S = pd.read_csv(OUT / "cross_stats.csv").set_index(["标的", "版本", "成本"])
    a7 = H.go({}, .7)
    c = P.START
    rows = [{"是什么": "QQQ 的规则原样跑在 GLD 上（T16，普通 ETF）", **S.loc[("GLD", "T16", "报价＋规费")][["年化", "回撤", "夏普"]]}, {"是什么": "一直拿着 GLD", **S.loc[("GLD", "T01", "—")][["年化", "回撤", "夏普"]]}]
    a = R["P07", "②统一：下单时总敞口都不超 1.9"]
    b = a7.r[c:]
    for n, r in (("P07：QQQ＋GLD 都跑策略（2016-10-03 起）", a), ("七成 A2（同一段）", b)):
        q = E.stats(r)
        rows.append({"是什么": n, "年化": q["年化"], "回撤": q["回撤"], "夏普": q["夏普"]})
    boot.save(pd.DataFrame(rows), "gold_two_things")
    return pd.DataFrame(rows), {"比较": "P07 减 同期七成 A2", "区间": f"{c} 起", **diff(a, b)}


def hold3():
    """H18、H19、H20：全程同一本金、同一成本、同一天。真实权重、融资、短债从流水还原。"""
    SET = {"H19 七成 A2": ({}, .7), "H18 七成 A2＋拿 30% GLD": ({"GLD": .3}, .7), "H20 七成 A2＋拿 15% GLD＋15% IEF": ({"GLD": .15, "IEF": .15}, .7)}
    rows, D, det = [], {}, []
    for k, (h, q) in SET.items():
        ss = ["QQQ"] + list(h)
        w = [H.rules] + [np.full(len(days), v / 1.5) for v in h.values()]
        T, pn, L = E.run(ss, legs=E.FIRST, f=[q] + [1.0] * len(h), w=w, ways=[M.way(M.signals("QQQ")["base"])] + [H.none] * len(h), thr=.4, bp=E.measured(), log=True, **({"gcap": 1.9} if h else {}))
        D[k] = T
        n0 = T.nav.shift().fillna(1e4)
        x = L[(L.腿 > 0) & (L.状态 != 3)].groupby(["日期", "代码"]).股数.sum().unstack().reindex(T.index).fillna(0).cumsum()
        ix = days.get_indexer(T.index)
        W = pd.DataFrame({s: x[s] * E.px(s)["close"][ix] / T.nav for s in x})
        W["现金（负数＝借钱）"] = 1 - W.sum(axis=1)
        det.append(W.assign(组合=k, 净值=T.nav, 日收益=T.r, 融资利息=T.利息 / n0, 分红=T.分红 / n0, 短债毛利=T.短债毛利 / n0, 滑点=T.滑点 / n0, 规费=T.规费 / n0, 当天最大等效倍=T.最大等效倍).rename_axis("日期").reset_index())
        s = E.stats(T.r, T)
        rows.append({"组合": k, "标签": "看过结果才加的探索，不能当正式候选", **{c: s[c] for c in ("年化", "波动", "回撤", "夏普")}, **over(T), "平均现金": W["现金（负数＝借钱）"].mean(), "平均短债": W.SGOV.mean(), "平均波段QQQM": W.QQQM.mean(), **{f"平均{c}": W[c].mean() for c in h}, "融资利息/年": (T.利息 / n0).mean() * 252, "借钱过夜的天数": int((W["现金（负数＝借钱）"] < -.001).sum())})
    boot.save(pd.concat(det).round(6), "h_daily")
    b = D["H19 七成 A2"].r
    pairs = [{"比较": f"{k[:3]} 减 H19", "区间": "2016-02-01 起", **diff(T.r, b)} for k, T in D.items() if k[:3] != "H19"]
    pd.DataFrame({k: T.r for k, T in D.items()}).to_parquet(OUT / "h_daily.parquet")
    return boot.save(pd.DataFrame(rows), "h_table"), pairs


if __name__ == "__main__":
    t, R = tables()
    g, p7 = gold(R)
    h, ps = hold3()
    ps = boot.save(pd.DataFrame([p7, *ps]), "h_pairs")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
    print(t[["表", "编号", "组合", "年化", "回撤", "夏普", "真实峰值", "超1.9的分钟", "超1.9的天数", "夏普差", "夏普差95%低", "夏普差95%高", "单边p", "16个组合内Holm", "原报告年化", "原报告夏普"]].round(3).to_string())
    print(g.round(3).to_string(), "\n", h.round(4).T.to_string(), "\n", ps.round(4).T.to_string())
