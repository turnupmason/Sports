"""阶段二：19 个组合同一本账、模块归因（移除法、沙普利值、逐日可加分解）、熊市作用、去掉某年、盈利集中度重测。"""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

import ev
import trades
from ev import RAW, V1
from judge import after_tax, sharpe_diff

desk = ev.Desk()
s, n = desk.s, desk.s.n
zero = np.zeros(n)
rf = desk.rf


def total(sym):
    d = desk.D[sym]
    c = pd.Series(d["close"], desk.days)
    return ((c + pd.Series(d["div"], desk.days)) / c.shift() - 1)[ev.START:ev.END]


sp = V1.market("SPY")
desk.D["SPY"] = {"o": sp.o, "c": sp.c, "v": sp.v, "close": ev.daily("SPY").reindex(desk.days).to_numpy(), "div": ev.paid("SPY", desk.days)}
QQQ = total("QQQ")


def mix23():
    """三分之二 QQQ、三分之一短债，月初调回，成交 1bp。"""
    a, b = QQQ, total("SGOV")
    x, y, out, last = 2 / 3, 1 / 3, [], None
    for d in a.index:
        x, y = x * (1 + a[d]), y * (1 + b[d])
        v, c = x + y, 0.0
        if last is not None and d.month != last:
            c = (abs(x - 2 / 3 * v) + abs(y - v / 3)) * 1e-4
            x, y = 2 / 3 * (v - c), (v - c) / 3
        last = d.month
        out.append(v - c)
    v = pd.Series(out, a.index)
    r = v.pct_change()
    r.iloc[0] = v.iloc[0] - 1
    return r


def metrics(T, r=None, tax=True):
    r = T.r if r is None else r
    q = ev.stats(r, rf, T)
    x, m = r - rf[r.index], QQQ[r.index] - rf[r.index]
    beta = np.cov(x, m)[0, 1] / m.var()
    e = (1 + r).cumprod()
    dd = 1 - e / e.cummax().clip(lower=1)
    under = (dd > 0).groupby((dd <= 0).cumsum()).sum().max()
    v = np.sort(r)
    q |= {"索提诺": x.mean() / np.sqrt((np.minimum(x, 0) ** 2).mean()) * 252 ** .5, "阿尔法年": (x.mean() - beta * m.mean()) * 252, "贝塔": beta, "日盈亏比PF": r[r > 0].sum() / -r[r < 0].sum(), "最长水下交易日": under,
          "最差滚动12月": (e / e.shift(252) - 1).min(), "最差滚动24月": (e / e.shift(504) - 1).min(), "CVaR95": -v[:int(len(v) * .05)].mean(), "CVaR99": -v[:int(len(v) * .01)].mean(), "税后年化": after_tax(r, .2975), "2018年": (1 + r["2018"]).prod() - 1, "2022年": (1 + r["2022"]).prod() - 1, "跟B+相关": np.nan}
    return q


way = desk.way
rule = {"RSI2": s.sw.cut(s.sw.oversold()), "连跌三天": s.sw.cut(s.sw.drops()), "MACD": s.sw.cut(s.sw.macd()), "50日线": s.sw.cut(s.sw.above())}
W1 = np.ones(n)
C30 = np.arange(29, 385)
SETS = {
    "01 一直拿 QQQ": dict(w=W1, mult=1.0, swing="QQQ", intraday=False, bills=False, band=.01), "02 一直拿 SPY": dict(w=W1, mult=1.0, swing="SPY", intraday=False, bills=False, band=.01),
    "03 短期国债": dict(w=W1, mult=1.0, swing="SGOV", intraday=False, bills=False, band=.01),
    "05 日内（QQQ 成交，原始）": dict(w=zero, trade="QQQ", bills=False), "06 日内只做多": dict(w=zero, way=s.way(np.maximum(s.tranche(), 0)), bills=False), "07 日内只做空": dict(w=zero, way=s.way(np.minimum(s.tranche(), 0)), bills=False),
    "08 日内多空（TQQQ 成交）": dict(w=zero, bills=False), "09 波段四条": dict(intraday=False, bills=False), "10 只有 RSI2": dict(w=rule["RSI2"], intraday=False, bills=False), "11 只有连跌三天": dict(w=rule["连跌三天"], intraday=False, bills=False),
    "12 只有 MACD": dict(w=rule["MACD"], intraday=False, bills=False), "13 只有 50 日线": dict(w=rule["50日线"], intraday=False, bills=False), "14 日内＋波段，不买短债": dict(bills=False), "15 波段＋短债": dict(intraday=False), "16 日内＋短债": dict(w=zero),
    "17 B（QQQ 成交，无短债）": dict(trade="QQQ", bills=False), "18 B+（修正版）": {}, "19 全合 C（QQQ 成交）": dict(trade="QQQ", bills=False, at=C30, way=s.way(s.tranche(at=C30), 30), w=s.sw.near())}

if __name__ == "__main__":
    T, L = desk.run(log=True)
    runs = {k: desk.run(**o) for k, o in SETS.items()}
    res = {k: metrics(t) for k, t in runs.items()}
    res["04 三分之二 QQQ＋三分之一短债，月调"] = metrics(None, mix23())
    R = pd.DataFrame({k: t.r for k, t in runs.items()} | {"04 三分之二 QQQ＋三分之一短债，月调": mix23()})
    for k in res:
        res[k]["跟B+相关"] = R[k].corr(T.r)
    res = pd.DataFrame(res).T.sort_index()
    res.to_csv(RAW / "s2_sets.csv", encoding="utf-8-sig")
    R[sorted(R)].to_csv(RAW / "s2_daily.csv", encoding="utf-8-sig")
    print(res.astype(float).round(3).to_string())

    # 成本敏感
    cs = pd.DataFrame({k: {bp: ev.stats(desk.run(**SETS[k], bp=bp).r)["年化"] for bp in (0, .5, 1, 2, 3, 5)} for k in SETS if k[:2] in ("05", "06", "07", "08", "09", "14", "15", "17", "18", "19")}).T
    cs.columns = [f"每边 {c}bp" for c in cs]
    cs.to_csv(RAW / "s2_cost_sensitivity.csv", encoding="utf-8-sig")
    print(cs.round(4).to_string())

    # 沙普利：日内、波段、短债三个模块在同一本账里的 8 种组合
    M = ("日内", "波段", "短债")
    val, sh = {}, {}
    for k in range(4):
        for c in combinations(M, k):
            t = desk.run(intraday="日内" in c, w=None if "波段" in c else zero, bills="短债" in c)
            val[c], x = np.log1p(t.r).mean() * 252, t.r - rf[t.r.index]
            sh[c] = (t.r.std() * 252 ** .5, ev.stats(t.r)["回撤"], ev.stats(t.r)["年化"], x.mean() / x.std() * 252 ** .5 if t.r.std() > 0 else np.nan)
    out = {}
    for a in M:
        rest = [m for m in M if m != a]
        f = lambda v: sum(factorial(len(c)) * factorial(2 - len(c)) / 6 * (v[tuple(m for m in M if m in c or m == a)] - v[tuple(m for m in M if m in c)]) for k in range(3) for c in combinations(rest, k))
        no = tuple(rest)
        out[a] = {"沙普利：对数年化贡献": f(val), "沙普利：波动贡献": f({k: v[0] for k, v in sh.items()}), "拿掉它后年化": sh[no][2], "拿掉它后回撤": sh[no][1], "拿掉它后夏普": sh[no][3], "全有时年化": sh[M][2], "全有时回撤": sh[M][1], "全有时夏普": sh[M][3]}
    out = pd.DataFrame(out).T
    out.to_csv(RAW / "s2_shapley.csv", encoding="utf-8-sig")
    print(out.round(4).to_string(), "\n合计对数年化", round(val[M], 4))

    # 逐日可加分解：每天各项美元 ÷ 当天期初净值，全部相加就是算术年收益，一分不差
    nav0 = T.nav.shift().fillna(1e4)
    D, days, ok = desk.D["QQQM"], desk.days, (desk.days >= ev.START) & (desk.days <= ev.END)
    hold = L[L.代码 == "QQQM"].groupby("日期").持股后.last().reindex(T.index).ffill().fillna(0)
    h0 = hold.shift().fillna(0)
    op, cl = pd.Series(D["o"][:, 0], days)[ok], pd.Series(D["close"], days)
    pc = cl.shift()[ok]
    night = h0 * (op - pc) / nav0 + h0 * pd.Series(D["div"], days)[ok] / nav0
    swing_all = T.波段毛利 / nav0 + h0 * pd.Series(D["div"], days)[ok] / nav0
    q = (pd.Series(D["close"] + D["div"], days) / cl.shift() - 1)[ok]
    ex0 = h0 * pc / nav0
    mkt = ex0.mean() * q
    rev = (rule["RSI2"] + rule["连跌三天"])[ok] / 4 * 1.5
    trd = (rule["MACD"] + rule["50日线"])[ok] / 4 * 1.5
    rv, td = (pd.Series(x, T.index).shift().fillna(0) for x in (rev, trd))
    tr = trades.intraday(desk, T)
    g = tr.groupby("日期")
    lng = tr[tr.方向 > 0].groupby("日期").毛利占净值.sum().reindex(T.index).fillna(0)
    sho = tr[tr.方向 < 0].groupby("日期").毛利占净值.sum().reindex(T.index).fillna(0)
    intr = T.日内毛利 / nav0
    size = T.日内满仓等效倍
    unit = (intr / size.where(size > 0)).fillna(0)
    P = pd.DataFrame({
        "日内突破·做多": lng, "日内突破·做空": sho, "日内·取整差": intr - lng - sho,
        "波段·市场上涨（平均仓位×QQQ）": mkt, "波段·择时（其余）": swing_all - mkt,
        "短债利息（含价格）": (T.短债毛利 + T.分红) / nav0 - h0 * pd.Series(D["div"], days)[ok] / nav0, "借款利息": T.利息 / nav0, "滑点": -T.滑点 / nav0, "规费": -T.规费 / nav0})
    err = (P.sum(axis=1) - T.r).abs().max()
    assert err < 1e-9, err
    x = T.r
    att = pd.DataFrame({"算术年贡献": P.mean() * 252, "风险贡献占比": P.apply(lambda c: np.cov(c, x)[0, 1]) / x.var()})
    more = {"波段·其中隔夜": night, "波段·其中白天": swing_all - night, "波段·其中反转两条（按信号仓位×QQQ）": rv * q, "波段·其中趋势两条（按信号仓位×QQQ）": td * q, "波段·一成不动区带来的差": swing_all - (rv + td) * q, "日内·仓位跟波动（减去固定平均仓位）": intr - unit * size.mean(), "日内·固定平均仓位部分": unit * size.mean()}
    att2 = pd.DataFrame({"算术年贡献": pd.DataFrame(more).mean() * 252, "风险贡献占比": pd.DataFrame(more).apply(lambda c: np.cov(c, x)[0, 1]) / x.var()})
    lev = ev.stats(desk.run(cap=1.0).r, rf)
    div = {"组合分散化：两条腿波动直接相加": (intr.std() + swing_all.std()) * 252 ** .5, "组合分散化：实际波动": x.std() * 252 ** .5, "两条腿日相关": intr.corr(swing_all), "算术年收益": x.mean() * 252, "复利年化": ev.stats(x)["年化"], "合计不借钱（上限 1.0 倍）年化": lev["年化"], "合计不借钱夏普": lev["夏普"], "税务损失（年化差）": ev.stats(x)["年化"] - after_tax(x, .2975), "平均波段仓位": ex0.mean(), "平均日内满仓等效倍": size.mean()}
    att.to_csv(RAW / "s2_attribution.csv", encoding="utf-8-sig"); att2.to_csv(RAW / "s2_attribution_detail.csv", encoding="utf-8-sig"); pd.Series(div).to_csv(RAW / "s2_attribution_misc.csv", encoding="utf-8-sig")
    print(att.round(4).to_string(), "\n", att2.round(4).to_string(), "\n", pd.Series(div).round(4).to_string())

    # B → B+ 多出来的从哪来（两种先后顺序取平均）
    f = lambda **o: ev.stats(desk.run(**o).r)["年化"]
    b0, tq, sg, bp = f(trade="QQQ", bills=False), f(bills=False), f(trade="QQQ"), f()
    third = f(trade="QQQ", bills=False, bp={"QQQ": 1 / 3}, fee=1e-5)
    step = pd.Series({"B": b0, "只换 TQQQ": tq, "只加短债": sg, "B+": bp, "短债贡献（平均）": ((sg - b0) + (bp - tq)) / 2, "TQQQ 贡献（平均）": ((tq - b0) + (bp - sg)) / 2, "其中：成交金额只有三分之一省下的成本": third - b0, "其中：跟踪和价格差异": tq - third})
    step.to_csv(RAW / "s2_B_to_Bplus.csv", encoding="utf-8-sig")
    print(step.round(4).to_string())

    # 大跌时各模块
    bear = {"2018 四季度": ("2018-10-01", "2018-12-24"), "2020 疫情": ("2020-02-20", "2020-03-23"), "2022 全年": ("2022-01-01", "2022-12-31"), "2025 二至四月": ("2025-02-19", "2025-04-08")}
    leg = pd.DataFrame({"QQQ": QQQ, "日内净": intr - (L[L.代码 == "TQQQ"].groupby("日期")[["滑点", "规费"]].sum().sum(axis=1).reindex(T.index).fillna(0) / nav0), "波段毛": swing_all, "B+": x})
    bt = {k: {c: (1 + leg[c][a:z]).prod() - 1 for c in leg} for k, (a, z) in bear.items()}
    dq = leg.QQQ
    for lab, m in {"QQQ 当天跌超 3%": dq < -.03, "跌 2–3%": dq.between(-.03, -.02), "跌 1–2%": dq.between(-.02, -.01), "跌 0–1%": dq.between(-.01, 0), "涨 0–1%": dq.between(0, .01), "涨 1–2%": dq.between(.01, .02), "涨超 2%": dq > .02}.items():
        bt[lab + f"（{m.sum()} 天，日均）"] = leg[m].mean().to_dict()
    mo = (1 + leg).resample("ME").prod() - 1
    bt["QQQ 下跌的月份（月均）"] = mo[mo.QQQ < 0].mean().to_dict()
    bt["QQQ 上涨的月份（月均）"] = mo[mo.QQQ >= 0].mean().to_dict()
    yr = (1 + leg).groupby(leg.index.year).prod() - 1
    bt = pd.concat([pd.DataFrame(bt).T, yr.rename(index=str)])
    bt.to_csv(RAW / "s2_bear.csv", encoding="utf-8-sig")
    print(bt.round(4).to_string())

    # 外部复核的三个测试
    ext = {}
    B = runs["17 B（QQQ 成交，无短债）"].r
    m23 = mix23()
    for lab, drop in (("全部", []), ("去掉 2018", [2018]), ("去掉 2022", [2022]), ("去掉 2018 和 2022", [2018, 2022])):
        k = ~x.index.year.isin(drop)
        ext[lab] = {n_: ev.stats(r[k])["年化"] for n_, r in (("B", B), ("B+ 修正版", x), ("QQQ", QQQ), ("2/3QQQ+短债", m23))}
    ext["完整年里跑赢 QQQ 的年数（共 9 年）"] = {n_: sum((1 + r[str(y)]).prod() > (1 + QQQ[str(y)]).prod() for y in range(2017, 2026)) for n_, r in (("B", B), ("B+ 修正版", x), ("2/3QQQ+短债", m23))}
    pd.DataFrame(ext).T.to_csv(RAW / "s2_drop_years.csv", encoding="utf-8-sig")
    print(pd.DataFrame(ext).T.round(4).to_string())
    from judge import boot
    pr = {}
    for blk in (5, 21, 63):
        ix = boot(len(x), 10000, blk, ev.SEED + blk)
        lq, dd = np.log1p(QQQ.to_numpy()), lambda e: (1 - np.exp(e - np.maximum.accumulate(np.c_[np.zeros(len(e)), e], 1)[:, 1:])).max(1)
        for n_, r in (("B", B), ("B+ 修正版", x), ("2/3QQQ+短债", m23)):
            win = dw = w2 = 0
            lr, l2 = np.log1p(r.to_numpy()), np.log1p(m23.to_numpy())
            for i in np.array_split(ix, 20):
                a, b_ = lr[i].cumsum(1), lq[i].cumsum(1)
                win += (a[:, -1] > b_[:, -1]).sum(); dw += (dd(a) < dd(b_)).sum(); w2 += (a[:, -1] > l2[i].sum(1)).sum()
            pr[f"{blk} 天一块", n_] = {"收益超过 QQQ": win / 1e4, "回撤小于 QQQ": dw / 1e4, "收益超过 2/3QQQ+短债": w2 / 1e4}
    pr = pd.DataFrame(pr).T
    pr.to_csv(RAW / "s2_bootstrap_vs_qqq.csv", encoding="utf-8-sig")
    print(pr.to_string())
    tr.to_parquet(RAW / "s2_trades_intraday.parquet")
