"""阶段八：第三种盈利来源。五个方向、17 个登记设置，每个先单独做，再按 20% 风险加进修正版 B+。判定标准见 configs/acceptance.json。"""
import json

import numpy as np
import pandas as pd

import ev
from ev import DEC, RAW, US
from judge import fill, sharpe_diff
from sig2 import Feat, fade

desk = ev.Desk()
s, n, days, rf = desk.s, desk.s.n, desk.days, desk.rf
mk, F, zero = s.mk, Feat(s), np.zeros(desk.s.n)
base = s.tranche()
Q = desk.D["QQQ"]
ok = np.asarray((days >= ev.START) & (days <= ev.END))
c = ev.CFG["costs"]


def fades(k, allow=None, longonly=False):
    allow = np.ones((n, len(DEC)), bool) if allow is None else allow
    x = fade(mk.c.astype(float), mk.vwap.astype(float), F.hi[:, 0].astype(float), F.lo[:, 0].astype(float), F.noise, allow, DEC, k, longonly)
    return x * s.full[:, None]


er = F.er[:, DEC]
er_low = er < pd.DataFrame(er).expanding(60).median().shift().to_numpy()
MR = {"I1": fades(.5), "I2": fades(.75), "I3": fades(.5, (F.cross[:, DEC] >= 4) & er_low), "I4": fades(.5, np.tile(DEC >= 150, (n, 1))), "I5": fades(.5, longonly=True)}


def gaps(low, high=99, longonly=False):
    """9:30 那根收盘判断、9:31 开盘进；每分钟看：回补到昨收、再亏一个跳空、或 12:00 走。"""
    o0, b = mk.o0, F.b[:, 0]
    g = o0 / b - 1
    z = np.abs(g) / F.vol[:, 0]
    side = np.where((z > low) & (z <= high), -np.sign(g), 0)
    if longonly:
        side = np.maximum(side, 0)
    at = np.arange(0, 385)
    out = np.zeros((n, len(at)))
    for i in np.flatnonzero((side != 0) & s.full):
        x = mk.c[i, :150]
        e = np.flatnonzero((side[i] * (x - b[i]) >= 0) | (side[i] * (x / o0[i] - 1) <= -abs(g[i])))
        out[i, :e[0] if len(e) else 150] = side[i]
    return at, out


def engine(way, at=DEC, **k):
    o = dict(way=way, at=at, w=zero, bills=False)
    return desk.run(**o, **k), desk.run(**o, **k, bp=2.0, fee=6e-5)


def overnight(on, bp=1.0):
    """15:59 开盘价买、下一个交易日 9:31 开盘价卖，1 倍本金；收益记在卖出那天。on[天]＝那天 15:51 时就知道的条件。"""
    f = c["sell_fee"] * bp
    bp *= 1e-4
    buy, sell = Q["o"][:-1, 389], Q["o"][1:, 1]
    r = np.where(on[:-1] & s.full[:-1], (sell * (1 - bp - f) + Q["div"][1:]) / (buy * (1 + bp)) - 1, 0.0)
    return pd.Series(np.r_[0, np.nan_to_num(r)], days)[ok], on


acts = json.loads((US / "phase2_actions.json").read_text())


def daily_total():
    """五只基金日总收益（不复权收盘＋分红，GLD/TLT/IEF/SPY/QQQ 期间都没拆股）。"""
    px = pd.DataFrame({k: pd.read_pickle(US / f"rawday_{k}.pkl").c for k in ("SPY", "QQQ", "TLT", "GLD", "IEF", "BIL")}).reindex(days)
    px["BIL"] /= ev.factor("BIL", days)
    dv = pd.DataFrame({k: ev.paid(k, days) for k in px}, days)
    dv["BIL"] /= ev.factor("BIL", days)
    r = (px + dv) / px.shift() - 1
    assert r.abs().max().max() < .2, r.abs().max()
    return r


R = daily_total()
idx = (1 + R.fillna(0)).cumprod()


def rotate(look, cash=False, bp=1.0):
    """每月最后一个交易日收盘后排名，下一个交易日收盘换（晚一天，不偷看）。各半。"""
    five = ["SPY", "QQQ", "TLT", "GLD", "IEF"]
    end = np.flatnonzero(np.r_[days.month[1:] != days.month[:-1], False])
    W = pd.DataFrame(np.nan, days, five + ["BIL"])
    for i in end:
        if i < look:
            continue
        m = idx.iloc[i] / idx.iloc[i - look] - 1
        top = m[five].nlargest(2)
        w = pd.Series(0.0, W.columns)
        for a, x in top.items():
            w["BIL" if cash and x <= m["BIL"] else a] += .5
        W.iloc[i + 1] = w
    W = W.ffill().fillna(0)
    turn = W.diff().abs().sum(axis=1).fillna(0)
    r = (W.shift() * R[W.columns]).sum(axis=1) + np.where(W.shift().sum(axis=1) == 0, rf, 0) - turn * bp * 1e-4 - turn / 2 * c["sell_fee"] * bp
    return r[ok], turn[ok]


def hold(sym, ma=None, bp=1.0):
    on = np.ones(n) if ma is None else ((idx[sym] > idx[sym].rolling(ma).mean()) * 1.0).shift().fillna(0).to_numpy()  # 昨收在线上，今天拿
    on = pd.Series(on, days)
    turn = on.diff().abs().fillna(0)
    return (on * R[sym] + (1 - on) * rf - turn * bp * 1e-4)[ok], turn[ok]


if __name__ == "__main__":
    T0, L0 = desk.run(log=True)
    B, f = T0.r, rf[ok]
    xb = B - f
    intr, sw = desk.run(w=zero, bills=False).r, desk.run(intraday=False, bills=False).r
    qqq = R.QQQ[ok]
    SR = lambda x: x.mean() / x.std() * 252 ** .5
    half = B.index < "2021-01-01"
    out, keep, trades = {}, {"B+": B}, {}

    def add(i, r, r2, turn, funded=True, cost=np.nan, zero_cost=np.nan):
        """funded：收益里已含资金占用（要减国债利息才是超额）；日内策略不占隔夜资金，闲钱利息另算，超额＝收益本身。"""
        x, x2 = (r - f, r2 - f) if funded else (r, r2)
        k = .25 * xb.std() / x.std()  # 八成风险给原组合、两成给它
        mix = .8 * xb + .2 * xb.std() / x.std() * x
        d, p, lo, hi = sharpe_diff(mix, xb)
        q = ev.stats(r)
        worst = xb <= xb.quantile(.05)
        neg = xb < 0
        m = (1 + pd.DataFrame({"a": x, "b": xb})).resample("ME").prod() - 1
        beta = np.cov(x, qqq - f)[0, 1] / (qqq - f).var()
        cov = np.cov(mix, .2 * xb.std() / x.std() * x)[0, 1] / mix.var()
        out[i] = {"年化": q["年化"], "回撤": q["回撤"], "夏普": SR(x), "t": SR(x) * (len(x) / 252) ** .5, "波动": q["波动"], "换手": turn, "成本年": cost, "零成本年化": zero_cost, "成本翻倍年化": ev.stats(r2)["年化"], "2022年": (1 + r["2022"]).prod() - 1,
                  "和B+相关": x.corr(xb), "和日内相关": x.corr(intr), "和波段相关": x.corr(sw), "B+最差5%那些天相关": x[worst].corr(xb[worst]), "月相关": m.a.corr(m.b), "Beta": beta, "B+亏钱日它日均bp": x[neg].mean() * 1e4, "QQQ跌超2%日均bp": x[qqq < -.02].mean() * 1e4,
                  "原夏普": SR(xb), "加20%风险后夏普": SR(mix), "夏普差": d, "p": p, "差5%": lo, "差95%": hi, "夏普差16-20": SR(mix[half]) - SR(xb[half]), "夏普差21-26": SR(mix[~half]) - SR(xb[~half]), "边际风险贡献占比": cov, "相当于再压多少倍": k,
                  "夏普16-20": SR(x[half]), "夏普21-26": SR(x[~half])}
        keep[i] = r

    for i, way in MR.items():
        T, T2 = engine(way)
        z = ev.stats(desk.run(way=way, w=zero, bills=False, bp=0.0, fee=0.0).r)["年化"]
        q = ev.stats(T.r, None, T)
        add(i, T.r, T2.r, q["换手"], False, q["成本年"], z)
        # 逐笔：QQQ 口径（bp），看毛利够不够付成本
        e = np.diff(np.c_[np.zeros(n), way, np.zeros(n)], axis=1) != 0
        rows = []
        for a in np.flatnonzero(ok & s.full):
            js = np.flatnonzero(e[a])
            for u, v in zip(js[:-1], js[1:]):
                if way[a, u]:
                    m0, m1 = DEC[u] + 1, DEC[v] + 1 if v < len(DEC) else 389
                    rows.append((days[a], m0, m1, way[a, u], way[a, u] * (desk.D["TQQQ"]["o"][a, m1] / desk.D["TQQQ"]["o"][a, m0] - 1) * 1e4))
        t = pd.DataFrame(rows, columns=["日期", "进", "出", "方向", "毛利bp"])
        trades[i] = {"笔数": len(t), "平均每笔毛利bp（TQQQ 金额）": t.毛利bp.mean(), "多": t[t.方向 > 0].毛利bp.mean(), "空": t[t.方向 < 0].毛利bp.mean(), "胜率": (t.毛利bp > 2.15).mean(), "来回成本bp": 2.3, "中位持有分钟": (t.出 - t.进).median(), "2016-20": t[t.日期 < "2021"].毛利bp.mean(), "2021-26": t[t.日期 >= "2021"].毛利bp.mean(), "t": t.毛利bp.mean() / t.毛利bp.std() * len(t) ** .5}
        # 直接放进同一本账：突破那份空着时才用它
        both = desk.way + np.where(desk.way == 0, way, 0)
        J = desk.run(way=both)
        trades[i] |= {"同一本账、突破空仓时才做：" + k: v for k, v in ev.stats(J.r, rf, J).items() if k in ("年化", "回撤", "夏普", "换手")}
    for i, a in (("Gp1", (.5,)), ("Gp2", (.5, 99, True)), ("Gp3", (.3, 1.0))):
        at, way = gaps(*a)
        T, T2 = engine(way, at)
        q = ev.stats(T.r, None, T)
        add(i, T.r, T2.r, q["换手"], False, q["成本年"], ev.stats(desk.run(way=way, at=at, w=zero, bills=False, bp=0.0, fee=0.0).r)["年化"])
    drop = mk.c[:, 380] < F.b[:, 0]
    for i, on in (("Ov1", np.ones(n, bool)), ("Ov2", s.w == 0), ("Ov3", drop)):
        r, _ = overnight(on)
        t = 2 * (on & s.full)[ok].mean() * 252
        add(i, r, overnight(on, 2.0)[0], t, True, t * 1.15e-4, ev.stats(overnight(on, 0.0)[0])["年化"])
        # 只有拿着过夜的那些天才占用资金
        x = r - np.r_[0, (on & s.full)[:-1]][ok] * f
        out[i] |= {"只按占用日扣资金成本的夏普": SR(x)}
    for i, a in (("Rs1", (126,)), ("Rs2", (126, True)), ("Rs3", (252,))):
        r, t = rotate(*a)
        add(i, r, rotate(*a, bp=2.0)[0], t.mean() * 252, True, t.mean() * 252 * 1.15e-4, ev.stats(rotate(*a, bp=0.0)[0])["年化"])
    for i, a in (("Df1", ("GLD",)), ("Df2", ("GLD", 200)), ("Df3", ("IEF",))):
        r, t = hold(*a)
        add(i, r, hold(*a, bp=2.0)[0], t.mean() * 252, True, t.mean() * 252e-4, ev.stats(hold(*a, bp=0.0)[0])["年化"])
        m = B + .2 * (r - f)
        out[i] |= {"直接拿 20% 本金：年化": ev.stats(m)["年化"], "直接拿 20% 本金：回撤": ev.stats(m)["回撤"], "直接拿 20% 本金：夏普": SR(m - f)}
    t = pd.DataFrame(out).T
    reg = pd.read_csv(ev.HERE / "Experiment_Registry.csv").set_index("编号")
    t["方向"], t["设置"] = reg.方向[t.index], reg.设置[t.index]
    for _, g in t.groupby("方向"):
        p = g.p.astype(float).sort_values()
        t.loc[p.index, "Holm p"] = np.maximum.accumulate(np.minimum(p.to_numpy() * np.arange(len(p), 0, -1), 1))
    good = (t.夏普 > .3) & (t.t > 2) & (t["和B+相关"] < .3) & (t.夏普差 > 0) & (t["夏普差16-20"] >= 0) & (t["夏普差21-26"] >= 0)
    t["结论"] = np.where(good, "第三种来源入选", "没通过")
    fill(t[["结论", "夏普", "夏普差", "p", "Holm p", "年化", "回撤", "换手", "成本翻倍年化", "2022年"]].assign(备注="夏普、年化为单独做；夏普差为按 20% 风险加进修正版 B+ 后"))
    t.to_csv(RAW / "s8_third.csv", encoding="utf-8-sig")
    pd.DataFrame(keep).to_parquet(RAW / "s8_daily.parquet")
    tr = pd.DataFrame(trades).T
    tr.to_csv(RAW / "s8_mr_trades.csv", encoding="utf-8-sig")
    print(t[["年化", "零成本年化", "回撤", "夏普", "t", "换手", "成本年", "2022年", "和B+相关", "和日内相关", "和波段相关", "B+亏钱日它日均bp", "Beta", "加20%风险后夏普", "夏普差", "p", "夏普差16-20", "夏普差21-26", "结论"]].round(3).to_string())
    print(tr.round(3).T.to_string())
    print(t[[x for x in t if "20% 本金" in x or "占用日" in x]].dropna(how="all").round(3).to_string())
