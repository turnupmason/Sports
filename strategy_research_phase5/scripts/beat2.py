"""七甲往死里查：真正的“买了就放”作对照；日内失效、换税率、成本加倍、借不到券、换上限；底仓和波段各占几成的整条线。python3 beat2.py → results/七_压力.csv、七_几成底仓.csv"""
from beat import *
sys.path.insert(0, str(ROOT / "strategy_research_phase3/scripts"))
from tax_fix import Person, after, ledger, book

sg = M.signals("QQQ"); w4 = pd.Series(np.nan_to_num(sg["rules"].mean(1)), days) * 1.5
PX = {"QQQ": E.px("QQQ")}


def held(fed):
    """真正的买了就放：第一天开盘买 QQQ，分红当天收盘再投，最后一天全卖。"""
    d = days[(days >= FULL) & (days <= END)]; c = pd.Series(PX["QQQ"]["close"], days)[d]; v = pd.Series(np.nan_to_num(PX["QQQ"]["div"]), days)[d]
    o = PX["QQQ"]["o"][days.get_loc(d[0]), 0]; bp = BP["QQQ"][0] * 1e-4
    q, rows, nav = MONEY / o / (1 + bp), [], []
    rows.append((d[0], "QQQ", q, o, q * o * bp))
    for i, x in enumerate(d):
        if i and v.iloc[i]:
            n = q * v.iloc[i] / c.iloc[i] / (1 + bp); rows.append((x, "QQQ", n, c.iloc[i], n * c.iloc[i] * bp)); q += n
        nav.append(q * c.iloc[i])
    nav = pd.Series(nav, d)
    b = book(pd.DataFrame(rows, columns=["日期", "代码", "股数", "价", "费用"]), nav, {"QQQ": c}, {"QQQ": v}, None, MONEY)
    return nav, {f: after(b, Person(fed=f, niit=False), len(d))[1] for f in fed}


if __name__ == "__main__":
    fed = (.12, .22, .24, .32, .37)
    nav, at = held(fed); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1)
    print("买了就放：每年", round(cagr(r0), 4), "税后", {k: round(v, 4) for k, v in at.items()}, "收盘最深跌", round((1 - nav / nav.cummax()).max(), 4))
    kw = dict(bond="IEF", late=True, share=1.0, day=2.6)
    x2 = {k: tuple(np.array(v) * 2) for k, v in BP.items()}
    rows = []
    for n, o in {"七甲": {}, "成本加倍": dict(bp=x2), "整段借不到券，改买 SQQQ": dict(inv=True), "日内只剩 65% 的份量": dict(tilt=.65), "白天上限 1.9": dict(day=1.9), "白天上限 2.2": dict(day=2.2), "白天上限 2.85": dict(day=2.85), "门槛 0（B+ 的日内）": dict(thr=0.0)}.items():
        T, L = run(**kw | o, log=True); a = L_(T)
        tx = ledger(T, L.assign(状态=0, 滑点=L.成本, 规费=0.0))
        y = (1 + T.r).groupby(T.index.year).prod() - 1; yq = (1 + r0).groupby(r0.index.year).prod() - 1
        rows.append({"": n, "每年": a["年化"], **{f"税后{int(f * 100)}": after(tx, Person(fed=f, niit=False), len(T))[1] for f in fed}, "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "赢QQQ年数": (y > yq).sum(), "2022": y[2022], "最差一年": y.min(), "维持保证金最高": a["维持保证金最高"], "开仓保证金最高": a["开仓保证金最高"], "最低现金占比": a["最低现金占比"], "过夜的日内仓": a["过夜的日内仓"]})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "七_压力.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string())
    # 日内的本事只剩几成时，还赢不赢（税后按同样方法：日内净赚每年交短期税）
    T, L = run(**kw, log=True); b = T.nav.shift().fillna(MONEY); x = legs(T, L).div(b, axis=0)
    for k in (1, .65, .35, .1, 0, -.25):
        r = T.r - x.日内.mean() * (1 - k); y = (1 + r).groupby(r.index.year).prod() - 1
        drag = np.log1p(t.loc["七甲", "税后24"]) / np.log1p(cagr(T.r)); core = np.log1p(at[.24]) / np.log1p(cagr(r0))
        net = np.log1p(cagr(r)) * (core + (drag - core) * max(k, 0))  # 粗估：日内没了，税负就回到买了就放
        print(f"日内留 {k:.0%}：税前每年 {cagr(r):.1%}，税后约 {np.expm1(net):.1%}，赢买了就放的年数 {(y > yq).sum()}")
