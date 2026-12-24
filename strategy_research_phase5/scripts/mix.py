"""八甲：QQQ 底仓 c 倍一直拿＋波段乘（1−c）＋日内；八丁：底仓 1 倍、超跌加到 1.5 倍＋日内。底仓和波段分两本账算税。
python3 mix.py → results/八甲.csv、八甲_逐年.csv、八甲_长历史.csv、八丁_市场.csv"""
from beat import *
from beat2 import held
from first import boot
from last_swing import markets
from last_swing2 import R
from tax import book  # noqa
from tax_fix import Person, after

ALL, DIP = R.mean(1), R[:, :2].mean(1) / 1.5
QUAL = {"QQQ": 1.0, "QQQM": 1.0, "SPY": 1.0, "底": 1.0}


def two_books(T, L):
    """QQQM 里以后再也没卖过的那些股算底仓（买 QQQ 一直拿），其余算波段。各记各的账。"""
    L = L[L.股数 != 0].reset_index(drop=True)
    k = (L.格子 == 2).to_numpy(); h = np.cumsum(L.股数.to_numpy()[k]); b = np.minimum.accumulate(h[::-1])[::-1]
    base = np.zeros(len(L)); base[k] = np.diff(np.r_[0.0, b])
    a = L.assign(代码="底", 股数=base, 成本=L.成本 * (base / L.股数).abs())[k & (base > 0)]
    L = L.assign(股数=L.股数 - base, 成本=L.成本 * (1 - (base / L.股数).abs()))
    t = pd.concat([L[L.股数.abs() > 1e-9], a]).sort_index(kind="stable")
    t = pd.DataFrame({"日期": t.日期, "代码": t.代码, "股数": t.股数, "价": t.价, "费用": t.成本}).reset_index(drop=True)
    syms = sorted(set(t.代码)); P = {s: E.px("QQQM" if s == "底" else s) for s in syms}
    col = lambda s, c: pd.Series(np.nan_to_num(P[s][c]), days)
    sp = [(d, s, float(x)) for s in syms if s != "TQQQ" for d, x in col(s, "ratio").items() if x not in (0, 1) and T.index[0] < d <= T.index[-1]]
    b = book(t, T.nav, {s: col(s, "close") for s in syms}, {s: col(s, "div") for s in syms}, T.利息, MONEY, splits=sp, qualified=QUAL)
    assert abs(b["对不上"]) < 1, b["对不上"]
    return after(b, Person(fed=.24, niit=False), len(T))[1]


def beats(r, q, n, k=20_000, block=21, seed=20261225):
    """成对整块重抽：n 天以后比 QQQ 多的机会。"""
    g = np.random.default_rng(seed); d = (np.log1p(r) - np.log1p(q)).to_numpy(); c = np.r_[0, np.cumsum(d)]
    s = g.integers(0, len(d) - block + 1, (k, int(np.ceil(n / block))))
    return ((c[s + block] - c[s]).sum(1) > 0).mean()


if __name__ == "__main__":
    nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); y0 = (1 + r0).groupby(r0.index.year).prod() - 1
    q = pd.Series(E.px("QQQ")["close"], days); q = (q + E.px("QQQ")["div"]) / q.shift() - 1
    V = {"新组合 G（0）": {}} | {f"底仓 {c:.0%}": dict(share=c + (1 - c) * ALL, day=1.9 + .7 * c) for c in (.25, .5, .75)} | {"七甲（100%）": dict(share=1.0, day=2.6), "八丁：底仓 1 倍，超跌加到 1.5": dict(share=1 + .5 * DIP, day=2.6)}
    rows, year, cache = [], {"买 QQQ 放着": y0}, {}
    for n, o in V.items():
        T, L = run(bond="IEF", late=True, **o, log=True); cache[n] = T
        a, tax, b, f = L_(T), two_books(T, L), T.nav.shift().fillna(MONEY), rf.reindex(T.index)
        x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0); s = x.波段 + T.利息 / b; beta, own = split(s, w, q.reindex(T.index), f)
        r = T.r - x.日内.mean() * .35 - max(own, 0) * .74
        drag = np.log1p(tax) / np.log1p(a["年化"]); y = (1 + T.r).groupby(T.index.year).prod() - 1; yh = (1 + r).groupby(r.index.year).prod() - 1
        rows.append({"": n, "每年": a["年化"], "税后": tax, "打折后每年": cagr(r), "打折后税后（估）": np.expm1(np.log1p(cagr(r)) * drag), "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "最差一天": a["最差一天"], "最差一年": y.min(), "赢 QQQ 年数": (y > y0).sum(), "打折后赢 QQQ 年数": (yh > y0).sum(), "维持保证金最高": a["维持保证金最高"], "最低现金占比": a["最低现金占比"], "日内赚": x.日内.mean() * 252, "底仓加波段赚": s.mean() * 252, "贝塔": beta, "一年赢 QQQ 的机会": beats(T.r, r0, 252), "五年赢": beats(T.r, r0, 1260), "打折后五年赢": beats(r, r0, 1260), "五年跌过30%": five(T)["跌过30%"]})
        year[n] = y
    t = pd.DataFrame(rows).set_index("")
    print("买 QQQ 放着：每年", round(cagr(r0), 4), "税后", round(at[.24], 4))
    cash = series("DGS3MO").reindex(ndx.index, method="ffill").fillna(5) / 100 / 252; m = ndx.pct_change(); w4 = sum(sg_ for sg_ in (chart.signals(ndx)[k] for k in chart.CHOSEN)) / 4 * 1.5
    d2 = sum(chart.signals(ndx)[k] for k in chart.CHOSEN[:2]) / 2
    def play(w, m=m, cash=cash):
        h = w.shift().fillna(0); return h * m + (1 - h) * cash - (h - 1).clip(lower=0) * .025 / 252 - h.diff().abs().fillna(0) * 1e-4
    W = {"新组合 G（0）": w4} | {f"底仓 {c:.0%}": c + (1 - c) * w4 for c in (.25, .5, .75)} | {"七甲（100%）": pd.Series(1.0, ndx.index), "八丁：底仓 1 倍，超跌加到 1.5": 1 + .5 * d2}
    lh = []
    for a, z in (("1987", "2015"), ("2000", "2002"), ("2000", "2015"), ("2007", "2009"), ("1987", "2026")):
        for n, w in W.items():
            r = play(w)[a:z]; e = (1 + r).cumprod(); lh.append({"段": f"{a}–{z}", "做法": n, "每年": cagr(r), "收盘最深跌": (1 - e / e.cummax()).max(), "夏普": sh(r - cash[a:z]) if (sh := lambda x: x.mean() / x.std() * 252 ** .5) else 0})
    h = pd.DataFrame(lh); h.to_csv(RES / "八甲_长历史.csv", index=False, encoding="utf-8-sig"); z = h[h.段 == "1987–2015"].set_index("做法")
    t["长历史最深跌"], t["长历史每年"] = z.收盘最深跌, z.每年
    t["①税后"] = (t.税后 >= at[.24] + .03) & (t["打折后税后（估）"] >= at[.24] + .02); t["②年数"] = t["赢 QQQ 年数"] >= 8; t["③最深跌"] = t.盘中最深跌 <= .243; t["④长历史"] = (t.长历史最深跌 <= .45) & (t.长历史每年 >= z.每年["七甲（100%）"]); t["⑤保证金"] = t.维持保证金最高 <= .9
    t["五条都过"] = t[["①税后", "②年数", "③最深跌", "④长历史", "⑤保证金"]].all(axis=1)
    t.to_csv(RES / "八甲.csv", encoding="utf-8-sig"); y = pd.DataFrame(year); y.to_csv(RES / "八甲_逐年.csv", encoding="utf-8-sig")
    print(t.T.to_string()); print(y.round(3).to_string()); print(h.pivot(index="段", columns="做法", values="每年").round(3).to_string()); print(h.pivot(index="段", columns="做法", values="收盘最深跌").round(3).to_string())
    # 八丁③：底仓加超跌对比光拿底仓，五个市场
    rows = []
    for name, t0 in markets().items():
        c = (1 + t0.m + t0.rf).cumprod(); s = chart.signals(c); w = 1 + .5 * (s[chart.CHOSEN[0]] + s[chart.CHOSEN[1]]) / 2
        a, z = ("1987", "2015") if name == "纳指 100" else ("1990", "2026")
        x0, x1 = (play(v, t0.m + t0.rf, t0.rf)[a:z] - t0.rf[a:z] for v in (pd.Series(1.0, c.index), w))
        rows.append({"市场": name, "段": f"{a}–{z}", "光拿底仓夏普": sh(x0), "加超跌夏普": sh(x1), "每年多": (x1 - x0).mean() * 252})
    g = pd.DataFrame(rows); g.to_csv(RES / "八丁_市场.csv", index=False, encoding="utf-8-sig"); print(g.round(3).to_string()); print("更高的市场数", (g.加超跌夏普 > g.光拿底仓夏普).sum())
