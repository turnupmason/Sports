"""十二甲：底仓 c × 日内 k，额度按真实维持保证金算（≤ 净值九成）。十二乙：日内换成买卖 QQQ 本身。
python3 grid12.py → results/十二甲.csv、十二甲_逐年.csv"""
from concurrent.futures import ProcessPoolExecutor

from eleven import *
from mix import ALL, L_, Person, after, beats, five, held, legs, split, two_books  # noqa

KEEP = (3.0, 10 / 3)
CS, KS = (0, .25, .5, .75, 1.0), (1.0, 1.25, 1.5)
SPAN5 = ("2010-12-29", "2015-12-31")


def new5(old, c, k, ci=1e-4):
    """2011–2015 简化账，额度同样按维持保证金九成。"""
    w = c + (1 - c) * 1.5 * VOTE; i = ndx.index[(ndx.index >= SPAN5[0]) & (ndx.index <= SPAN5[1])]; h = w.shift().reindex(i).fillna(0); d = old.reindex(i).fillna(0)
    s = np.minimum(d.份 * k, (2.7 - .9 * h).clip(lower=0))
    return s * (d.毛 - d.换 * ci) + h * MOVE[i] + (1 - h).clip(lower=0) * CASH[i] - (h - 1).clip(lower=0) * LOAN / 360 * GAP[i] - (w.reindex(i) - h).abs().fillna(0) * 1e-4


def cell(a):
    c, k = a
    T, L = run(bond="IEF", late=True, share=c + (1 - c) * ALL, s=k, day=9.0, lim=KEEP, log=True)
    b, f = T.nav.shift().fillna(MONEY), rf.reindex(T.index); q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
    m, tax, x = L_(T), two_books(T, L), legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0); s = x.波段 + T.利息 / b; beta, own = split(s, w, q, f)
    cost = (L[L.格子 < 2].groupby("天").成本.sum().reindex(range(len(T))).fillna(0).to_numpy() / b).mean()
    r, dead = T.r - x.日内.mean() * .35 - max(own, 0) * .74, T.r - x.日内.mean() - cost
    drag = np.log1p(tax) / np.log1p(m["年化"]); y = (1 + T.r).groupby(T.index.year).prod() - 1
    raw = load(); y5 = new5(day_(raw, "x", raw["raw_o"]), c, k); s5, a5 = shape(y5)
    return {"底仓": c, "日内": k, "每年": m["年化"], "税后": tax, "打折后每年": cagr(r), "打折后税后": np.expm1(np.log1p(cagr(r)) * drag), "盘中最深跌": m["盘中回撤"], "最差一天": m["最差一天"], "最差一年": y.min(), "夏普": m["夏普"], "维持保证金最高": m["维持保证金最高"], "开仓保证金最高": m["开仓保证金最高"], "最低现金占比": m["最低现金占比"], "日内赚": x.日内.mean() * 252, "日内平均几倍": (L[L.格子 < 2].assign(a=lambda z: z.股数.abs() * z.价).groupby("天").a.sum().reindex(range(len(T))).fillna(0).to_numpy() / b).mean() * 1.5, "五年跌过30%": five(T)["跌过30%"], "日内全没了每年": cagr(dead), "过夜的日内仓": m["过夜的日内仓"],
            "2011–2015 每年": s5["每年"], "2011–2015 收盘最深跌": s5["收盘最深跌"]}, pd.concat([a5[a5.index > 2010], y])


if __name__ == "__main__":
    nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); s0, a0 = shape(MOVE[SPAN5[0]:SPAN5[1]]); y0 = pd.concat([a0[a0.index > 2010], (1 + r0).groupby(r0.index.year).prod() - 1])
    with ProcessPoolExecutor(3) as ex: got = list(ex.map(cell, [(c, k) for c in CS for k in KS]))
    t = pd.DataFrame([g[0] for g in got]); Y = pd.DataFrame({f"{c:.0%}×{k}": g[1] for (c, k), g in zip([(c, k) for c in CS for k in KS], got)}); Y.insert(0, "买 QQQ 放着", y0)
    t["16 年赢 QQQ"] = [(Y[n] > y0).sum() for n in Y.columns[1:]]
    q, qt, qd = cagr(r0), at[.24], .364
    t["①最深跌"] = t.盘中最深跌 <= .243; t["②新五年"] = t["2011–2015 每年"] >= s0["每年"]; t["③年数"] = t["16 年赢 QQQ"] >= 11; t["④保证金"] = t.维持保证金最高 <= .9; t["⑤打折"] = t.打折后税后 >= qt + .02; t["⑥日内没了"] = t.日内全没了每年 >= .8 * q
    F = ["①最深跌", "②新五年", "③年数", "④保证金", "⑤打折", "⑥日内没了"]; t["过几条"] = t[F].sum(axis=1)
    t.to_csv(RES / "十二甲.csv", index=False, encoding="utf-8-sig"); Y.to_csv(RES / "十二甲_逐年.csv", encoding="utf-8-sig")
    print("QQQ 放着：每年", round(q, 4), "税后", round(qt, 4), "2011–2015", round(s0["每年"], 4), "收盘最深跌", round(s0["收盘最深跌"], 3)); pd.set_option("display.width", 300)
    print(t.set_index(["底仓", "日内"])[[c for c in t.columns if c not in F + ["底仓", "日内"]]].round(3).T.to_string()); print(t.set_index(["底仓", "日内"])[F + ["过几条"]].T.to_string()); print(Y.round(3).T.to_string())
