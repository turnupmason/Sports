"""给用户选的总表：过了线的补丁装在一起。只列，不挑。python3 offer.py → results/总表.csv、总表_逐年.csv"""
from concurrent.futures import ProcessPoolExecutor

from eleven import *
from mix import ALL, L_, beats, five, held, legs, split, two_books  # noqa

PICK = {"现在的（上限 1.9）": (0, 1.9), "底仓 0，上限 2.4": (0, 2.4), "底仓 50%，上限 2.4": (.5, 2.4), "底仓 75%，上限 2.4": (.75, 2.4), "底仓 100%，上限 2.6": (1.0, 2.6)}
KW = dict(bond="IEF", late=True)


def cell(n):
    c, cap = PICK[n]; o = KW | dict(day=cap) | (dict(share=c + (1 - c) * ALL) if c else {})
    T, L = run(**o, log=True); m, tax, b, f = L_(T), two_books(T, L), T.nav.shift().fillna(MONEY), rf.reindex(T.index)
    q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
    x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0); s = x.波段 + T.利息 / b; own = split(s, w, q, f)[1]
    r = T.r - x.日内.mean() * .35 - max(own, 0) * .74; drag = np.log1p(tax) / np.log1p(m["年化"]); y = (1 + T.r).groupby(T.index.year).prod() - 1
    raw = load(); old = day_(raw, "x", raw["raw_o"]); w4 = 1.5 * VOTE; y5 = [shape(simple(old, c + (1 - c) * w4, cap, "2010-12-29", "2015-12-31", ci)[0])[1] for ci in (1e-4, .5e-4)]; y5 = [z[z.index > 2010] for z in y5]
    st = {"成本加倍每年": run(**o, bp={k: tuple(np.array(v) * 2) for k, v in BP.items()}).r, "整段借不到券每年": run(**o, inv=True).r, "日内只剩 65%每年": T.r - x.日内.mean() * .35}
    return {"每年": m["年化"], "税后": tax, "打折后税后": np.expm1(np.log1p(cagr(r)) * drag), "盘中最深跌": m["盘中回撤"], "最差一天": m["最差一天"], "夏普": m["夏普"], "维持保证金最高": m["维持保证金最高"], "最低现金占比": m["最低现金占比"], "五年跌过30%": five(T)["跌过30%"], **{k: cagr(v) for k, v in st.items()}}, y5, y


if __name__ == "__main__":
    nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); s0, a0 = shape(MOVE["2010-12-29":"2015-12-31"]); y0 = pd.concat([a0[a0.index > 2010], (1 + r0).groupby(r0.index.year).prod() - 1]); G16 = lambda y: y.add(1).prod() ** (1 / 15.93) - 1
    with ProcessPoolExecutor(3) as ex: got = dict(zip(PICK, ex.map(cell, PICK)))
    rows, Y = [{"": "买 QQQ 放着", "每年": cagr(r0), "税后": at[.24], "打折后税后": at[.24], "盘中最深跌": .364, "十六年每年（1bp）": G16(y0), "最差一年": y0.min()}], {"买 QQQ 放着": y0}
    for n, (m, y5, y) in got.items():
        a, b = (pd.concat([z, y]) for z in y5); Y[n] = a; Y[n + "（日内 0.5bp）"] = b
        rows.append({"": n, **m, "十六年每年（1bp）": G16(a), "十六年每年（0.5bp）": G16(b), "赢 QQQ 年数（1bp）": (a > y0).sum(), "赢 QQQ 年数（0.5bp）": (b > y0).sum(), "亏的年数": (a < 0).sum(), "最差一年": a.min()})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "总表.csv", encoding="utf-8-sig"); Y = pd.DataFrame(Y); Y.to_csv(RES / "总表_逐年.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string()); print(Y[[c for c in Y if "bp" not in c]].round(3).to_string())
