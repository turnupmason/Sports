"""给用户选的总表：过了线的补丁装在一起。只列，不挑。引擎从 2016-02 起，2010-12-29 至 2016-01 用差价合约的简化账补上，不断档。
python3 offer.py → results/总表.csv、总表_逐年.csv、总表_逐日.parquet"""
from concurrent.futures import ProcessPoolExecutor

from eleven import *
from first import boot
from mix import ALL, L_, beats, five, held, legs, split, two_books  # noqa

PICK = {"现在的（上限 1.9）": (0, 1.9), "底仓 0，上限 2.4": (0, 2.4), "底仓 50%，上限 2.4": (.5, 2.4), "底仓 75%，上限 2.4": (.75, 2.4), "底仓 100%，上限 2.6": (1.0, 2.6)}
KW = dict(bond="IEF", late=True)
A, Z = "2010-12-31", "2016-01-29"
YR = lambda r: (1 + r).groupby(r.index.year).prod() - 1
G16 = lambda r: (1 + r).prod() ** (252 / len(r)) - 1


def cell(c, cap):
    """c：底仓几成；会变的话给一对（引擎日历上的数组，纳指日历上的序列）。"""
    ce, c = c if isinstance(c, tuple) else (c, c); o = KW | dict(day=cap) | (dict(share=ce + (1 - ce) * ALL) if np.any(ce) else {})
    T, L = run(**o, log=True); m, tax, b, f = L_(T), two_books(T, L), T.nav.shift().fillna(MONEY), rf.reindex(T.index)
    q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
    x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0); s = x.波段 + T.利息 / b; own = split(s, w, q, f)[1]
    r = T.r - x.日内.mean() * .35 - max(own, 0) * .74; drag = np.log1p(tax) / np.log1p(m["年化"]); 
    raw = load(); old = day_(raw, "x", raw["raw_o"]); w4 = 1.5 * VOTE; full = [pd.concat([simple(old, c + (1 - c) * w4, cap, A, Z, ci)[0], T.r])["2011":] for ci in (1e-4, .5e-4)]
    st = {"成本加倍每年": run(**o, bp={k: tuple(np.array(v) * 2) for k, v in BP.items()}).r, "整段借不到券每年": run(**o, inv=True).r, "日内只剩 65%每年": T.r - x.日内.mean() * .35}
    return {"每年": m["年化"], "税后": tax, "打折后税后": np.expm1(np.log1p(cagr(r)) * drag), "盘中最深跌": m["盘中回撤"], "最差一天": m["最差一天"], "夏普": m["夏普"], "维持保证金最高": m["维持保证金最高"], "最低现金占比": m["最低现金占比"], "五年跌过30%": five(T)["跌过30%"], **{k: cagr(v) for k, v in st.items()}}, full


if __name__ == "__main__":
    nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); q = pd.concat([MOVE[A:Z], r0])["2011":]; y0 = YR(q); dd = lambda r: (1 - (1 + r).cumprod() / (1 + r).cumprod().cummax()).max()
    with ProcessPoolExecutor(3) as ex: got = dict(zip(PICK, ex.map(cell, *zip(*PICK.values()))))
    rows, Y, D = [{"": "买 QQQ 放着", "每年": cagr(r0), "税后": at[.24], "打折后税后": at[.24], "盘中最深跌": .364, "十六年每年（1bp）": G16(q), "十六年收盘最深跌": dd(q), "亏的年数": (y0 < 0).sum(), "最差一年": y0.min()}], {"买 QQQ 放着": y0}, {"买 QQQ 放着": q}
    for n, (m, (a, b)) in got.items():
        u, v = YR(a), YR(b); Y[n], Y[n + "（日内 0.5bp）"], D[n] = u, v, b
        rows.append({"": n, **m, "十六年每年（1bp）": G16(a), "十六年每年（0.5bp）": G16(b), "十六年收盘最深跌": dd(b), **dict(zip(("十六年每年比 QQQ 多（0.5bp）", "多·95%低", "多·95%高"), (1 + G16(q)) * np.expm1(boot(np.log1p(b) - np.log1p(q), q=.95)[:3]))), "赢 QQQ 年数（1bp）": (u > y0).sum(), "赢 QQQ 年数（0.5bp）": (v > y0).sum(), "亏的年数": (u < 0).sum(), "最差一年": u.min()})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "总表.csv", encoding="utf-8-sig"); Y = pd.DataFrame(Y); Y.to_csv(RES / "总表_逐年.csv", encoding="utf-8-sig"); D = pd.DataFrame(D); assert D.notna().all().all(); D.to_parquet(RES / "总表_逐日.parquet")
    print(t.T.round(4).to_string()); print(Y[[c for c in Y if "bp" not in c]].round(3).to_string()); print(D.index[0].date(), D.index[-1].date(), len(D), "2016-01：", {k: round((1 + D[k]["2016-01"]).prod() - 1, 3) for k in D})
