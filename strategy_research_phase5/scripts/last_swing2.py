"""亥的后半：波段里拿掉两条留不住的顺势规则，份额给两条超跌，放进新组合。python3 last_swing2.py → results/亥_账户.csv、亥_长历史.csv"""
from beat import *  # 账户、纳指长历史、分腿、税
from first import boot

sg = chart.signals(ndx); K = chart.CHOSEN
g = M.signals("QQQ"); R = np.where(g["stale380"][:, None], np.nan, g["rules"]) * 1.5  # 账户里 15:51 算的那四条，顺序同 K
W = {"现在的四条": None, "只留两条超跌（登记的）": R[:, :2].mean(1), "旁证：拿掉顺势、不补份额": R[:, :2].sum(1) / 4, "旁证：顺势换成一直拿同样多": None, "旁证：两条顺势单独": R[:, 2:].mean(1)}
even = np.nanmean(R[(days >= FULL) & (days <= END), 2:].mean(1)) / 2
W["旁证：顺势换成一直拿同样多"] = R[:, :2].sum(1) / 4 + even

if __name__ == "__main__":
    print(K, "顺势两条平均占", round(even, 3), "倍")
    q = pd.Series(E.px("QQQ")["close"], days); q = (q + E.px("QQQ")["div"]) / q.shift() - 1
    base, rows, year = None, [], {}
    for n, w in W.items():
        T, L = run(bond="IEF", late=True, share=w, log=True); a = L_(T); b = T.nav.shift().fillna(MONEY); f = rf.reindex(T.index)
        x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0); s = x.波段 + T.利息 / b; beta, own = split(s, w, q.reindex(T.index), f)
        base = T.r if base is None else base
        m, lo, hi, p = boot(T.r - base, q=.95) if n != "现在的四条" else (0, 0, 0, 1)
        rows.append({"": n, "每年": a["年化"], "税后": taxed(T, L)["税后 24%"], "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "比现在多": m, "95%低": lo, "95%高": hi, "日内赚": x.日内.mean() * 252, "波段赚": s.mean() * 252, "波段贝塔": beta, "波段自己多赚": own * 252, "维持保证金最高": a["维持保证金最高"], "2018": a["2018"], "2022": a["2022"]})
        year[n] = (1 + T.r).groupby(T.index.year).prod() - 1
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "亥_账户.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string()); print(pd.DataFrame(year).round(3).to_string())
    cash = series("DGS3MO").reindex(ndx.index, method="ffill").fillna(5) / 100 / 252; m = ndx.pct_change()
    def play(w):
        h = w.shift().fillna(0); return h * m + (1 - h) * cash - (h - 1).clip(lower=0) * .025 / 252 - h.diff().abs().fillna(0) * 1e-4
    V = {"现在的四条": sum(sg[k] for k in K) / 4 * 1.5, "只留两条超跌（登记的）": (sg[K[0]] + sg[K[1]]) / 2 * 1.5, "旁证：拿掉顺势、不补份额": (sg[K[0]] + sg[K[1]]) / 4 * 1.5}
    V["旁证：顺势换成一直拿同样多"] = V["旁证：拿掉顺势、不补份额"] + even; V["一直拿"] = pd.Series(1.0, ndx.index)
    rows = []
    for a, z in (("1987", "2015"), ("1987", "1999"), ("2000", "2002"), ("2003", "2015"), ("2016", "2026"), ("1987", "2026")):
        for n, w in V.items():
            r = play(w)[a:z]; e = (1 + r).cumprod(); rows.append({"段": f"{a}–{z}", "波段": n, "每年": cagr(r), "收盘最深跌": (1 - e / e.cummax()).max(), "夏普": (r - cash[a:z]).mean() / r.std() * 252 ** .5})
    h = pd.DataFrame(rows).pivot(index="段", columns="波段"); h.to_csv(RES / "亥_长历史.csv", encoding="utf-8-sig")
    for c in ("每年", "收盘最深跌", "夏普"): print(c); print(h[c].round(3).to_string())
