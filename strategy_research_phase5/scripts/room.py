"""午：白天合计上限放宽。python3 room.py → results/午.csv"""
from acct import *
from acct import line as L_
from first import boot, cagr
from second import five, taxed

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
kw = dict(bond="IEF", late=True)
G, lg = run(**kw, log=True); x0 = L_(G); rows = []
for n, o in {"G 现在 1.9": {}, "白天 2.2（旁证）": dict(day=2.2), "白天 2.4（主规则）": dict(day=2.4), "白天 2.85（旁证）": dict(day=2.85), "整体放大 1.1": dict(s=1.1), "整体放大 1.2": dict(s=1.2)}.items():
    T, L = run(**kw, **o, log=True); x = L_(T)
    m, lo, hi, p = boot(np.log1p(T.r) - np.log1p(G.r), q=.95)
    h = [cagr(T.r[c]) - cagr(G.r[c]) for c in (slice("2016", "2020"), slice("2021", "2026"))]
    rows.append({"": n, **{k: x[k] for k in ("年化", "夏普", "盘中回撤", "最差一天", "2018", "2022", "维持保证金最高", "开仓保证金最高", "最大等效倍")}, **{k: v for k, v in taxed(T, L).items() if "24" in k}, "多赚": m, "95%低": lo, "95%高": hi, "p": p, "前段多": h[0], "后段多": h[1], "减半跌过30%": five(T, .5)["跌过30%"], "成本加倍年化": cagr(run(**kw, **o, bp={k: tuple(np.array(v) * 2) for k, v in BP.items()}).r)})
t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "午.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string())
