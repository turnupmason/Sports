"""十四甲：底仓的慢刹车。每月末两条老规则都坏，才收掉底仓、退回新组合。python3 brake14.py → results/十四甲.csv、_市场、_逐年、_开关"""
from offer import *
from last_swing import markets
from volbase import play, sh


def slow(c, cash):
    """1 拿底仓，0 收掉。c：指数；cash：每天的短债利息。历史不够 12 个月时照拿。"""
    k = pd.Series(c.index.to_period("M"), c.index); e = k.ne(k.shift(-1)); m, b = c[e], (1 + cash).cumprod()[e]
    bad = (m <= m.rolling(10).mean()) & (m / m.shift(12) <= b / b.shift(12)); return (1.0 - bad).reindex(c.index).ffill().fillna(1.0)


def deep(r):
    e = (1 + r).cumprod(); return (1 - e / e.cummax()).max()


if __name__ == "__main__":
    on = slow(ndx, CASH); prev = slow(ndx.shift().bfill(), CASH); w4 = 1.5 * VOTE
    k = pd.Series(ndx.index.to_period("M"), ndx.index); e = k.ne(k.shift(-1)); d = on[e].diff().fillna(0); s = d[d != 0]
    pd.DataFrame({"日期": s.index.date, "动作": np.where(s < 0, "收掉底仓", "拿回底仓"), "纳指": ndx[s.index].to_numpy()}).to_csv(RES / "十四甲_开关.csv", index=False, encoding="utf-8-sig")
    print("开关：", [(str(i.date()), int(v), round(ndx[i])) for i, v in s.items()]); print("收着的月份占比", {f"{a}–{z}": round(1 - on[e][a:z].mean(), 3) for a, z in (("1987", "2015"), ("2011", "2026"))}, "改用前一天收盘不一样的月份", int((on[e] != prev[e]).sum()), "/", int(e.sum()))
    rows, G = [], []
    for name, t in markets().items():
        r = t.m + t.rf; c0 = (1 + r).cumprod(); g = slow(c0, t.rf); v = 1.5 * sum(chart.signals(c0)[x] for x in chart.CHOSEN) / 4
        for a, z in {"美国全市场": (("1931", "1989"), ("1990", "2026"))}.get(name, (("1990", "2026"),)) + ((("1987", "2015"),) if name == "纳指 100" else ()):
            for c in (.5, .75):
                x0, x1 = (play(b + (1 - b) * v, r, t.rf)[a:z] for b in (c + 0 * g, c * g))
                G.append({"市场": name, "段": f"{a}–{z}", "底仓": c, "每年·不装": cagr(x0), "每年·装": cagr(x1), "最深跌·不装": deep(x0), "最深跌·装": deep(x1), "夏普·不装": sh(x0 - t.rf[a:z]), "夏普·装": sh(x1 - t.rf[a:z])})
    g = pd.DataFrame(G); g.to_csv(RES / "十四甲_市场.csv", index=False, encoding="utf-8-sig"); print(g.round(3).to_string())
    od = on.reindex(days, method="ffill").to_numpy(); nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); q = pd.concat([MOVE[A:Z], r0])["2011":]; y0 = YR(q)
    P = {f"底仓 {c:.0%}{n}": b for c in (.5, .75) for n, b in (("", c), ("＋慢刹车", (od * c, on * c)))}
    with ProcessPoolExecutor(3) as ex: got = dict(zip(P, ex.map(cell, P.values(), [2.4] * len(P))))
    Y = {"买 QQQ 放着": y0}
    for n, (m, (a, b)) in got.items():
        u, v = YR(a), YR(b); Y[n] = u; rows.append({"": n, **m, "十六年每年（1bp）": G16(a), "十六年每年（0.5bp）": G16(b), "十六年收盘最深跌": deep(b), "赢 QQQ 年数（1bp）": (u > y0).sum(), "赢 QQQ 年数（0.5bp）": (v > y0).sum(), "最差一年": u.min()})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "十四甲.csv", encoding="utf-8-sig"); Y = pd.DataFrame(Y); Y.to_csv(RES / "十四甲_逐年.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string()); print(Y.round(3).to_string())
    for c in (.5, .75):
        L = g[(g.市场 == "纳指 100") & (g.段 == "1987–2015") & (g.底仓 == c)].iloc[0]; o = g[(g.底仓 == c) & (g.段 != "1987–2015")]; a, b = t.loc[f"底仓 {c:.0%}"], t.loc[f"底仓 {c:.0%}＋慢刹车"]
        print(f"底仓 {c:.0%}", {"①": bool(L["最深跌·装"] <= .40 and L["每年·装"] >= L["每年·不装"] - .005), "②": (int((o["最深跌·装"] < o["最深跌·不装"]).sum()), int((o["夏普·装"] >= o["夏普·不装"]).sum()), len(o)), "③": round(b["打折后税后"] - a["打折后税后"], 4), "④": int(b["赢 QQQ 年数（1bp）"] - a["赢 QQQ 年数（1bp）"])})
