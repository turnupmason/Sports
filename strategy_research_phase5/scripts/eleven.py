"""十一甲、乙、丙：把 2010-11 至 2015 年没看过的分钟行情接到整套账户里。每天一行的简化账，先拿 2016–2025 和分钟级引擎对。
python3 eleven.py → results/十一甲.csv、十一甲_逐年.csv、十一乙.csv、十一丙.csv"""
from before2016 import *
from beat import ndx
from first import boot, cagr
from spread import keeps
import chart

DIV, LOAN = .008, .0675
CASH = series("DGS3MO").reindex(ndx.index, method="ffill").fillna(5) / 100 / 252
VOTE = sum(chart.signals(ndx)[k] for k in chart.CHOSEN) / 4  # 四条规则平均，0 到 1
MOVE = ndx.pct_change() + DIV / 252
GAP = pd.Series(np.r_[0, np.diff(ndx.index.values).astype("timedelta64[D]").astype(float)], ndx.index)


def day_(r, sym, o):
    """日内每 1 倍的毛、换手，和该给的份量（没砍上限前）。"""
    x = play_(r, sym, o); mk = M.V1.Market({k: r[k] for k in ("o", "h", "l", "c", "v", "days", "bars", "half")}, sym)
    s = pd.Series(np.nan_to_num(np.minimum(.02 / mk.vol(14), 2.0)), pd.DatetimeIndex(mk.days)).reindex(x.index)
    return pd.DataFrame({"毛": (x.毛 / s).where(s > 0, 0), "换": (x.换 / s).where(s > 0, 0), "份": s})


def simple(d, w, cap, a, z, ci=1e-4, cs=1e-4):
    """w：每天收盘后波段（或底仓加波段）拿几倍。返回每天收益、日内那份赚的。"""
    i = ndx.index[(ndx.index >= a) & (ndx.index <= z)]; h = w.shift().reindex(i).fillna(0); d = d.reindex(i).fillna(0)
    k = np.minimum(d.份, (cap - h).clip(lower=0)); day = k * (d.毛 - d.换 * ci)
    r = day + h * MOVE[i] + (1 - h).clip(lower=0) * CASH[i] - (h - 1).clip(lower=0) * LOAN / 360 * GAP[i] - (w.reindex(i) - h).abs().fillna(0) * cs
    return r, day


def shape(r):
    e = (1 + r).cumprod(); y = (1 + r).groupby(r.index.year).prod() - 1
    return {"每年": cagr(r), "收盘最深跌": (1 - e / e.cummax()).max(), "夏普": sh(r - CASH.reindex(r.index)), "最差一年": y.min()}, y


if __name__ == "__main__":
    raw = M.V1.load("QQQ"); real = day_(raw, "x", np.where(raw["v"] > 0, raw["o"], np.nan)); r0 = load(); old = day_(r0, "x", r0["raw_o"])
    w4 = 1.5 * VOTE
    # 先验简化账：同样的成本，2016–2025
    bp = BP | {"TQQQ": (3.0,) * 3, "QQQM": (1.0,) * 3}
    for lab, o, w, cap in (("新组合（不买月末国债）", {}, w4, 1.9), ("底仓 100%＋日内", dict(share=1.0, day=2.6), w4 * 0 + 1, 2.6)):
        T = run(late=True, bp=bp, **o); r, _ = simple(real, w, cap, "2016-02-01", "2025-12-31"); j = T.index.intersection(r.index)
        print("简化账对引擎", lab, "｜每日相关", round(np.corrcoef(T.r[j], r[j])[0, 1], 4), "每年", round(cagr(T.r[j]), 4), round(cagr(r[j]), 4), "收盘最深跌", round(shape(T.r[j])[0]["收盘最深跌"], 3), round(shape(r[j])[0]["收盘最深跌"], 3))
    a, z = str(old.index[15].date()), "2015-12-31"
    q = MOVE[a:z]; sq, yq = shape(q); rows, yy = [{"": "买 QQQ 放着", **sq}], {"买 QQQ 放着": yq}
    for c in (0, .25, .5, .75, 1.0):
        for ci in (1e-4, .5e-4):
            r, d = simple(old, c + (1 - c) * w4, 1.9 + .7 * c, a, z, ci); s, y = shape(r); n = f"底仓 {c:.0%}" + ("" if ci == 1e-4 else "（日内成本按实测 0.5bp）")
            rows.append({"": n, **s, "日内赚": d.mean() * 252, "赢 QQQ 年数": (y > yq).sum()}); yy[n] = y
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "十一乙.csv", encoding="utf-8-sig"); print(a, "至", z); print(t.round(3).to_string())
    y = pd.DataFrame(yy); y.to_csv(RES / "十一甲_逐年.csv", encoding="utf-8-sig"); print(y.round(3).T.to_string())
    # 接上 2016–2026 的引擎成绩（八甲_逐年.csv）：十六年里几年赢 QQQ
    b8 = pd.read_csv(RES / "八甲_逐年.csv", index_col=0); q16 = pd.concat([yq[yq.index > 2010], b8["买 QQQ 放着"]]); rows = [{"": "买 QQQ 放着", "十六年每年": q16.add(1).prod() ** (1 / 15.93) - 1, "亏的年数": (q16 < 0).sum(), "最差一年": q16.min()}]
    for c, k in ((0, "新组合 G（0）"), (.25, "底仓 25%"), (.5, "底仓 50%"), (.75, "底仓 75%"), (1.0, "七甲（100%）")):
        for lab in ("", "（日内成本按实测 0.5bp）"):
            v = yy[f"底仓 {c:.0%}{lab}"]; v = pd.concat([v[v.index > 2010], b8[k]]); rows.append({"": f"底仓 {c:.0%}{lab}", "十六年每年": v.add(1).prod() ** (1 / 15.93) - 1, "赢 QQQ 年数": (v > q16).sum(), "亏的年数": (v < 0).sum(), "最差一年": v.min()})
    y16 = pd.DataFrame(rows); y16.to_csv(RES / "十一乙_十六年.csv", index=False, encoding="utf-8-sig"); print(y16.round(4).to_string())
    # 日内这条接上新年份，重过一遍“留得住”
    net = pd.concat([(old.份 * (old.毛 - old.换 * 1e-4))[:"2015"], (real.份 * (real.毛 - real.换 * 1e-4))["2016":]]); k = keeps(net); print("日内 2010-11 至 2026，每边 1 个基点", {a: (round(b, 3) if not isinstance(b, bool) else b) for a, b in k.items()}, "夏普", round(sh(net), 2), "t", round(sh(net) * (len(net) / 252) ** .5, 2))
    pd.DataFrame([k | {"夏普": sh(net)}]).to_csv(RES / "十一甲.csv", index=False, encoding="utf-8-sig")
    # 丙：白天上限 2.4
    n0, n1 = (simple(old, w4, cap, a, z, .5e-4)[0] for cap in (1.9, 2.4)); g0, g1 = (run(bond="IEF", late=True, **o).r for o in ({}, dict(day=2.4)))
    dn, dg = np.log1p(n1) - np.log1p(n0), np.log1p(g1) - np.log1p(g0); al = pd.concat([dn, dg]); out = []
    for n, x in (("新年份 2010-12 至 2015", dn), ("2016–2026（引擎）", dg), ("接起来", al)):
        m, lo, hi, p = boot(x, q=.95); out.append({"段": n, "每年多": m, "95%低": lo, "95%高": hi, "p": p})
    b = pd.DataFrame(out); b.to_csv(RES / "十一丙.csv", index=False, encoding="utf-8-sig"); print(b.round(4).to_string()); print("新年份最深跌", round(shape(n0)[0]["收盘最深跌"], 4), "→", round(shape(n1)[0]["收盘最深跌"], 4))
