"""十甲：超跌两条加一道闸，过去三年隔日涨跌的相关小于 0 才用。python3 gate.py → results/十甲.csv、十甲_账户.csv"""
from beat import *  # 账户、纳指长历史、分腿、税
from first import boot
from last_swing import markets, own, sh

K = chart.CHOSEN


def gate(r, n=756):
    """1 开 0 关，用到昨天为止的 n 天；还不够 n 天是 NaN。"""
    c = r.rolling(n).corr(r.shift()).shift()
    return (c < 0).where(c.notna()) * 1.0


if __name__ == "__main__":
    rows, off, on = [], {}, {}
    for name, t in markets().items():
        s = chart.signals((1 + t.m + t.rf).cumprod()); w = (s[K[0]] + s[K[1]]) / 2; g = gate(t.m + t.rf)
        (_, a), (_, b) = own(t, w), own(t, w * g.fillna(0))
        was = g.shift().reindex(a.index)  # 当天拿着的仓是昨天收盘定的
        for lab, z in ((("1931", "1989"),) if name == "美国全市场" else ()) + (("1990", "2026"),):
            k = was[lab:z].notna(); x, y, o = a[lab:z][k], b.reindex(a.index)[lab:z][k], was[lab:z][k]
            year = lambda v: v.groupby(v.index.year).sum()
            rows.append({"市场": name, "段": f"{x.index[0].year}–{z}", "开着的日子": o.mean(), "不加闸每年多赚": x.mean() * 252, "加闸每年多赚": y.mean() * 252, "不加闸 t": sh(x) * (len(x) / 252) ** .5, "加闸 t": sh(y) * (len(y) / 252) ** .5, "不加闸为正的年份": (year(x) > 0).mean(), "加闸为正的年份": (year(y)[o.groupby(o.index.year).mean() > 0] > 0).mean(), "关掉那些天每年": x[o == 0].mean() * 252, "开着那些天每年": x[o == 1].mean() * 252})
            off[name, lab], on[name, lab] = x[o == 0], x[o == 1]
    t = pd.DataFrame(rows); t.to_csv(RES / "十甲.csv", index=False, encoding="utf-8-sig"); print(t.round(3).to_string())
    for n, d in (("关掉", off), ("开着", on)):
        v = pd.concat(d, axis=1, sort=True).mean(axis=1); print(n, "合起来每年多赚", round(v.mean() * 252, 4), "t", round(sh(v) * (len(v) / 252) ** .5, 2), "天数", len(v))
    r = ndx.pct_change(); g = gate(r); print("纳指闸门每年开着的比例"); print(g.groupby(g.index.year).mean().round(2).to_dict())
    c = r.rolling(756).corr(r.shift()); print("现在的相关", round(c.iloc[-1], 3), "历年末", c.groupby(c.index.year).last().round(2).to_dict())
    S = M.signals("QQQ"); R = np.where(S["stale380"][:, None], np.nan, S["rules"]) * 1.5; G = g.reindex(days, method="ffill").to_numpy()
    base, rows = None, []
    for n, w in {"现在的四条": None, "超跌两条加闸": R[:, :2].sum(1) / 4 * G + R[:, 2:].sum(1) / 4}.items():
        T, L = run(bond="IEF", late=True, share=w, log=True); a = L_(T); base = T.r if base is None else base
        m, lo, hi, p = boot(T.r - base, q=.95) if w is not None else (0, 0, 0, 1)
        rows.append({"": n, "每年": a["年化"], "税后": taxed(T, L)["税后 24%"], "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "比现在多": m, "95%低": lo, "95%高": hi} | {str(y): v for y, v in ((1 + T.r).groupby(T.index.year).prod() - 1).items()})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "十甲_账户.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string())
