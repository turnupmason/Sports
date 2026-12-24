"""A 月末国债细查：每月倒数第几天赚、哪种基金、哪年、去掉平时的涨跌、加成本、晚买早卖。只描述，不拿来重选规则。"""
import numpy as np
import pandas as pd

import prem as P

d, p = P.base(), P.etf()
rf = d.rf.reindex(p.index)
R = P.ROOT / "strategy_research_phase4/results"
if __name__ == "__main__":
    k = P.left(d.index)
    f = pd.Series(1, d.index).groupby([d.index.year, d.index.month]).cumsum()
    lab = pd.Series(np.where(k <= 10, -k, np.where(f <= 10, f, 0)), d.index)
    prof = pd.DataFrame({n: d.bond[a:b].groupby(lab[a:b]).mean() * 1e4 for n, (a, b) in {"1962–1989": ("1962", "1989"), "1990–2018": ("1990", "2018"), "2019–2026": ("2019", "2026")}.items()})
    prof.index = [f"月末倒数第 {-i} 天" if i < 0 else (f"月初第 {i} 天" if i else "中间") for i in prof.index]
    print("每天平均超额（bp，10 年国债）\n", prof.round(1).to_string())
    prof.to_csv(R / "a_profile.csv")
    held = (k <= 5).reindex(p.index)
    rows = []
    for s in "SHY IEI IEF TLH TLT EDV ZROZ TMF UBT GOVT AGG LQD VCLT MUB TIP HYG SPY QQQ GLD".split():
        x = (p[s].pct_change(fill_method=None) - rf).dropna()
        h = held.reindex(x.index).astype(bool)
        for a, b in (("2016", "2018"), ("2019", "2026")):
            y, m = x[a:b], h[a:b]
            z = y.where(m, 0) - (m.astype(int).diff().abs().fillna(0)) * P.BP.get(s, 3) * 1e-4
            rows.append({"基金": s, "段": f"{a}–{b}", "月末 5 天每月 bp": y[m].mean() * 5e4, "其余每 5 天 bp": y[~m].mean() * 5e4, "净年化": z.mean() * 252, "夏普": z.mean() / z.std() * 252 ** .5, "t": P.nw(z), "比平时多的 t": (y[m].mean() - y[~m].mean()) / (y[m].var() / m.sum() + y[~m].var() / (~m).sum()) ** .5})
    t = pd.DataFrame(rows)
    t.to_csv(R / "a_funds.csv", index=False)
    print(t[t.段 == "2019–2026"].round(3).to_string(index=False))
    y = pd.DataFrame({"IEF": P.A(), "TLT": (p.TLT.pct_change(fill_method=None) - rf).where(held, 0).fillna(0) - held.astype(int).diff().abs().fillna(0) * 1e-4})
    print("逐年净超额 %\n", (y.groupby(y.index.year).sum() * 100).loc[1990:].round(1).T.to_string())
    print("敏感度（1990–2018 / 2019–2026 夏普）")
    for n in range(1, 11):
        x = P.A(n)
        print(f"  拿最后 {n} 天 {P.line(x['1990':'2018'])['夏普']:.2f} / {P.line(x['2019':])['夏普']:.2f}", end="；")
