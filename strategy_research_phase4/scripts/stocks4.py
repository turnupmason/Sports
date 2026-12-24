"""D 分红月、E 财报前后、S 分拆：用全市场个股日线（含退市）。先跑 build 存成宽表，再跑 python3 stocks4.py。"""
import sys

import numpy as np
import pandas as pd

import prem as P

sys.path.insert(0, str(P.ROOT))
US, BOX = P.C / "us", P.P4 / "wide.pkl"
COST, BORROW = 5e-4, .01


def build():
    import swing
    p, ok = swing.load()
    raw = pd.read_parquet(US / "daily_raw.parquet", columns=["s", "t", "c"])
    raw = raw[raw.s.isin(ok.columns)].astype({"s": str}).pivot(index="t", columns="s", values="c").reindex(index=ok.index, columns=ok.columns).astype("float32")
    pd.to_pickle({"c": p["c"], "o": p["o"], "v": p["v"], "raw": raw, "ok": ok}, BOX)


def load():
    b = pd.read_pickle(BOX)
    c, raw, ok = b["c"], b["raw"], b["ok"]
    d = pd.read_parquet(P.P4 / "div.parquet")
    d = d[d.s.isin(c.columns)].assign(ex=lambda x: pd.to_datetime(x.ex)).drop_duplicates(["s", "ex", "rate"])
    paid = d.pivot_table(index="ex", columns="s", values="rate", aggfunc="sum").reindex(index=c.index, columns=c.columns).fillna(0)
    last = c.ffill(limit=5)
    r = ((c + paid * c / raw) / last.shift() - 1).clip(-.95, 3).fillna(0).astype("float32")
    return r, ok, b["v"], d[~d.special.astype(bool)]


def net(w, r, legs=True):
    """w：收盘定的目标仓位（买为正、空为负），第二天起生效。"""
    rf = P.base().rf.reindex(r.index).fillna(0)
    gross = (w.shift() * r).sum(axis=1)
    lend = w.sum(axis=1).shift()  # 多空等额时为 0
    return gross - lend * rf - w.diff().abs().sum(axis=1) * COST - w.clip(upper=0).abs().sum(axis=1).shift() * BORROW / 252


def even(x, floor=20):
    x = x.astype("float32")
    return x.div(np.maximum(x.sum(axis=1), floor), axis=0)


def D(r, ok, div, mode="主"):
    ix, m = r.index, r.index.to_period("M")
    hit = pd.crosstab(div.ex.dt.to_period("M"), div.s).reindex(index=m.unique(), columns=r.columns).fillna(0) > 0
    year = hit.astype("float32").rolling(12).max() > 0  # 截至这个月底的过去 12 个月
    due = hit.shift(2) | hit.shift(5) | hit.shift(8) | hit.shift(11)  # 下个月往回数 3、6、9、12 个月
    ends = pd.Series(ix, ix).groupby(m).last()
    a = {t: ok.loc[t] & year.loc[k] & due.loc[k].astype(bool) for k, t in ends.items()}
    b = {t: ok.loc[t] & year.loc[k] & ~due.loc[k].astype(bool) for k, t in ends.items()}
    spread = lambda x: even(pd.DataFrame(x).T).reindex(ix).ffill().fillna(0)
    return net(spread(a) - spread(b), r)


def E(r, ok, v, before=3, after=1):
    x = v / v.rolling(20).mean().shift()
    peak = (x >= x.rolling(61, center=True, min_periods=31).max()) & (x >= 2)
    hold = peak.shift(252 - before).fillna(False).astype("float32").rolling(before + after + 1, min_periods=1).max() > 0  # 这天的收益要拿
    w = even(hold.shift(-1).fillna(False) & ok)
    return net(w - even(ok).mul(w.sum(axis=1), axis=0), r)


def S(r):
    e = pd.read_parquet(P.P4 / "spin.parquet")
    e = e[e.new_symbol.isin(r.columns)]
    c = pd.read_pickle(BOX)["c"]
    w, used = pd.DataFrame(0.0, r.index, r.columns), []
    for s in e.new_symbol.unique():
        i = r.index.get_loc(c[s].first_valid_index())
        if i + 20 < len(r) and i > 5:
            w.loc[r.index[i + 20:i + 146], s] = 1
            used.append(str(r.index[i])[:10])
    w = even(w, 10)
    h = P.etf().IWM.pct_change(fill_method=None).reindex(r.index).fillna(0)
    k = w.sum(axis=1)
    rf = P.base().rf.reindex(r.index).fillna(0)
    return net(w, r) - k.shift() * (h - rf) - k.diff().abs() * 1e-4 - k.shift() * BORROW / 252, used


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        sys.exit(build())
    import r1
    r, ok, v, div = load()
    spin, used = S(r)
    print("分拆可用", len(used), "件，2022 年以前", sum(x < "2022" for x in used))
    main = {"D 分红月": D(r, ok, div)["2017":], "E 财报前后": E(r, ok, v)["2017-02":], "S 分拆新公司": spin}
    side = {"E 财报前后": {"前 5 天到前 1 天": E(r, ok, v, 5, -1)["2017-02":], "只前后各 1 天": E(r, ok, v, 1, 1)["2017-02":]}}
    t = pd.DataFrame([x for n, y in main.items() for x in r1.table(n, y, side.get(n, {}))])
    t.to_csv(P.ROOT / "strategy_research_phase4/results/r2.csv", index=False)
    pd.DataFrame(main).to_pickle(P.P4 / "main2.pkl")
    print(t.round(4).to_string(index=False))
