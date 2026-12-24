"""壬：个股隔夜惯性。python3 night_stocks.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategy_research_phase4/scripts"))
import prem as P  # noqa
import stocks4 as S  # noqa

N, LOOK = 50, 21


def parts():
    b = pd.read_pickle(S.BOX)
    c, o, ok = b["c"], b["o"], b["ok"]
    d = pd.read_parquet(P.P4 / "div.parquet")
    d = d[d.s.isin(c.columns)].assign(ex=lambda x: pd.to_datetime(x.ex)).drop_duplicates(["s", "ex", "rate"])
    paid = d.pivot_table(index="ex", columns="s", values="rate", aggfunc="sum").reindex(index=c.index, columns=c.columns).fillna(0)
    night = ((o + paid * c / b["raw"]) / c.shift() - 1).clip(-.5, .5).astype("float32")  # 除息日把股息加回来
    return night, (c / o - 1).clip(-.5, .5).astype("float32"), ok


def book(night, ok, cost=2e-4, borrow=.01, short=True):
    sig = night.fillna(0).rolling(LOOK).sum().where(ok & night.notna())
    k = sig.rank(axis=1, ascending=False, method="first")
    n = sig.notna().sum(axis=1)
    up, dn = (k <= N), k.gt(n - N, axis=0) & sig.notna()
    nx = night.shift(-1).fillna(0)
    a, b, m = (nx.where(z).mean(axis=1) for z in (up, dn, ok & sig.notna()))
    x = (a - 2 * cost) - (b + 2 * cost) - borrow / 252 if short else a - 2 * cost - m
    return x.shift().where(n.shift() >= 200).dropna(), pd.DataFrame({"买的": a, "空的": b, "全体": m}).shift()


if __name__ == "__main__":
    night, day, ok = parts()
    q = P.etf().QQQ.pct_change(fill_method=None)
    rows = []
    for name, kw in {"主规则": {}, "每边 1 个基点": dict(cost=1e-4), "每边 3 个基点": dict(cost=3e-4), "零成本": dict(cost=0, borrow=0), "只买不空，减全体平均": dict(short=False)}.items():
        x, w = book(night, ok, **kw)
        for seg, (a, b) in {"挑选段": ("2017", "2021"), "封存段": ("2022", "2026")}.items():
            rows.append({"规则": name, "段": seg, **P.line(x[a:b]), "和QQQ相关": x[a:b].corr(q.reindex(x[a:b].index))})
        if name == "主规则":
            x.to_pickle(P.P4 / "main5.pkl")
            print((w.groupby(w.index.year).mean() * 1e4).round(2).T.to_string())
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "strategy_research_phase5/results/壬.csv", index=False, encoding="utf-8-sig")
    print(t.round(4).to_string(index=False))
