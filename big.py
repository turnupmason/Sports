"""把 day.py 的全部日内规则搬到当时成交额最大的 10 只个股（每月初按上个月的成交额重选，不用后来的赢家名单），等权。
仓位同 combo.py：单只日波动目标 2%，最多 2 倍，每只占十分之一。每边 1.5bp。
python big.py           2016–2021
python big.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import day
import fx

FOLDER, COST = fx.CACHE / "us", 1.5e-4


def book(first, last):
    want = pd.read_parquet(FOLDER / "big.parquet")
    total = {}
    for s, months in want.groupby("s").m:
        need = sorted({str(pd.Period(m) + i) for m in months for i in (-1, 0)})
        files = [f for m in need if (f := FOLDER / "big" / f"{s}_{m}.pkl").exists()]
        d = pd.concat([x for f in files if len(x := pd.read_pickle(f))])
        d = d[(d.index >= pd.Timestamp(first, tz="America/New_York") - pd.DateOffset(months=1)) & (d.index < pd.Timestamp(last, tz="America/New_York"))]
        if d.empty:
            continue
        d.to_pickle(FOLDER / "_one.pkl")
        x = day.Day("_one", "2015-01-01", "2027-01-01")
        month = x.days.to_period("M").astype(str)
        use = np.isin(month, list(months)) & (x.days >= first)
        use &= np.r_[False, np.diff(x.days).astype("timedelta64[D]").astype(int) < 10]  # 中间断过月的头一天，昨收不对
        size = np.nan_to_num(np.minimum(0.02 / x.vol, 2.0)) * use / 10
        for k, w in day.rules(x).items():
            net, _ = x.result(w * size[:, None], COST)
            gross, _ = x.result(w * size[:, None], 0)
            a, b = total.get(k, (net * 0, gross * 0))
            total[k] = (net.add(a, fill_value=0), gross.add(b, fill_value=0))
    return {k: (a[a.index >= first], b[b.index >= first], np.nan) for k, (a, b) in total.items()}


if __name__ == "__main__":
    t = day.show(book("2016-02-01", day.SEALED)).drop(columns="每天趟数")
    good = list(t.index[(t.t > 2) & (t.前半 > 0) & (t.后半 > 0)])
    print(f"{len(t)} 条，2016–2021，过关 {len(good)}\n" + t.head(15).to_string())
    if "--final" in sys.argv and good:
        print("\n2022 年以后\n" + day.show(book(day.SEALED, "2027-01-01"), good).drop(columns="每天趟数").to_string())
