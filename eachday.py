"""每个品种配自己的一套日内策略：基金和常年成交最大的个股，每年年初各自从 day.py 的 55 条里挑以往（扣成本后）最好的一条，接下来一年只用那条，各品种等权。
仓位同在用的策略：单个品种日波动目标 2%，最多 2 倍。成本每边 = 2 倍真实半个价差（half.json，按报价量的），至少 1bp。
python eachday.py           2019–2021
python eachday.py --final   2022 年以后，只应该看一次"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import combo
import day
import fx
from options import stats

FOLDER = fx.CACHE / "us"
FUNDS = "SPY QQQ IWM DIA GLD TLT SMH USO XLE SLV EEM XLF XLK HYG FXI GDX UNG FXE".split()
STOCKS = "AAPL MSFT AMZN TSLA GOOGL NVDA AMD".split()


def table(s, half):
    """每天 × 每条规则的净收益。个股只算当月在成交额前十名单里的日子。"""
    keep = None
    if s in STOCKS:
        months = pd.read_parquet(FOLDER / "big.parquet").query("s == @s").m
        need = sorted({str(pd.Period(m) + i) for m in months for i in (-1, 0)})
        pd.concat([x for m in need if (f := FOLDER / "big" / f"{s}_{m}.pkl").exists() and len(x := pd.read_pickle(f))]).to_pickle(FOLDER / f"_one_{s}.pkl")
        keep, s = set(months), f"_one_{s}"
    d = day.Day(s, "2016-01-04", "2027-01-01")
    if len(d.days) < 700:  # 太冷清，很多分钟没成交
        return None
    size = np.nan_to_num(np.minimum(0.02 / d.vol, 2.0))
    if keep is not None:
        size = size * np.isin(d.days.to_period("M").astype(str), list(keep)) * np.r_[False, (np.diff(d.days) / np.timedelta64(1, "D")) < 10]
    return pd.DataFrame({k: d.result(w * size[:, None], max(2 * half, 1) * 1e-4)[0] for k, w in day.rules(d).items() if "对照" not in k})


if __name__ == "__main__":
    half = {"SPY": .2, "QQQ": .33, "IWM": .35, "DIA": .5} | json.loads((FOLDER / "half.json").read_text())
    late = "--final" in sys.argv
    years = range(2022, 2027) if late else range(2019, 2022)
    legs, chosen = {}, {}
    names = FUNDS + STOCKS
    if not (FOLDER / "eachday.pkl").exists():
        with Pool(4) as p:
            pd.to_pickle(dict(zip(names, p.starmap(table, [(s, half[s]) for s in names], chunksize=1))), FOLDER / "eachday.pkl")
    for s, t in pd.read_pickle(FOLDER / "eachday.pkl").items():
        if t is None:
            continue
        parts = []
        for y in years:
            old, new = t[t.index.year < y], t[t.index.year == y]
            old = old[(old != 0).any(axis=1)]
            if len(old) < 400:
                continue
            k = (old.mean() / old.std()).idxmax()
            chosen[s, y] = k
            parts.append(new[k])
        if parts:
            legs[s] = pd.concat(parts)
    x = pd.DataFrame(legs).fillna(0)
    z = combo.legs(1)
    ours = (z.日内 + z.波段).reindex(x.index).fillna(0)
    rows = {s: stats(x[s], ours, 0, 252) for s in x} | {"全部等权": stats(x.mean(axis=1), ours, 0, 252), "只有基金": stats(x[[s for s in FUNDS if s in x]].mean(axis=1), ours, 0, 252), "只有个股": stats(x[[s for s in STOCKS if s in x]].mean(axis=1), ours, 0, 252)}
    print(pd.DataFrame(rows).T.drop(columns=["期数", "胜率", "最惨一期"]).astype(float).assign(挑中=pd.Series({s: "；".join(dict.fromkeys(chosen[s, y] for y in years if (s, y) in chosen)) for s in x})).round(3).to_string())
    print("我们自己的夏普", round(ours.mean() / ours.std() * 252 ** .5, 2))
