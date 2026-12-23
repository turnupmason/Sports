"""每只股票配自己的一套：每年年初，对过去一年成交额最大的 400 只个股，各自在 sweep.py 的全部日线规则（约 1,300 条）里挑以往最好的一条，接下来一年只用那条。
成绩都扣掉这只股票自己的涨跌（β），每次换手 5bp，做空另付每年 1% 借券费。含退市股。每年的选择只用当时看得到的数据。
python each.py build N/4      分四份算每只股票每条规则每天的收益，存成每年的统计
python each.py                2019–2021 按几种挑法的结果
python each.py --final        2022 年以后，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import fx
import sweep

FOLDER = fx.CACHE / "us" / "each"
YEARS = range(2016, 2027)


def names():
    """{年份: 当年能做的股票}，按上一年的成交额。"""
    d = pd.read_parquet(fx.CACHE / "us" / "daily_raw.parquet", columns=["s", "t", "c", "v"])
    d["m"] = d.c * d.v
    g = d.groupby([d.t.dt.year, d.s.astype(str)], observed=True).m.agg(["sum", "size"])
    return {y: set(g.loc[y - 1].query("size > 200")["sum"].nlargest(400).index) for y in range(2019, 2027)}


def build(part):
    FOLDER.mkdir(exist_ok=True)
    every = sorted(set().union(*names().values()))[part::4]
    d = pd.read_parquet(fx.CACHE / "us" / "daily_split.parquet", filters=[("s", "in", every)])
    d["s"] = d.s.astype(str)
    for s, x in d.groupby("s"):
        x = x.set_index("t").sort_index()[list("ohlcv")].astype(float)
        if len(x) < 300 or (FOLDER / f"{s}.parquet").exists():
            continue
        rule = list(sweep.expand(sweep.indicators(*(x[k] for k in "ohlcv"))))
        w = np.array([r[1] for r in rule], np.float32).T
        move = (x.o.shift(-2) / x.o.shift(-1) - 1).clip(-.95, 3).fillna(0).to_numpy(np.float32)[:, None]  # 今晚定信号，明早开盘成交，后天开盘算账
        turn = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1]), np.float32), w]), axis=0))
        net = w * move - turn * 5e-4 - np.maximum(-w, 0) * .01 / 252
        year = x.index.year
        out = {}
        for y in YEARS:  # 每年存够算均值、方差、β 的数，再存每天收益太大
            k = year == y
            if k.any():
                out[y] = np.array([net[k].sum(0), (net[k] ** 2).sum(0), (net[k] * move[k]).sum(0), np.full(w.shape[1], move[k].sum()), np.full(w.shape[1], (move[k] ** 2).sum()), np.full(w.shape[1], k.sum())])
        pd.DataFrame({f"{y}_{i}": v[i] for y, v in out.items() for i in range(6)}, [r[0] for r in rule], dtype="float64").to_parquet(FOLDER / f"{s}.parquet")
    print("份", part, "完", flush=True)


def score(p, years):
    """以往这些年合起来，每条规则扣掉股票自身涨跌后的 t 和 β。"""
    a = sum(p[[f"{y}_{i}" for i in range(6)]].to_numpy() for y in years if f"{y}_0" in p)
    n = a[:, 5]
    mx, mb = a[:, 0] / n, a[:, 3] / n
    vb = a[:, 4] / n - mb ** 2
    beta = (a[:, 2] / n - mx * mb) / vb
    var = a[:, 1] / n - mx ** 2 - beta ** 2 * vb
    return np.where(var > 1e-10, (mx - beta * mb) / np.sqrt(np.maximum(var, 1e-10)) * n ** .5, 0), beta


if __name__ == "__main__":
    if "build" in sys.argv:
        build(int(sys.argv[2]))
        sys.exit()
    can, rows = names(), []
    for f in FOLDER.glob("*.parquet"):
        p = pd.read_parquet(f)
        for y in range(2022, 2027) if "--final" in sys.argv else range(2019, 2022):
            past = [q for q in YEARS if q < y and f"{q}_0" in p]
            if f.stem not in can[y] or f"{y}_0" not in p or sum(p[f"{q}_5"].iloc[0] for q in past) < 500:
                continue
            t, beta = score(p, past)
            now = p[[f"{y}_{i}" for i in range(6)]].to_numpy()
            made = now[:, 0] - beta * now[:, 3]  # 接下来一年赚的，减去按以往 β 跟着股票涨跌的部分
            k = np.argsort(-t)
            rows.append({"年": y, "股票": f.stem, "以往 t": t[k[0]], "规则": p.index[k[0]], "最好 1 条": made[k[0]], "最好 10 条平均": made[k[:10]].mean(), "随便一条": made.mean(), "最差 1 条": made[k[-1]]})
    r = pd.DataFrame(rows)
    print(f"{len(r)} 个股票年；挑中的规则以往 t 平均 {r['以往 t'].mean():.2f}")
    for name, x in (("全部", r), ("只做以往 t 最高的 50 只", r.sort_values("以往 t", ascending=False).groupby("年").head(50)), ("只做以往 t > 4", r[r["以往 t"] > 4])):
        print(f"\n{name}（每只等权，接下来一年平均赚多少）\n" + x.groupby("年")[["最好 1 条", "最好 10 条平均", "随便一条", "最差 1 条"]].mean().assign(只数=x.groupby("年").size()).round(4).to_string())
