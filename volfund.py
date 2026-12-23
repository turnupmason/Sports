"""恐慌指数基金：SVXY（做空波动）、VXX 和 UVXY（做多波动，反着就是做空），按恐慌指数期限结构择时。收盘定、收盘成交，每边 5bp，做空每年另付 5% 借券费。
python volfund.py           2016–2021
python volfund.py --final   2022 年以后，只开过关的，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import fx
from options import series, stats

if __name__ == "__main__":
    d = pd.read_parquet(fx.CACHE / "us" / "vol_etf.parquet")
    c = d.pivot(index="t", columns="s", values="c")
    at = lambda n: series(n).reindex(c.index, method="ffill")
    vix, far, cash = at("VIXCLS"), at("VXVCLS"), at("DGS3MO") / 100 / 252
    real = c.QQQ.pct_change().rolling(20).std() * 252 ** .5 * 100
    when = {"一直": vix > 0, "近低远高": vix < far, "近比远低 5%": vix < .95 * far, "近比远低 10%": vix < .9 * far, "VIX 低于 20 日均": vix < vix.rolling(20).mean(), "VIX 比实际波动高": vix > real, "近低远高且 VIX<20": (vix < far) & (vix < 20),
            "近低远高且比实际高": (vix < far) & (vix > real), "倒挂刚结束 10 天内": (vix < far) & ((vix > far).rolling(10).max() > 0)}
    x = c.pct_change(fill_method=None).clip(-.95, 2)
    way = {"买 SVXY": (x.SVXY - cash, 0), "空 VXX": (-x.VXX + cash, .05), "空 UVXY": (-x.UVXY + cash, .05)}
    legs = {}
    for a, (r, fee) in way.items():
        size = (.15 / (r.rolling(20).std() * 252 ** .5)).clip(upper=1)  # 波动目标 15%，最多 1 倍
        for k, on in when.items():
            for late in (0, 1):
                w = (on * size).shift(late)
                legs[f"{a} {k}{'，晚一天' if late else ''}"] = w.shift() * r - w.diff().abs().shift() * 5e-4 - w.shift() * fee / 252
    b = x.QQQ - cash
    def table(first, last):
        k = (c.index >= first) & (c.index < last)
        return pd.DataFrame({n: stats(v[k], b[k], 0, 252) | {"前半": v[k][:k.sum() // 2].mean() * 252, "后半": v[k][k.sum() // 2:].mean() * 252} for n, v in ({"QQQ": b} | legs).items()}).T.drop(columns=["期数", "胜率"]).astype(float).round(3)
    t = table("2016-03-01", "2022-01-01")
    base = [n for n in legs if "晚一天" not in n]
    good = [n for n in base if t.αt[n] > 2 and t.αt[n + "，晚一天"] > 1.5 and t.前半[n] > 0 and t.后半[n] > 0]
    print(f"{len(base)} 条，2016–2021，过关 {len(good)}\n" + t.sort_values("αt", ascending=False).head(14).to_string())
    if "--final" in sys.argv and good:
        print("\n2022 年以后\n" + table("2022-01-01", "2027-01-01").loc[good + ["QQQ"]].to_string())
