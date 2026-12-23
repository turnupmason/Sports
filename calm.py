"""少难受：亏钱月份、最差月、最长多久没创新高，看哪种办法能减。规则按 2016–2021 挑，2022 年以后只作参考（我们自己的两套那段早看过）。
python calm.py"""
import numpy as np
import pandas as pd

import combo
import fx
from options import stats


def pain(x):
    e = (1 + x).cumprod()
    m = (1 + x).resample("ME").prod() - 1
    under = e < e.cummax()
    n = len(x) / 252
    return {"年化": e.iloc[-1] ** (1 / n) - 1, "夏普": x.mean() / x.std() * 252 ** .5, "回撤": (1 - e / e.cummax()).max(), "亏钱月": (m < 0).mean(), "最差月": m.min(), "没新高几月": under.groupby((~under).cumsum()).sum().max() / 21, "最差年": ((1 + x).groupby(x.index.year).prod() - 1).min()}


def brake(x, line, cut):
    """从最高点跌过 line 就把仓位降到 cut，直到按满仓算的那条线创新高。看的是昨天为止。"""
    e = (1 + x).cumprod()
    deep = (e / e.cummax() - 1).shift().fillna(0)
    on, out = False, []
    for v in deep:
        on = v < -line or (on and v < 0)
        out.append(cut if on else 1.0)
    return x * out


if __name__ == "__main__":
    z = combo.legs(1)
    loan = .023 / 252
    d = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").pivot(index="t", columns="s", values="c").drop(columns=["BTC/USD", "ETH/USD"]).dropna()
    r = d.pct_change().sub(z.现金.reindex(d.index).fillna(0), axis=0)
    vol = r.rolling(60).std()
    def trend(names, look, short):
        s = np.sign(d[names] / d[names].shift(look) - 1)
        w = (s if short else s.clip(lower=0)) * (.10 / 252 ** .5 / vol[names]).clip(upper=1.5) / len(names) ** .5
        return (w.shift() * r[names]).sum(axis=1) - (w.diff().abs().sum(axis=1).shift() * 3e-4)
    other = [s for s in "GLD SLV TLT IEF USO UNG EEM FXI FXE GDX DBC UUP HYG LQD".split() if s in d]
    print("分散品种", other)
    legs = {"黄金拿着": r.GLD * (.10 / 252 ** .5 / vol.GLD).clip(upper=1.5).shift(), "国债拿着": r.TLT * (.10 / 252 ** .5 / vol.TLT).clip(upper=1.5).shift()}
    for look in (60, 120, 250):
        legs[f"黄金顺势 {look}"] = trend(["GLD"], look, False)
        legs[f"多品种顺势多空 {look}"] = trend(other, look, True)
        legs[f"多品种顺势只多 {look}"] = trend(other, look, False)
    ours = z.日内 + 1.5 * z.波段
    rows = {"现在": ours}
    for k in (.25, .5, .75):
        rows[f"仓位 {k:.0%}"] = ours * k + z.现金 * (1 - k)
    for line in (.04, .07, .10):
        for cut in (0, .5):
            rows[f"跌 {line:.0%} 降到 {cut:.0%}"] = brake(ours, line, cut)
    for k, v in legs.items():
        v = v.reindex(z.index).fillna(0)
        for w in (.5, 1):
            rows[f"加 {w} 份{k}"] = ours + w * v - w * .5 * loan
    for tag, (a, b) in {"2016–2021": ("2016", "2021"), "2022 起": ("2022", "2026"), "全部": ("2016", "2026")}.items():
        t = pd.DataFrame({k: pain(x[a:b]) for k, x in rows.items()}).T
        print(f"\n{tag}\n" + (t.sort_values("夏普", ascending=False) if a == "2016" and b == "2021" else t.loc[order]).round(3).to_string())
        if tag == "2016–2021":
            order = t.sort_values("夏普", ascending=False).index
    print("\n各条腿 2016–21 自己", {k: (round(float(v["2016":"2021"].mean() / v["2016":"2021"].std() * 252 ** .5), 2), round(float(v.reindex(z.index)["2016":"2021"].corr(ours[:"2021"])), 2)) for k, v in legs.items()})
