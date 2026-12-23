"""配置和择时类：恐慌指数择时、波动率管理（纳指 100，2008 年起），和 ETF 轮动、双动量、风险平价（2016 年起，含分红）。
收盘定、收盘成交，每次换手 1bp；空仓拿三个月国债。超额夏普都扣掉国债。
python rotate.py           纳指择时看 2008–2016，ETF 看 2017–2021
python rotate.py --final   之后的年份，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import chart
import fx
from options import series, stats

LATE = "--final" in sys.argv


def timing():
    q = series("NASDAQ100")
    q = q[q.index >= "2007-01-01"]
    at = lambda n: series(n).reindex(q.index, method="ffill")
    vix, far, vxn, cash = at("VIXCLS"), at("VXVCLS"), at("VXNCLS"), at("DGS3MO") / 100 / 252
    r = q.pct_change()
    vol = lambda n: r.rolling(n).std() * 252 ** .5
    a200, z = q.rolling(200).mean(), (vix - vix.rolling(20).mean()) / vix.rolling(20).std()
    w = {
        "近月 VIX 低于三个月 VIX 才拿": (vix < far) * 1.0, "VIX/三个月 <0.95": (vix < .95 * far) * 1.0, "倒挂时才买": (vix > far) * 1.0,
        "VIX<20 才拿": (vix < 20) * 1.0, "VIX>25 才买": (vix > 25) * 1.0, "VIX 低于 20 日均": (vix < vix.rolling(20).mean()) * 1.0,
        "VIX 冲高 2 倍标准差后买，拿到回均": chart.hold(z > 2, z < 0), "VIX 冲高后买，只在 200 日线上": chart.hold((z > 2) & (q > a200), z < 0),
        "隐含比实际高才拿": (vxn / 100 > vol(20)) * 1.0, "隐含比实际高 3 点以上才拿": (vxn / 100 > vol(20) + .03) * 1.0,
        "波动率管理 15%（20 日）": (.15 / vol(20)).clip(upper=2), "波动率管理 15%（60 日）": (.15 / vol(60)).clip(upper=2), "波动率管理（VXN）": (.18 / (vxn / 100)).clip(upper=2),
        "波动率管理加 200 日线": (.15 / vol(20)).clip(upper=2) * (q > a200),
        "波段四条平均（在用）": sum(chart.signals(q)[k] for k in chart.CHOSEN) / 4,
    }
    w["波段四条，再乘波动率管理"] = w["波段四条平均（在用）"] * (.2 / vol(20)).clip(upper=2)
    w["波段四条，倒挂时减半"] = w["波段四条平均（在用）"] * np.where(vix < far, 1, .5)
    span = (q.index >= "2017-01-01") if LATE else (q.index >= "2008-01-01") & (q.index < "2017-01-01")
    x = r - cash
    return pd.DataFrame({"一直拿着": stats(x[span], x[span], 0, 252)} | {k: stats((v.shift() * x - v.diff().abs().shift() * 1e-4)[span], x[span], 0, 252) for k, v in w.items()}).T


def rotation():
    d = pd.read_parquet(fx.CACHE / "us" / "etf_daily.parquet").pivot(index="t", columns="s", values="c").drop(columns=["BTC/USD", "ETH/USD"]).dropna()
    r = d.pct_change()
    cash = (series("DGS3MO") / 100 / 252).reindex(d.index, method="ffill")
    sectors, world = [s for s in d if s.startswith("XL")], ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ", "HYG"]
    mom = lambda n, s=1: d.shift(s) / d.shift(n) - 1
    end = pd.Series(d.index, d.index).groupby(d.index.to_period("M")).last()

    def monthly(f):
        w = pd.DataFrame({t: f(t) for t in end}).T.reindex(columns=d.columns).fillna(0)
        return w.reindex(d.index, method="ffill").fillna(0)

    def top(names, n, score, floor=False):
        def f(t):
            s = score.loc[t, names].dropna().nlargest(n)
            s = s[s > 0] if floor else s
            return pd.Series(1 / n, s.index)
        return monthly(f)

    inverse = lambda names, n: monthly(lambda t: (lambda v: (1 / v) / (1 / v).sum())(r[names].loc[:t].tail(n).std()))
    fixed = lambda w: monthly(lambda t: pd.Series(w))
    m = {n: mom(n) for n in (21, 63, 126, 252)}
    mix = sum(m.values()) / 4
    w = {
        "60/40": fixed({"SPY": .6, "IEF": .4}), "全天候": fixed({"SPY": .3, "TLT": .4, "IEF": .15, "GLD": .075, "USO": .075}), "股债金三等分": fixed({"SPY": 1 / 3, "IEF": 1 / 3, "GLD": 1 / 3}),
        "风险平价 股债金": inverse(["SPY", "IEF", "GLD"], 60), "风险平价 九类": inverse(world, 60),
        "双动量（美股/海外/国债）": monthly(lambda t: pd.Series(1.0, [m[252].loc[t, ["SPY", "EFA"]].idxmax() if m[252].loc[t, "SPY"] > 0 else "IEF"])),
        "九类动量前三": top(world, 3, m[126]), "九类动量前三，只要涨的": top(world, 3, m[126], True), "九类混合动量前三，只要涨的": top(world, 3, mix, True),
        "板块动量前三": top(sectors, 3, m[126]), "板块动量前一": top(sectors, 1, m[126]), "板块反转前三": top(sectors, 3, -m[21]), "板块 12 月动量前三": top(sectors, 3, m[252]),
        "纳指或国债（6 月动量）": monthly(lambda t: pd.Series(1.0, ["QQQ" if m[126].loc[t, "QQQ"] > m[126].loc[t, "IEF"] else "IEF"])),
        "低波动板块前三": top(sectors, 3, -r.rolling(60).std()),
        "各类站上 200 日线等权": monthly(lambda t: (d.loc[t, world] > d[world].loc[:t].tail(200).mean()) / len(world)),
        "商品外汇趋势多空": monthly(lambda t: np.sign(m[252].loc[t, ["GLD", "SLV", "USO", "UNG", "UUP", "FXE", "FXY", "TLT"]]) / 8),
    }
    x = r.sub(cash, axis=0)
    span = (d.index >= "2022-01-01") if LATE else (d.index >= "2017-02-01") & (d.index < "2022-01-01")
    rows = {k: x[k][span] for k in ("SPY", "QQQ")} | {k: ((v.shift() * x).sum(axis=1) - v.diff().abs().sum(axis=1).shift() * 1e-4)[span] for k, v in w.items()}
    return pd.DataFrame({k: stats(v, x["SPY"][span], 0, 252) for k, v in rows.items()}).T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for name, t in (("纳指择时", timing()), ("ETF 配置轮动（β、α 对 SPY）", rotation())):
        print(f"\n{name}\n" + t.drop(columns=["期数", "胜率"]).astype(float).sort_values("夏普", ascending=False).round(3).to_string())
