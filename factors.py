"""因子库。每个因子返回和 price 同形状的信号，正数看涨外币；t 日的信号只用到 t 日为止的数据。
python factors.py 只在 2018 年以前的数据上逐个检验。"""
from statistics import NormalDist

import numpy as np
import pandas as pd

import fx


def unit(x):
    return x.clip(-2, 2) / 2


def cross(x):
    """横截面：每天按排名，做多排前的、做空排后的，多空相抵。"""
    rank = x.rank(axis=1)
    return rank.sub(rank.mean(axis=1), axis=0).div(rank.count(axis=1) / 2, axis=0)


def library(price, carry, macro):
    """{名字: (家族, 信号, 调仓间隔)}"""
    p, r = np.log(price), np.log(price).diff()
    vol = r.ewm(halflife=30, min_periods=60).std()
    move = lambda n: (p - p.shift(n)) / (vol * n ** 0.5)
    ma = lambda n: p.rolling(n).mean()
    out = {}
    for n in (21, 63, 126, 252):
        out[f"趋势 {n}日涨跌"] = ("趋势", unit(move(n)), 5)
        out[f"强弱 {n}日排名"] = ("强弱", cross(p - p.shift(n)), 5)
    for a, b in ((10, 50), (20, 100), (50, 200)):
        out[f"趋势 均线{a}/{b}"] = ("趋势", unit((ma(a) - ma(b)) / (vol * b ** 0.5) * 2), 5)
    for n in (20, 55, 120):
        hi, lo = p.rolling(n).max(), p.rolling(n).min()
        out[f"趋势 突破{n}日"] = ("趋势", (2 * (p - lo) / (hi - lo) - 1).fillna(0), 5)
    dollar = r.mean(axis=1).cumsum()
    for n in (63, 252):
        usd = unit((dollar - dollar.shift(n)) / (r.mean(axis=1).ewm(halflife=30).std() * n ** 0.5))
        out[f"趋势 美元整体{n}日"] = ("趋势", pd.DataFrame({c: usd for c in p}), 5)
    out["利差 排名"] = ("利差", cross(carry), 5)
    out["利差 正负"] = ("利差", unit(carry * 50), 5)
    out["利差 除以波动"] = ("利差", cross(carry / vol), 5)
    out["利差 美元整体"] = ("利差", pd.DataFrame({c: np.sign(carry.mean(axis=1)) for c in p}), 5)
    calm = r.abs().mean(axis=1).ewm(halflife=5).mean() < r.abs().mean(axis=1).rolling(252).quantile(0.75)
    out["利差 高波动时空仓"] = ("利差", cross(carry).mul(calm.astype(float), axis=0), 5)
    out["利差 只在趋势同向"] = ("利差", cross(carry).where(np.sign(cross(carry)) == np.sign(move(63)), 0), 5)
    for n in (63, 252):
        out[f"利率变化 {n}日排名"] = ("利率变化", cross(carry - carry.shift(n)), 5)
        out[f"利率变化 {n}日正负"] = ("利率变化", unit((carry - carry.shift(n)) * 100), 5)
    for n in (1, 3, 5, 10):
        out[f"反转 {n}日"] = ("反转", -unit(move(n)), 1)
        out[f"反转 {n}日排名"] = ("反转", -cross(p - p.shift(n)), 1)
    z = (p - ma(20)) / p.rolling(20).std()
    out["反转 布林带2倍"] = ("反转", -np.sign(z).where(z.abs() > 2, 0), 1)
    out["反转 顺大势抄回调"] = ("反转", (-unit(move(5))).where(np.sign(-move(5)) == np.sign(move(252)), 0), 1)
    out["估值 5年回归"] = ("估值", -cross(p - p.shift(1260)), 21)
    out["估值 3年回归"] = ("估值", -cross(p - p.shift(756)), 21)
    out["波动 做多低波动"] = ("波动", -cross(vol), 21)
    out["波动 偏度"] = ("波动", -cross(r.rolling(126).skew()), 21)
    day = pd.Series(p.index, p.index)
    left = day.groupby([day.dt.year, day.dt.month]).cumcount(ascending=False)
    # 最后一个月还没走完，left 会误报月底，按日历日补判
    near_end = (left < 3) & (day.dt.day >= 24)
    month = p - p.shift(18)
    out["季节 月底反转"] = ("季节", (-cross(month)).mul(near_end.astype(float), axis=0), 1)
    same = pd.concat([(p.shift(252 * k - 21) - p.shift(252 * k)) for k in range(1, 6)]).groupby(level=0).mean()
    out["季节 往年同月"] = ("季节", cross(same), 21)
    for d, name in enumerate(("周一", "周二", "周三", "周四", "周五")):
        flat = pd.Series(((day.dt.dayofweek + 1) % 7 == d) | ((d == 0) & (day.dt.dayofweek == 4)), p.index).astype(float)
        out[f"季节 {name}做多外币"] = ("季节", pd.DataFrame({c: flat for c in p}), 1)
    long = macro[[f"长端 {c}" for c in p]].set_axis(p.columns, axis=1)
    out["长端利率 利差排名"] = ("宏观", cross(long), 5)
    out["长端利率 63日变化"] = ("宏观", cross(long - long.shift(63)), 5)
    out["长端利率 曲线斜率"] = ("宏观", cross(long - carry), 5)
    each = lambda x, **side: pd.DataFrame({c: unit(x) * side.get(c, 0) for c in p})
    change = lambda x, n: (x - x.shift(n)) / (x.diff().ewm(halflife=60, min_periods=60).std() * n ** 0.5)
    risk = dict(AUD=1, NZD=1, NOK=1, SEK=1, CAD=1, JPY=-1, CHF=-1)
    vix, stocks, oil, two = np.log(macro["VIX"]), np.log(macro["美股"]), np.log(macro["油价"].clip(lower=5)), macro["美债2年"]
    for n in (5, 21, 63):
        out[f"恐慌指数 {n}日上升避险"] = ("宏观", each(-change(vix, n), **risk), 5)
        out[f"美股 {n}日上涨追风险"] = ("宏观", each(change(stocks, n), **risk), 5)
        out[f"油价 {n}日带动加元挪威"] = ("宏观", each(change(oil, n), CAD=1, NOK=1, JPY=-1), 5)
        out[f"美债2年 {n}日上升买美元"] = ("宏观", each(-change(two, n), **dict.fromkeys(p, 1)), 5)
    out["恐慌指数 过高后抄底"] = ("宏观", each(change(vix, 21).where(vix > vix.rolling(252).quantile(0.9), 0), **risk), 5)
    return out


def mine(price, carry, macro, q=0.10):
    early, rows = price.index[price.index < fx.SEALED], []
    middle = pd.Timestamp("2009-01-01")
    for name, (family, signal, hold) in library(price.loc[early], carry.loc[early], macro.loc[early]).items():
        x, w = fx.backtest(signal, price.loc[early], carry.loc[early], hold)
        gross, _ = fx.backtest(signal, price.loc[early], carry.loc[early], hold, costs=0)
        late, _ = fx.backtest(signal, price.loc[early], carry.loc[early], hold, lag=2)
        x, gross, late = (y[y.index >= "1999-01-01"] for y in (x, gross, late))
        s = fx.stats(x)
        rows.append({"因子": name, "家族": family, "净夏普": s["夏普"], "毛夏普": fx.stats(gross)["夏普"], "晚一天夏普": fx.stats(late)["夏普"],
                     "1999-2008": fx.stats(x[x.index < middle])["夏普"], "2009-2018": fx.stats(x[x.index >= middle])["夏普"],
                     "最大回撤": s["最大回撤"], "年换手": w.diff().abs().sum(axis=1).mean() * fx.DAYS, "p": 2 * NormalDist().cdf(-abs(s["t"]))})
    d = pd.DataFrame(rows).sort_values("净夏普", ascending=False).reset_index(drop=True)
    order = d.p.rank(method="first")
    good = d.p <= q * order / len(d)
    d["过FDR"] = order <= order[good].max() if good.any() else False
    return d


if __name__ == "__main__":
    d = mine(*fx.load())
    print(f"检验 {len(d)} 个因子，1999–2018，已扣全部成本")
    print(d.round(2).to_string(index=False))
