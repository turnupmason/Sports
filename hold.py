"""美国股票账户就能做的组合：美股、10 年期国债、黄金各三分之一，每月调一次。
趋势版：价格低于过去 10 个月均价的那一份换成短债。规则照 2007 年公开发表的写法（Faber），没有调参数。
月度数据是当月均价，直接用会偏乐观，所以晚一个月才成交（lag=2）；lag=1 只作对照。月均价还会低估波动，最后用每天的真实价格再核一遍。
python hold.py"""
import numpy as np
import pandas as pd

import fx

COST = 0.0005     # 每次买卖的点差和滑点
EXPENSE = 0.0015  # ETF 年费


def bond(y, years=10):
    """10 年期国债持有一个月的收益：收到的利息加上按新利率重新定价。"""
    old, n = y.shift(1), 2 * years
    price = old / 2 * (1 - (1 + y / 2) ** -n) / (y / 2) + (1 + y / 2) ** -n
    return price - 1 + old / 12


def load():
    """返回 (三类资产的月收益, 短债月收益)，都含分红利息。"""
    folder = fx.CACHE / "long"
    s = pd.read_csv(folder / "s-and-p-500_main_data_data.csv", index_col=0, parse_dates=True)
    gold = pd.read_csv(folder / "gold-prices_main_data_monthly.csv", index_col=0, parse_dates=True).Price
    r = pd.DataFrame({"美股": s.SP500.pct_change() + s.Dividend.ffill() / 12 / s.SP500.shift(1), "国债": bond(s["Long Interest Rate"] / 100), "黄金": gold.pct_change()})
    bill = fx.fred("TB3MS").reindex(r.index).ffill().shift(1) / 1200
    keep = (r.index >= "1971-01-01") & (r.index < "2026-12-01")  # 12 月没走完
    return r[keep], bill[keep]


def run(r, bill, trend, lag=2, size=1.0):
    """size 大于 1 的部分按短债利率加 1% 借钱。返回月净收益。"""
    level = (1 + r).cumprod()
    want = (level > level.rolling(10).mean()).astype(float).where(level.rolling(10).count() == 10) if trend else r.notna().astype(float)
    w = (want * size / 3).shift(lag)
    turn = (w - w.shift(1)).abs().sum(axis=1) + 0.02 * size  # 每月把偏掉的比例调回来，约 2%
    cash = 1 - w.sum(axis=1)
    return ((w * (r - EXPENSE / 12)).sum(axis=1) + cash * bill - (-cash).clip(lower=0) * 0.01 / 12 - turn * COST)["1972":]


def stats(x, bill):
    over, level = x - bill.reindex(x.index), (1 + x).cumprod()
    return f"年化 {level.iloc[-1] ** (12 / len(x)) - 1:+.1%} 夏普 {fx.stats(over)["夏普"] * (12 / 252) ** 0.5:.2f} 最大回撤 {(level / level.cummax() - 1).min():.0%} 最差一年 {((1 + x).groupby(x.index.year).prod() - 1).min():+.0%}"


def exact(stock):
    """用每天的价格算到月底：月底定，下一个交易日成交。黄金 2025-06 以后用币安的黄金代币 PAXG 接上。返回 (月收益, 短债月收益, 最新一天各资产离 10 个月均价多少)。"""
    import paper
    spot = pd.read_pickle(fx.CACHE / "XAUUSD.pkl").close
    spot = spot.groupby(spot.index.tz_localize(None).normalize()).last()
    token = paper.gold(pd.Timestamp("2026-06-01"))
    gold = pd.concat([spot[:token.index[0]], token[1:] * spot[:token.index[0]].iloc[-1] / token.iloc[0]])
    y = fx.fred("DGS10").dropna() / 100
    d = pd.DataFrame({"美股": fx.fred(stock).dropna(), "黄金": gold[gold > 0], "利率": y}).ffill().dropna()
    d = d[d.index.dayofweek < 5]
    gap = pd.Series(d.index, d.index).diff().dt.days / 365
    # 分红按每年 1.8%（纳指 0.8%）
    r = pd.DataFrame({"美股": d.美股.pct_change() + (0.018 if stock == "SP500" else 0.008) * gap, "国债": d.利率.shift(1) * gap - 7.8 * d.利率.diff(), "黄金": d.黄金.pct_change()}).fillna(0)
    level = (1 + r).cumprod()
    last = level.resample("ME").last()
    want = (last > last.rolling(10).mean()).astype(float).where(last.rolling(10).count() == 10) / 3
    bill = (fx.fred("TB3MS").reindex(d.index, method="ffill") / 100).shift(1) * gap
    out = {}
    for name, w in (("一直持有", want.notna() / 3), ("趋势版", want)):
        w = w.where(want.notna()).reindex(d.index, method="ffill").shift(2)  # 月底那天的价格，第二天收盘才成交
        turn = w.diff().abs().sum(axis=1) + 0.001
        out[name] = (w * (r - EXPENSE / 252)).sum(axis=1) + (1 - w.sum(axis=1)) * bill - turn * COST
    out["只买美股"] = r.美股
    first = want.dropna().index[0] + pd.Timedelta(days=5)
    now = pd.concat([last[:-1].tail(9), level.tail(1)])
    return {k: v[first:] for k, v in out.items()}, bill[first:], (now.iloc[-1] / now.mean() - 1), d.index[-1]


def exact_report():
    for stock, name in (("SP500", "标普 500"), ("NASDAQCOM", "纳指")):
        rows, bill, now, day = exact(stock)
        print(f"\n每天真实价格，股票用{name}，{bill.index[0].date()} 到 {day.date()}")
        for k, x in rows.items():
            over, level = x - bill, (1 + x).cumprod()
            print(f"   {k} 年化 {level.iloc[-1] ** (252 / len(x)) - 1:+.1%} 夏普 {over.mean() / over.std() * 252 ** 0.5:.2f} 最大回撤 {(level / level.cummax() - 1).min():.0%} 最差一年 {((1 + x).groupby(x.index.year).prod() - 1).min():+.0%}")
        print("   现在离 10 个月均价：", " ".join(f"{k} {v:+.1%}" for k, v in now.items()))


if __name__ == "__main__":
    r, bill = load()
    rows = {"一直持有": run(r, bill, False), "趋势版": run(r, bill, True), "趋势版，不晚成交": run(r, bill, True, 1), "趋势版 1.5 倍": run(r, bill, True, size=1.5),
            "只买美股": (r.美股 - EXPENSE / 12)["1972":], "只放短债": bill["1972":]}
    for a, b in (("1972", "1999"), ("2000", "2012"), ("2013", "2026"), ("2008", "2026")):
        print(f"\n{a}–{b}" + ("（规则发表以后）" if a == "2008" else ""))
        for name, x in rows.items():
            print("  ", name, stats(x[a:b], bill))
    exact_report()
