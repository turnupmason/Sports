"""美国股票账户就能做的组合：美股、10 年期国债、黄金各三分之一，每月调一次。
趋势版：价格低于过去 10 个月均价的那一份换成短债。规则照 2007 年公开发表的写法（Faber），没有调参数。
月度数据是当月均价，直接用会偏乐观，所以晚一个月才成交（lag=2）；lag=1 只作对照。月均价还会低估波动，最后用每天的真实价格再核一遍。
python hold.py                      回测
python hold.py now [起始日] [本金]    一直持有版的每月账单，默认从 2026-12-31 收盘起、1 万美元"""
import sys

import numpy as np
import pandas as pd

import fx

COST = 0.0005     # 每次买卖的点差和滑点
EXPENSE = 0.0015  # ETF 年费
BAND = 0.05       # 占比偏离三分之一超过 5 个百分点才调仓；3%–10% 收益几乎一样，5% 大约一年调一次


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


def returns(stock, y, gold):
    """三样的日收益，和每天隔了几年。分红：标普每年约 1.5%，纳指 0.8%。"""
    d = pd.DataFrame({"美股": stock[0].dropna(), "黄金": gold[gold > 0], "利率": y.dropna() / 100}).ffill().dropna()
    d = d[d.index.dayofweek < 5]
    gap = pd.Series(d.index, d.index).diff().dt.days / 365
    return pd.DataFrame({"美股": d.美股.pct_change() + stock[1] * gap, "国债": d.利率.shift(1) * gap - 7.8 * d.利率.diff(), "黄金": d.黄金.pct_change()}).fillna(0), gap


def drift(r, band, money=1.0):
    """一直持有：开头各买三分之一，月底有一样偏离三分之一超过 band 就全部调回，下一个交易日按收盘价成交。返回 (每天的总额, 每天三样各多少钱, 调仓次数)。"""
    have, total, rows, due, count = np.full(3, money * (1 - COST) / 3), 0.0, [], False, 0
    end = np.append(r.index.month[1:] != r.index.month[:-1], False)
    for i, x in enumerate(r.to_numpy()):
        have = have * (1 + x - EXPENSE / 252) if i else have
        if due:
            total = have.sum()
            have = np.full(3, (total - np.abs(have - total / 3).sum() * COST) / 3)
            count += 1
        due = end[i] and np.abs(have / have.sum() - 1 / 3).max() > band
        rows.append(have)
    rows = pd.DataFrame(rows, r.index, r.columns)
    return rows.sum(axis=1), rows, count


def exact(stock):
    """月底定，下一个交易日成交。黄金 2025-06 以后用币安的黄金代币 PAXG 接上。返回 (月收益, 短债月收益, 最新一天各资产离 10 个月均价多少, 三样的日收益)。"""
    import paper
    spot = pd.read_pickle(fx.CACHE / "XAUUSD.pkl").close
    spot = spot.groupby(spot.index.tz_localize(None).normalize()).last()
    token = paper.gold(pd.Timestamp("2026-06-01"))
    gold = pd.concat([spot[:token.index[0]], token[1:] * spot[:token.index[0]].iloc[-1] / token.iloc[0]])
    r, gap = returns((fx.fred(stock), 0.015 if stock == "SP500" else 0.008), fx.fred("DGS10"), gold)
    level = (1 + r).cumprod()
    last = level.resample("ME").last()
    want = (last > last.rolling(10).mean()).astype(float).where(last.rolling(10).count() == 10) / 3
    bill = (fx.fred("TB3MS").reindex(r.index, method="ffill") / 100).shift(1) * gap
    out = {}
    for name, w in (("一直持有", want.notna() / 3), ("趋势版", want)):
        w = w.where(want.notna()).reindex(r.index, method="ffill").shift(2)  # 月底那天的价格，第二天收盘才成交
        turn = w.diff().abs().sum(axis=1) + 0.001
        out[name] = (w * (r - EXPENSE / 252)).sum(axis=1) + (1 - w.sum(axis=1)) * bill - turn * COST
    out["只买美股"] = r.美股
    first = want.dropna().index[0] + pd.Timedelta(days=5)
    now = pd.concat([last[:-1].tail(9), level.tail(1)])
    return {k: v[first:] for k, v in out.items()}, bill[first:], (now.iloc[-1] / now.mean() - 1), r


def exact_report():
    for stock, name in (("SP500", "标普 500"), ("NASDAQCOM", "纳指")):
        rows, bill, now, r = exact(stock)
        print(f"\n每天真实价格，股票用{name}，{bill.index[0].date()} 到 {r.index[-1].date()}")
        for k, x in rows.items():
            over, level = x - bill, (1 + x).cumprod()
            print(f"   {k} 年化 {level.iloc[-1] ** (252 / len(x)) - 1:+.1%} 夏普 {over.mean() / over.std() * 252 ** 0.5:.2f} 最大回撤 {(level / level.cummax() - 1).min():.0%} 最差一年 {((1 + x).groupby(x.index.year).prod() - 1).min():+.0%}")
        for band in (0, 0.03, 0.05, 0.10):
            level, _, count = drift(r[bill.index[0]:], band)
            print(f"   一直持有，偏离 {band:.0%} 才调：年化 {level.iloc[-1] ** (252 / len(level)) - 1:+.2%} 最大回撤 {(level / level.cummax() - 1).min():.1%} 调仓 {count} 次")
        print("   现在离 10 个月均价：", " ".join(f"{k} {v:+.1%}" for k, v in now.items()))


def now(start, money):
    import paper
    gold = paper.gold(pd.Timestamp(start))
    fx.CACHE = fx.CACHE / f"fred_{pd.Timestamp.now():%Y%m%d}"  # FRED 每天重新下载
    stock = fx.fred("SP500")
    r, _ = returns((stock, 0.015), fx.fred("DGS10"), gold)
    r = r[start:stock.last_valid_index()]
    if len(r) < 2:
        sys.exit("起始日以后还没有新数据")
    level, have, count = drift(r, BAND, money)
    share = have.iloc[-1] / level.iloc[-1]
    print(f"{r.index[0].date()} 到 {r.index[-1].date()}：{money:,.0f} 美元变成 {level.iloc[-1]:,.0f}（{level.iloc[-1] / money - 1:+.2%}），最大回撤 {(level / level.cummax() - 1).min():.1%}，调过 {count} 次")
    print("每月 %", (100 * level.resample("ME").last().pct_change().fillna(level.resample("ME").last().iloc[0] / money - 1)).round(2).rename(lambda t: f"{t:%Y-%m}").to_dict())
    for k, etf in (("美股", "VOO"), ("国债", "IEF"), ("黄金", "GLD")):
        print(f"{k} {etf}：{have[k].iloc[-1]:,.0f} 美元，占 {share[k]:.1%}")
    if (share - 1 / 3).abs().max() > BAND:
        print("要调仓：", "，".join(f"{k}{'买' if v > 0 else '卖'} {abs(v):,.0f} 美元" for k, v in (level.iloc[-1] / 3 - have.iloc[-1]).items()))
    else:
        print("不用动")


if __name__ == "__main__":
    if sys.argv[1:2] == ["now"]:
        now(sys.argv[2] if len(sys.argv) > 2 else "2026-12-31", float(sys.argv[3]) if len(sys.argv) > 3 else 10000.0)
        sys.exit()
    r, bill = load()
    rows = {"一直持有": run(r, bill, False), "趋势版": run(r, bill, True), "趋势版，不晚成交": run(r, bill, True, 1), "趋势版 1.5 倍": run(r, bill, True, size=1.5),
            "只买美股": (r.美股 - EXPENSE / 12)["1972":], "只放短债": bill["1972":]}
    for a, b in (("1972", "1999"), ("2000", "2012"), ("2013", "2026"), ("2008", "2026")):
        print(f"\n{a}–{b}" + ("（规则发表以后）" if a == "2008" else ""))
        for name, x in rows.items():
            print("  ", name, stats(x[a:b], bill))
    exact_report()
