"""日内那套不过夜，本金白天之外可以放别的底仓。比较各种底仓，按弗州加联邦 24% 算税后：日内和波段按短期税每年交，一直拿着的部分最后卖才交长期税，国债利息免州税。
python base.py"""
import numpy as np
import pandas as pd

import combo
import health

SHORT, LONG, BOND = .24 + .0575, .15 + .0575, .24


def net(z, hold, swing, day=1.0):
    """hold、swing：底仓里长期拿纳指、波段各占本金几成，剩下的放短期国债；每年年初按账户重新配，不卖长期仓（新赚的钱补别处）。返回税前每天收益、税后年化。"""
    cash = 1 - hold - swing * z.仓位
    gross = day * z.日内 + swing * z.波段 + swing * z.仓位 * z.现金 + hold * (z.纳指 + z.现金) + cash * z.现金 - np.maximum(-cash, 0) * .015 / 252
    money, cost, spare = 1.0, hold, 0.0  # cost：长期仓的买入成本
    stock = hold
    for _, g in z.groupby(z.index.year):
        x = gross[g.index]
        grow = (1 + g.纳指 + g.现金).prod()
        gain = money * ((1 + x).prod() - 1)
        paper = stock * (grow - 1)
        interest = money * (cash[g.index] * g.现金).sum()
        quick = gain - paper - interest
        due = max(quick - spare, 0) * SHORT + max(interest, 0) * BOND
        spare = max(spare - quick, 0)
        money, stock = money + gain - due, stock * grow
        want = money * hold
        if want > stock:
            cost += want - stock
            stock = want
        elif want < stock:  # 长期仓涨过头，卖掉多出来的
            sold = 1 - want / stock
            tax = (stock - cost) * sold * LONG
            cost, stock, money = cost * (1 - sold), want, money - tax
    money -= max(stock - cost, 0) * LONG
    return gross, money ** (252 / len(z)) - 1


if __name__ == "__main__":
    import chart
    from options import series
    z = combo.legs(1)
    q = series("NASDAQ100")
    s = chart.signals(q)
    z["仓位"] = (sum(s[k] for k in chart.CHOSEN) / 4).shift().reindex(z.index)
    rows = {}
    for name, h, w, d in (("一直拿纳指，不做日内", 1, 0, 0), ("现在：波段 + 国债", 0, 1, 1), ("只放国债", 0, 0, 1), ("半仓纳指 + 国债", .5, 0, 1), ("半仓纳指 + 半仓波段", .5, .5, 1), ("七成纳指 + 三成波段", .7, .3, 1), ("满仓纳指", 1, 0, 1), ("满仓纳指 + 半仓波段（借钱）", 1, .5, 1), ("满仓纳指 + 日内 1.5 倍", 1, 0, 1.5)):
        out = {}
        for tag, (a, b) in {"16–21": ("2016", "2021"), "22–26": ("2022", "2026"), "全部": ("2016", "2026")}.items():
            g, after = net(z[a:b], h, w, d)
            r = combo.grade(g, z.现金[a:b])
            out |= {f"{tag} 税前": r["年化"], f"{tag} 税后": after, f"{tag} 回撤": r["最大回撤"], f"{tag} 夏普": r["夏普"]}
        y = (1 + g).groupby(g.index.year).prod() - 1
        rows[name] = out | {"最差年": y.min(), "2022": y[2022]}
    print(pd.DataFrame(rows).T.round(3).to_string())
    c = series("DGS3MO").reindex(q.index, method="ffill") / 100 / 252
    pos = (sum(s[k] for k in chart.CHOSEN) / 4).shift()
    r = q.pct_change()
    swing = pos * (r - c) + c
    print("\n没有日内数据的老熊市，只看底仓（日内那套当时能赚多少不知道）")
    for n, x in {"满仓纳指": r, "半仓纳指 + 半仓波段": .5 * r + .5 * swing, "波段 + 国债": swing}.items():
        print(n, {k: round(float((1 + x[a:b]).prod() - 1), 2) for k, (a, b) in {"2000-03 到 2002-10": ("2000-03-27", "2002-10-09"), "2007-11 到 2009-03": ("2007-11-01", "2009-03-09")}.items()})
