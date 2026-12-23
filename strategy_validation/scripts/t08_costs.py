"""测试08：成本、容量、税。"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

import engine as E
from common import cagr, drawdown, quick


def yearly_tax(r, rate, keep=1.0):
    """每年 12 月 31 日算净利，次年从账户里交；亏损留到以后抵（另有每年 3000 美元可抵工资，没算，偏保守）。返回税后逐年净值。"""
    nav, spare, out = 1.0, 0.0, {}
    for y, g in r.groupby(r.index.year):
        gain = nav * ((1 + g).prod() - 1)
        due = max(gain - spare, 0) * rate
        spare = max(spare - gain, 0)
        nav += gain - due
        out[y] = (nav, due)
    return out


if __name__ == "__main__":
    b = E.Book()
    V, _ = E.versions(b)
    yrs = b.ok.sum() / 252
    rows, cross, trade = [], {}, {}
    qqq = cagr(pd.read_csv(E.RES / "baseline/daily_returns.csv", index_col=0, parse_dates=True)["QQQ 一直拿"].dropna())
    for v, (leg, w, o) in V.items():
        go = lambda bp, fee=None, loan=None: b.run(leg, w, bp=bp, fee=fee, loan=loan, **o)
        for m in (0, .5, 1, 1.5, 2, 3, 5, 10):
            rows.append({"版本": v, "类型": "成本倍数", "值": m} | quick(go(m, 3e-5 * m), b.rf))
        for x in (1, 2, 5, 10, 20, 30, 50):
            rows.append({"版本": v, "类型": "每边再多滑点bp", "值": x} | quick(go(1 + x), b.rf))
        for ln in (.0475, .0675, .0875, .1175):
            rows.append({"版本": v, "类型": "借款利率", "值": ln} | quick(go(1, loan=ln), b.rf))
        cash = cagr(b.rf[b.ok])
        cross[v] = {"年化归零的每边成本bp": brentq(lambda x: cagr(go(x)), .1, 40), "只剩国债利息的每边成本bp": brentq(lambda x: cagr(go(x)) - cash, .1, 40), "输给一直拿 QQQ 的每边成本bp": brentq(lambda x: cagr(go(x)) - qqq, .01, 40) if cagr(go(.01)) > qqq else np.nan, "回撤超 20% 的每边成本bp": next((x for x in np.arange(1, 10, .1) if drawdown(go(x)).max() > .2), np.nan)}
        r, T = b.run(leg, w, table=True, **o)
        r0 = go(0, 0.0)
        gross = (T.日内盈亏 + T.波段盈亏).sum()
        turn = T.成交额倍.sum()
        cross[v] |= {"十年多成交额（倍本金）": turn, "每年成交额（倍本金）": turn / yrs, "每 1 美元成交的毛利bp": ((T.日内盈亏 + T.波段盈亏) / T.nav.shift().fillna(1e4)).sum() / turn * 1e4, "日内每来回毛利bp": (T.日内盈亏 / T.nav.shift().fillna(1e4)).sum() / (T.日内倍数 * leg[1][b.ok]).sum() * 2e4, "成本占毛利": T.成本.sum() / gross, "利息占毛利": -T.利息.sum() / gross, "零成本年化": cagr(r0), "现成本年化": cagr(r)}
    rows, cross = pd.DataFrame(rows), pd.DataFrame(cross).T
    cross["一直拿 QQQ 年化（税前，同期）"] = qqq
    E.save(rows, "transaction_cost", "cost_grid")
    E.save(cross, "transaction_cost", "break_even")
    print(rows.pivot_table(index=["类型", "值"], columns="版本", values="年化").round(4).to_string(), "\n", cross.round(4).T.to_string())
    # 容量：平方根冲击。每次下单额 / 日成交额，冲击 = 日波动 × sqrt(占比)，系数 1；另看占决策后那一分钟成交额多少
    mk = b.mk
    late = mk.days >= "2025-01-01"
    money = mk.c * mk.v
    adv, dv = np.median(money[late].sum(1)), np.diff(np.log(mk.close[late])).std()
    one = np.median(money[late][:, 30:386:5])
    cap = []
    for v in ("A", "B", "C", "B+"):
        leg, w, o = V[v]
        T = b.run(leg, w, table=True, **o)[1]
        step = {"A": 1.0, "B": 1 / 6, "B+": 1 / 6, "C": 1 / 30}[v] * 1.4  # 一单平均几倍本金
        for m in (1e4, 5e4, 1e5, 5e5, 1e6, 5e6, 2e7, 1e8):
            hit = dv * 1e4 * np.sqrt(m * step / adv)
            whole = quick(b.run(leg, w, money=m, integer=True, bp=1 + hit, **o), b.rf)
            cap.append({"版本": v, "本金": m, "一单约多少美元": m * step, "占那一分钟成交": m * step / one, "估计冲击bp": hit} | whole)
        leg_small = b.run(leg, w, money=3000.0, integer=True, **o)
        cap.append({"版本": v, "本金": 3000, "一单约多少美元": 3000 * step, "占那一分钟成交": 3000 * step / one, "估计冲击bp": 0} | quick(leg_small, b.rf))
    cap = pd.DataFrame(cap).sort_values(["版本", "本金"])
    E.save(cap, "transaction_cost", "capacity")
    print(cap.round(5).to_string(), f"\nQQQ 日成交中位 {adv / 1e9:.1f} 十亿，日波动 {dv:.4f}，决策后一分钟 {one / 1e6:.0f} 百万")
    # 税
    D = pd.read_csv(E.RES / "baseline/daily_returns.csv", index_col=0, parse_dates=True)
    va, rows, flow = .0575, {}, {}
    for fed, ltcg in ((.12, 0.0), (.22, .15), (.24, .15), (.32, .15), (.35, .15), (.37, .20)):
        s, l = fed + va, ltcg + va
        for v in ("A", "B", "C", "B+"):
            y = yearly_tax(D[v].dropna(), s)
            rows[(f"联邦 {fed:.0%}", v)] = {"税前年化": cagr(D[v].dropna()), "税后年化": y[2026][0] ** (1 / yrs) - 1, "一万变成": y[2026][0] * 1e4, "累计交税": sum(t for _, t in y.values()) * 1e4}
            flow[(f"联邦 {fed:.0%}", v)] = {k: t * 1e4 for k, (_, t) in y.items()}
        q = (1 + D["QQQ 一直拿"].dropna()).prod()
        # 分红每年约 0.6% 按合格股息交，最后一次卖出按长期税
        net = (1 + D["QQQ 一直拿"].dropna()).prod() * (1 - .006 * l) ** yrs
        rows[(f"联邦 {fed:.0%}", "QQQ 拿到底再卖")] = {"税前年化": q ** (1 / yrs) - 1, "税后年化": (1 + (net - 1) * (1 - l)) ** (1 / yrs) - 1, "一万变成": (1 + (net - 1) * (1 - l)) * 1e4, "累计交税": (net - 1) * l * 1e4}
    tax = pd.DataFrame(rows).T
    E.save(tax, "transaction_cost", "tax")
    E.save(pd.DataFrame(flow).T, "transaction_cost", "tax_by_year")
    print(tax.round(4).to_string())
