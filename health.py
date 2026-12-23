"""给综合策略体检：熊市和样本外、回撤会有多深、能装多少钱、扣税后剩多少。python health.py"""
import numpy as np
import pandas as pd

import combo
import day


def version(z, swing=1.0):
    return z.日内 + swing * z.波段 + z.现金 - max(swing - 1, 0) * .5 * .015 / 252


def deep(x, years=10, runs=4000, block=21, worse=0.0):
    """把历史按月打乱重排成 10 年；worse：每年少赚这么多。返回最大回撤的中位数、最差 5%、超过 30% 和 50% 的概率，以及 10 年下来亏钱的概率。"""
    rng, v = np.random.default_rng(1), x.to_numpy() - worse / 252
    at = rng.integers(0, len(v) - block, (runs, years * 252 // block))
    e = np.cumprod(1 + v[(at[:, :, None] + np.arange(block)).reshape(runs, -1)], 1)
    fall = (1 - e / np.maximum(np.maximum.accumulate(e, 1), 1)).max(1)
    return {"回撤中位": np.median(fall), "回撤最差5%": np.quantile(fall, .95), "超30%": (fall > .3).mean(), "超50%": (fall > .5).mean(), "十年亏钱": (e[:, -1] < 1).mean()}


def after_tax(x, rate, first="2016"):
    """每年年底交税，亏损留到以后抵。"""
    money, spare = 1.0, 0.0
    for _, g in x[first:].groupby(x[first:].index.year):
        gain = money * ((1 + g).prod() - 1)
        due = max(gain - spare, 0)
        spare = max(spare - gain, 0)
        money += gain - due * rate
    return money ** (252 / len(x[first:])) - 1


if __name__ == "__main__":
    now, cheap = combo.legs(1), combo.legs(.3)
    v = {"现在": version(now), "波段1.5倍": version(now, 1.5), "期货估算+1.5倍": version(cheap, 1.5)}
    hold = now.纳指 + now.现金
    s = lambda x: (x - now.现金[x.index]).mean() / x.std() * 252 ** .5
    print("熊市和大跌\n" + pd.DataFrame({k: {n: (1 + x[a:b]).prod() - 1 for n, x in {"纳指": hold, "日内": now.日内, "波段": now.波段, **v}.items()} for k, (a, b) in
          {"2018 四季度": ("2018-10-01", "2018-12-24"), "2020 疫情": ("2020-02-20", "2020-03-23"), "2022 全年": ("2022-01-01", "2022-12-31"), "2025 二至四月": ("2025-02-19", "2025-04-08"), "论文发表后 2024-06 起": ("2024-06-01", "2026-12-31")}.items()}).round(3).to_string())
    print("论文发表后夏普", {k: round(s(x["2024-06-01":]), 2) for k, x in v.items()}, "2016–21 / 2022 起", {k: (round(s(x[:"2021"]), 2), round(s(x["2022":]), 2)) for k, x in v.items()})
    print("\n打乱重排 10 年\n" + pd.DataFrame({f"{k}{t}": deep(x, worse=w) for k, x in v.items() for t, w in (("", 0), ("，以后收益只有一半", (x.mean() * 252) / 2))} | {"纳指": deep(hold)}).T.round(3).to_string())
    d = day.Day("QQQ", "2024-01-01", "2027-01-01")
    dollars = np.median((d.c * d.v)[:, 30:361:30], axis=0)
    adv, vol = np.median((d.c * d.v).sum(1)), np.std(np.diff(np.log(d.c[:, -1])))
    raw = combo.legs(0).日内
    per_bp = (raw - now.日内).mean() * 252  # 每多 1bp 成本一年少赚多少
    print(f"\nQQQ 每天成交 {adv / 1e9:.0f} 十亿美元，决策后那一分钟中位 {np.median(dollars) / 1e6:.0f} 百万；每边多 1bp 每年少赚 {per_bp:.1%}")
    for m in (1e5, 1e6, 5e6, 1e7, 5e7, 1e8):
        size = m * 1.66  # 每单平均 1.66 倍本金
        hit = vol * 1e4 * (size / adv) ** .5  # 平方根冲击公式，系数取 1
        print(f"  本金 {m / 1e6:g} 百万：占那一分钟成交 {size / np.median(dollars):.1%}，冲击约 {hit:.2f}bp，每年少赚约 {hit * per_bp:.1%}")
    print("\n扣税后年化（每年交，按短期）")
    grow = (1 + hold).prod()
    n = len(hold) / 252
    print(pd.DataFrame({f"税率 {r:.0%}": {k: after_tax(x, r) for k, x in v.items()} | {"期货估算+1.5倍，日内按 60/40": after_tax(v["期货估算+1.5倍"], r * .4 + l * .6), "纳指拿到底再卖（长期税）": (1 + (grow - 1) * (1 - l)) ** (1 / n) - 1} for r, l in ((0, 0), (.24, .15), (.32, .15), (.408, .238))}).round(3).to_string())
