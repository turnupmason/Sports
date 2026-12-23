"""买卖信号一个字不动，只换买什么来省钱：日内用三倍基金 TQQQ 代替 QQQ（占的钱只有三分之一，整股也细）；
波段超过 1 倍的部分用两倍基金 QLD 代替借钱；剩下的闲钱放短期国债基金。TQQQ、QLD 都用真实行情。
按 1 万美元、今天的股价取整股，两套合计的风险照旧最多 1.9 倍。
python fund.py"""
import numpy as np
import pandas as pd

import combo
import day
import health
from calm import pain
from honest import votes

PRICE = {"QQQ": 672.5, "TQQQ": 52.6, "QQQM": 276.9, "QLD": 75.9, "BILL": 100.3}  # 2026-12-23
PHASES = (0, 5, 10, 15, 20, 25)
LOAN, FEE_BP = .0675, 1e-4


def legs():
    """日内每天收益（1 倍名义、已扣成本）：用 QQQ 做、用 TQQQ 做。信号都看 QQQ。"""
    q, t = (day.Day(s, "2015-12-01", "2027-01-01") for s in ("QQQ", "TQQQ"))
    first, at = q.o[:, :1], np.arange(390)
    base = np.nan_to_num(q.before, nan=first[0, 0])[:, None]
    noise = pd.DataFrame(np.abs(q.c / first - 1)).rolling(14).mean().shift().to_numpy()
    top, low = np.maximum(np.maximum(first, base) * (1 + noise), q.vwap), np.minimum(np.minimum(first, base) * (1 - noise), q.vwap)
    state = np.where(q.c > top, 1.0, np.where(q.c < low, -1.0, 0.0))
    w = 0
    for s in PHASES:
        look = ((at - s) % 30 == 29) & (at >= 29) & (at <= 384)
        one = pd.DataFrame(np.where(look, state, np.nan)).ffill(axis=1).fillna(0).to_numpy().copy()
        one[:, 388:] = 0
        w = w + one / len(PHASES)
    where = q.days.get_indexer(t.days)
    a = q.result(w, 1e-4)[0]
    b = t.result(w[where] / 3, 3e-4)[0]  # 每边 3bp 的 TQQQ 等于 1bp 的 QQQ
    print(f"TQQQ 缺 {len(q.days) - len(t.days)} 天；两边都有的日子，每天收益相关 {a.reindex(t.days).corr(b):.4f}，每年差 {(b - a.reindex(t.days)).mean() * 252:.2%}")
    return a, b.reindex(q.days).fillna(a), pd.Series(np.minimum(.02 / q.vol, 2), q.days)  # TQQQ 早年分钟线不全的日子照用 QQQ 的


def account(z, x, size, w, money, cheap=False, lever=False, bills=False):
    """x：1 倍日内收益。返回每天账户收益。cheap：日内走 TQQQ；lever：超过 1 倍的波段走 QLD；bills：闲钱买短债。"""
    whole = (lambda v, s: np.floor(money * v / PRICE[s]) * PRICE[s] / money) if money else (lambda v, s: v)
    fit = np.minimum(size, (1.9 - w).clip(lower=0))
    dollars = whole(fit / 3, "TQQQ") if cheap else whole(fit, "QQQ")
    out = x * dollars * (3 if cheap else 1)
    extra = (w - 1).clip(lower=0) if lever else w * 0
    b = whole(extra, "QLD")
    a = whole(w - 2 * extra, "QQQM")
    spare = 1 - a - b
    s = whole((spare - .02).clip(lower=0), "BILL") if bills else w * 0  # 留 2% 现金
    out = out + a * z.qqq + b * z.qld + s * z.bill - (-spare).clip(lower=0) * LOAN / 252
    return out - (a.diff().abs() + b.diff().abs() + s.diff().abs()).fillna(0) * FEE_BP


if __name__ == "__main__":
    z = combo.legs(1)
    for k, s in (("qqq", "QQQ"), ("qld", "QLD"), ("bill", "BIL")):
        c = pd.read_pickle(f"cache/us/day_{s}.pkl")["c"]
        c.index = c.index.normalize().tz_localize(None)
        z[k] = c.pct_change().reindex(z.index).fillna(0)
    a, b, size = (v.reindex(z.index).fillna(0) for v in legs())
    w = votes()[0].shift().reindex(z.index).fillna(0) * 1.5
    print(f"波段超过 1 倍的日子占 {(w > 1).mean():.0%}，闲钱平均占本金 {(1 - w).clip(lower=0).mean():.0%}；QLD 每年比两倍 QQQ 少 {((2 * z.qqq - z.qld).mean() * 252):.2%}")
    for money in (0, 10_000):
        v = {"现在": account(z, a, size, w, money), "＋日内用 TQQQ": account(z, b, size, w, money, True), "＋闲钱买短债": account(z, b, size, w, money, True, False, True), "＋QLD 代替借钱（全套）": account(z, b, size, w, money, True, True, True)}
        for tag, (p, q) in {"2016–2021": ("2016", "2021"), "2022 起": ("2022", "2026"), "全部": ("2016", "2026")}.items():
            print(f"\n{f'本金 {money:,}' if money else '不算整股'}，{tag}\n" + pd.DataFrame({k: pain(x[p:q]) | {"税后": health.after_tax(x[p:q], .2975)} for k, x in v.items()}).T.round(3).to_string())
