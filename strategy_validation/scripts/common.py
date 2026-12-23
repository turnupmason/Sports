"""指标、交易明细、分钟级净值。口径写在每个函数里，报告附录 A 直接引用。"""
import sys

import numpy as np
import pandas as pd

from engine import ALL30, CFG, COST, HALF, SIX, looks, naive  # noqa

sys.path.insert(0, str(__import__("engine").ROOT))
from health import after_tax  # noqa  每年年底按 29.75% 交税，亏损结转

SETS = {"A": HALF, "B": SIX, "C": ALL30, "B+": SIX}


def cagr(r):
    return float(np.prod(1 + np.asarray(r)) ** (252 / len(r)) - 1)


def drawdown(r):
    e = np.r_[1, np.cumprod(1 + np.asarray(r))]
    return 1 - e / np.maximum.accumulate(e)


def quick(r, rf=None):
    """年化、夏普（减国债）、索提诺、卡玛、最大回撤。"""
    x = np.asarray(r) - (0 if rf is None else np.asarray(rf.reindex(r.index) if isinstance(r, pd.Series) else rf))
    dd, a = drawdown(r).max(), cagr(r)
    down = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    return {"年化": a, "夏普": x.mean() / x.std(ddof=1) * 252 ** .5, "索提诺": x.mean() / down * 252 ** .5, "卡玛": a / dd if dd else np.nan, "最大回撤": dd, "波动": np.std(r, ddof=1) * 252 ** .5}


def streak(x):
    best = now = 0
    for v in x:
        now = now + 1 if v else 0
        best = max(best, now)
    return best


def trade_log(b, version, leg_phases, T, w=None):
    """日内：每份每次从进场到离场算一笔。波段：四条规则每条从买到卖算一笔（最后没卖的按最后收盘估值，标“未平”）。
    盈亏按当时净值折成美元，已扣成本。"""
    mk, k = b.mk, b.ok
    nav0 = T.nav.shift().fillna(CFG["initial_capital"])
    fit = T["日内倍数"]
    pos_of = {d: i for i, d in enumerate(mk.days)}
    rows = []
    n = len(leg_phases)
    for p in leg_phases:
        at = looks(p)
        s = mk.state(at)
        s[~k] = 0
        for d, j in zip(*np.nonzero(np.diff(np.c_[np.zeros(len(s)), s], axis=1))):
            if s[d, j] == 0:
                continue
            e = next((i for i in range(j + 1, len(at)) if s[d, i] != s[d, j]), None)
            mi, mo = at[j] + 1, 389 if e is None else at[e] + 1
            a, z, day = mk.o[d, mi], mk.o[d, mo], mk.days[d]
            size = nav0[day] * fit[day] / n / mk.o0[d]
            bp = COST["trade_bp_per_side"] * 1e-4
            sold = z if s[d, j] > 0 else a
            rows.append(("日内", f"第{p}分份", day, int(s[d, j]), day, mi, a, day, mo, z, size * (s[d, j] * (z - a) - (a + z) * bp - sold * COST["sell_fee"]), size * a, (mo - mi) / 390, "平"))
    sw = b.sw
    rules = {"RSI2 超跌": sw.cut(sw.oversold()), "连跌三天": sw.cut(sw.drops()), "MACD 零轴": sw.cut(sw.macd()), "站上 50 日线": sw.cut(sw.above())}
    ok = np.flatnonzero(k & mk.full)
    for name, x in rules.items():
        v = x[ok]
        i = 0
        while i < len(v):
            if v[i] == 0:
                i += 1
                continue
            j = i
            while j < len(v) and v[j]:
                j += 1
            d, e = ok[i], ok[j] if j < len(v) else None
            a = b.p_in[d]
            z, last = (b.p_in[e], e) if e is not None else (mk.close[ok[-1]], ok[-1])
            div = b.div[d + 1:last + 1].sum()
            size = T.nav[mk.days[d]] * .375 / a
            cost = size * (a + z) * COST["trade_bp_per_side"] * 1e-4 + size * z * COST["sell_fee"]
            rows.append(("波段", name, mk.days[d], 1, mk.days[d], 381, a, mk.days[last], 381 if e is not None else 390, z, size * (z - a + div) - cost, size * a, float(last - d), "平" if e is not None else "未平"))
            i = j
    t = pd.DataFrame(rows, columns=["类别", "来源", "归属日", "方向", "进场日", "进场分钟", "进场价", "出场日", "出场分钟", "出场价", "盈亏", "金额", "持有天数", "状态"])
    t["收益率"] = t.盈亏 / t.金额
    t["占净值"] = t.盈亏 / t.进场日.map(T.nav.shift().fillna(CFG["initial_capital"]))
    return t.sort_values(["出场日", "出场分钟"]).reset_index(drop=True)


def minute_nav(b, phases, T, trade=None):
    """每分钟净值（一本账盯市），返回 天×390。"""
    mk = b.mk
    k = np.flatnonzero(b.ok)
    o, c = mk.o[k], mk.c[k]
    run = np.zeros((len(k), 390))
    for p in phases:
        at = looks(p)
        held = np.zeros((len(k), 391))
        s = mk.state(at)[k]
        for j, m in enumerate(at):
            held[:, m + 1:390] = s[:, j:j + 1]
        held[:, 389:] = 0
        before = np.c_[np.zeros(len(k)), held[:, :389]]
        step = held[:, :390] * (c - o) + before * (o - np.c_[o[:, :1], c[:, :-1]])
        run += np.cumsum(step, 1) / o[:, :1] / len(phases)
    nav0 = np.r_[CFG["initial_capital"], T.nav.to_numpy()[:-1]]
    have1 = (T["波段倍数"] * T.nav).to_numpy() / mk.close[k]  # 收盘后股数
    have0 = np.r_[0, have1[:-1]]
    prev = np.r_[mk.close[k[0]], mk.close[k][:-1]]
    div = b.div[k]
    hold = have0[:, None] * (c + div[:, None] - prev[:, None])
    p_in = b.p_in[k]
    late = np.arange(390) >= 381
    hold[:, late] = (have0 * (p_in + div - prev))[:, None] + have1[:, None] * (c[:, late] - p_in[:, None])
    return nav0[:, None] + run * (T["日内倍数"].to_numpy() * nav0)[:, None] + hold


def full_metrics(b, name, r, T, trades, path):
    """50 项指标。"""
    rf = b.rf.reindex(r.index)
    e = CFG["initial_capital"] * (1 + r).cumprod()
    top = e.cummax().clip(lower=CFG["initial_capital"])
    dd = 1 - e / top
    low = dd.idxmax()
    begin = e[:low].idxmax() if (e[:low] >= top[low] - 1e-9).any() else r.index[0]
    back = e[low:][e[low:] >= top[low]]
    under = dd > 0
    spell = under.groupby((~under).cumsum()).sum()
    lows, peak = path.min(1), np.maximum.accumulate(path.max(1))
    peak0 = np.r_[CFG["initial_capital"], peak[:-1]]
    week, month, year = ((1 + r).resample(f).prod() - 1 for f in ("W-FRI", "ME", "YE"))
    fullyear = year[year.index.year < CFG["ytd_year"]]
    win, lose = trades.盈亏[trades.盈亏 > 0], trades.盈亏[trades.盈亏 <= 0]
    q = quick(r, b.rf)
    n = len(r) / 252
    tax_free = e.iloc[-1]
    money, spare, taxes = CFG["initial_capital"], 0.0, 0.0
    for _, g in r.groupby(r.index.year):
        gain = money * ((1 + g).prod() - 1)
        due = max(gain - spare, 0) * COST["tax_rate"]
        spare = max(spare - gain, 0)
        money += gain - due
        taxes += due
    nav0 = T.nav.shift().fillna(CFG["initial_capital"])
    notional = (T["成交额倍"] * nav0).sum()
    fees = T.成本.sum()
    v = r.to_numpy()
    return {
        "初始资金": CFG["initial_capital"], "最终资金": tax_free, "累计收益率": tax_free / CFG["initial_capital"] - 1, "CAGR": q["年化"], "算术平均年收益": r.mean() * 252, "税前年化": q["年化"], "税后年化": after_tax(r, COST["tax_rate"]),
        "年化波动": q["波动"], "Sharpe": q["夏普"], "Sortino": q["索提诺"], "Calmar": q["卡玛"], "最大回撤": dd.max(), "平均回撤": dd[dd > 0].mean(), "最大盘中回撤": (1 - lows / np.maximum(peak0, path[:, 0])).max(), "最大收盘回撤": dd.max(),
        "回撤开始": str(begin.date()), "回撤最低": str(low.date()), "回撤恢复": str(back.index[0].date()) if len(back) else "未恢复", "最长回本月数": (back.index[0] - low).days / 30.44 if len(back) else np.nan, "最长水下月数": spell.max() / 21, "Ulcer Index": float(np.sqrt((dd ** 2).mean())),
        "Profit Factor": win.sum() / -lose.sum(), "胜率": len(win) / len(trades), "盈亏比": win.mean() / -lose.mean(), "每笔期望（占净值）": trades.占净值.mean(), "总交易次数": len(trades), "每年交易次数": len(trades) / n, "日内平均持仓小时": trades[trades.类别 == "日内"].持有天数.mean() * 6.5, "波段平均持仓交易日": trades[trades.类别 == "波段"].持有天数.mean(),
        "最大连续亏损次数": streak(trades.盈亏 <= 0), "最大连续盈利次数": streak(trades.盈亏 > 0), "单笔最大盈利（占净值）": trades.占净值.max(), "单笔最大亏损（占净值）": trades.占净值.min(), "最差单日": r.min(), "最差单周": week.min(), "最差单月": month.min(), "最差完整年": fullyear.min(),
        "盈利月份比例": (month > 0).mean(), "盈利完整年份比例": (fullyear > 0).mean(), "有持仓的日子比例": float(((T["波段倍数"] > 0) | (T["成交额倍"] > 0)).mean()), "平均波段敞口": T["波段倍数"].mean(), "平均日内可用敞口": T["日内倍数"].mean(), "最大总敞口": T["最大总倍数"].max(), "平均总敞口上限": T["最大总倍数"].mean(),
        "年换手（倍本金）": T["成交额倍"].sum() / n, "手续费规费（占成本约）": notional / 2 * COST["sell_fee"], "滑点价差总额": fees - notional / 2 * COST["sell_fee"], "成本总额": fees, "借款利息净额": T.利息.sum(), "税费总额": taxes,
        "VaR95": -np.quantile(v, .05), "VaR99": -np.quantile(v, .01), "CVaR95": -v[v <= np.quantile(v, .05)].mean(), "CVaR99": -v[v <= np.quantile(v, .01)].mean(), "偏度": float(pd.Series(v).skew()), "超额峰度": float(pd.Series(v).kurt()),
        "YTD2026": float((1 + r[str(CFG["ytd_year"])]).prod() - 1)}
