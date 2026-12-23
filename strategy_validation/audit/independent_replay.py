"""独立重放：只依据 daybot.py 的规则，用整数股、现金账本逐分钟重做它从 2016-02-01 起每天会下的单。
没有引用任何研究脚本（day/chart/combo/luck/honest）。
QQQM 2020-10 才上市，全程用 QQQ 价 x 0.414（今天约 277 美元）代替。
python3 strategy_validation/audit/independent_replay.py"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "strategy_validation/results/engine_audit"
LOOK, RISK, CAP, SWING_CAP = 14, 0.02, 2.0, 1.5
LOAN, SELL_FEE, BP = 0.0675, 3e-5, 1e-4
QQQM = 277 / 669.19
FIRST = "2016-02-01"

STEPS = sorted([*range(29, 385, 5), 380, 388])
HALF_RULE = ((7, 3), (12, 24))  # 感恩节次日另判


def is_half(d):
    """交易所日历的提前收市日（bot 用券商日历的 close != 16:00 判断）。"""
    friday_after = d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29
    return friday_after or (d.month, d.day) in HALF_RULE


def load():
    """分钟矩阵（天 x 390）、日线、分红。"""
    m = pd.read_pickle(ROOT / "cache/us/QQQ.pkl")
    adj = pd.read_pickle(ROOT / "cache/us/day_QQQ.pkl")
    m = m[~m.index.duplicated()]
    days = m.index.normalize()
    minute = m.index.hour * 60 + m.index.minute - 570
    dates = adj.index
    assert dates.equals(days.unique().sort_values()), "分钟和日线的日期对不上"
    row = dates.get_indexer(days)
    x = {}
    for k in "ohlcv":
        x[k] = np.full((len(dates), 390), np.nan)
        x[k][row, minute] = m[k].to_numpy(float)
    half = np.array([is_half(d) for d in dates])
    for k in "ohlcv":  # 提前收市日 13:00 以后是盘后成交，不是正式交易
        x[k][half, 211:] = np.nan
    count = np.isfinite(x["c"]).sum(1)
    c = pd.DataFrame(x["c"]).ffill(axis=1).to_numpy()  # 没成交就用之前最近的
    # 下一个有成交分钟的开盘价：minute>=m 的第一根
    nxt = pd.DataFrame(x["o"]).bfill(axis=1).to_numpy()
    nxt = np.where(np.isnan(nxt), c, nxt)
    # 用“分钟收盘 / 复权日线”的台阶反推每次分红，再还原未复权的官方收盘价
    ratio = pd.Series(np.where(half, c[:, 209], c[:, 389]) / adj.c.to_numpy(), dates)
    ex = []
    for (y, mo), g in ratio.groupby([dates.year, dates.month]):
        if mo not in (3, 6, 9, 12):
            continue
        best = None
        for d in g.index:
            if 15 < d.day < 29 and d.weekday() == 0:
                i = dates.get_loc(d)
                a, b = ratio.iloc[max(i - 15, 0):i], ratio.iloc[i:i + 15]
                if len(a) and len(b):
                    err = (a - a.median()).abs().sum() / len(a) + (b - b.median()).abs().sum() / len(b)
                    if best is None or err < best[0]:
                        best = (err, i)
        ex.append(best[1])
    factor, div = np.empty(len(dates)), np.zeros(len(dates))
    edges = [0, *ex, len(dates)]
    for a, b in zip(edges, edges[1:]):
        factor[a:b] = ratio.iloc[a:b].median()
    raw = adj.c.to_numpy() * factor
    for i in ex:
        div[i] = raw[i - 1] * (1 - factor[i] / factor[i - 1])  # 复权因子 = 1 - 分红/前收
    return dates, x, c, nxt, count, half, raw, div


def index_tail():
    s = pd.read_csv(ROOT / "cache/long/NASDAQ100.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    return s


def vote(c):
    """照抄 daybot.vote 的定义，重写一遍。"""
    c = [float(v) for v in c]  # numpy 的真假值相加是“或”，必须先转成普通数
    fast = slow = c[0]
    up = down = 0.0
    dip = drop = False
    n = len(c)
    for i in range(1, n):
        d = c[i] - c[i - 1]
        fast += (c[i] - fast) * 2 / 13
        slow += (c[i] - slow) * 2 / 27
        up, down = (up + max(d, 0)) / 2, (down + max(-d, 0)) / 2
        if i < 5:
            continue
        dip = 100 * up < 10 * (up + down) or (dip and c[i] <= sum(c[i - 4:i + 1]) / 5)
        drop = c[i] < c[i - 1] < c[i - 2] < c[i - 3] or (drop and d <= 0)
    return (dip + drop + (fast > slow) + (c[-1] > sum(c[-50:]) / 50)) / 4


def signals(data, iex_weight=None, past_by_count=False):
    """每天每个时点的方向份额、当日日内杠杆、波段目标。只用到第 m 分钟为止的数据。"""
    dates, x, c, nxt, count, half, raw, div = data
    ok = (count > 380) & ~half
    typical = (x["h"] + x["l"] + x["c"]) / 3
    pv, v = np.nancumsum(typical * x["v"], 1), np.nancumsum(x["v"], 1)
    move_ = np.abs(c / x["o"][:, :1] - 1)
    good = np.flatnonzero(ok)
    idx = index_tail()
    old = idx[idx.index < dates[0].tz_localize(None)]
    old = old * raw[0] / idx.loc[dates[0].tz_localize(None)]
    hist_dates = old.index.append(dates.tz_localize(None))
    hist = np.r_[old.to_numpy(), raw]
    offset = len(old)
    out = {}
    begin = dates.searchsorted(pd.Timestamp(FIRST, tz=dates.tz))
    for t in range(begin, len(dates)):
        if half[t]:
            continue
        since = dates[t].tz_localize(None) - pd.Timedelta(days=40)
        p = good[(good < t) & (dates[good].tz_localize(None) >= since)]
        if len(p) < LOOK + 1:
            continue
        last = c[p[-LOOK - 1:], 389]
        size = min(RISK / np.std(last[1:] / last[:-1] - 1, ddof=1), CAP)
        noise = move_[p[-LOOK:]].mean(0)
        first, before = x["o"][t, 0], c[p[-1], 389]
        hi, lo = max(first, before) * (1 + noise), min(first, before) * (1 - noise)
        if iex_weight is None:
            vw = pv[t] / v[t]
        else:  # 实盘免费行情：最近 15 分钟只有 IEX 的量
            q = np.arange(390) - 15
            a = np.where(q >= 0, pv[t][np.maximum(q, 0)], 0)
            b = np.where(q >= 0, v[t][np.maximum(q, 0)], 0)
            vw = (a + (pv[t] - a) * iex_weight) / (b + (v[t] - b) * iex_weight)
        s = (c[t] > np.maximum(hi, vw)).astype(int) - (c[t] < np.minimum(lo, vw)).astype(int)
        way = {m: sum(s[i] for i in range(m, m - 30, -5) if i >= 29) / 6 for m in range(29, 385, 5) if m != 380}
        j = offset + t
        k = hist_dates.searchsorted(hist_dates[j] - pd.Timedelta(days=1100))
        stale = {m for m in way if not np.isfinite(x["c"][t, m - 5:m + 1]).any()}  # 行情太旧那一次不动
        out[t] = (size, way, vote([*hist[k:j], c[t, 380]]) * SWING_CAP, stale)
    return out


def replay(data, sig, start=10_000.0, dividends=True, bp=BP, loan=LOAN, whole=True, room=1.9, legs="both",
           swing_close=False, band=0.1, keep_trades=True):
    """现金账本。返回 (每日表, 成交表)。"""
    dates, x, c, nxt, count, half, raw, div = data
    q_int = int if whole else (lambda v: v)
    q_round = round if whole else (lambda v: v)
    cash, qqq, sw = start, 0, 0
    rows, trades = [], []
    nav, mark = start, None
    peak = start  # 分钟级最高净值
    begin = dates.searchsorted(pd.Timestamp(FIRST, tz=dates.tz))
    yesterday = dates[begin]
    tot_fee = 0.0

    for t in range(begin, len(dates)):
        cost_day = intr = d_cash = pnl_i = pnl_s = 0.0
        nights = (dates[t].tz_localize(None) - yesterday.tz_localize(None)).days
        yesterday = dates[t]
        intr = min(cash, 0) * loan / 360 * nights
        cash += intr
        if dividends and sw:
            d_cash = sw * div[t] * QQQM
            cash += d_cash
        px_s = mark if mark is not None else raw[t]  # 波段上次计价（QQQ 价）
        px_i = 0.0
        low_nav, gross, dd = math.inf, 0.0, 0.0
        at = 0  # 已经按分钟计过价的位置
        end = 211 if half[t] else 390

        def fill(m, sym, qty):
            """第 m 分钟走完后决定，下一分钟开盘成交。"""
            nonlocal cash, qqq, sw, px_i, px_s, pnl_i, pnl_s, cost_day
            if not qty:
                return
            p = nxt[t, min(m + 1, 389)]
            unit = p * (QQQM if sym == "QQQM" else 1)
            fee = abs(qty) * unit * bp + max(-qty, 0) * unit * SELL_FEE
            if sym == "QQQ":
                pnl_i += qqq * (p - px_i)
                px_i, qqq = p, qqq + qty
            else:
                pnl_s += sw * (p - px_s) * QQQM
                px_s, sw = p, sw + qty
            cash -= qty * unit + fee
            cost_day += fee
            if keep_trades:
                clock = lambda k: f"{(570 + k) // 60:02d}:{(570 + k) % 60:02d}"
                trades.append((dates[t].date(), clock(m + 1), clock(m + 1), sym, "buy" if qty > 0 else "sell", abs(qty), round(unit, 4), fee))

        def watch(to):
            """从 at 到 to 分钟（不含）按现有持仓逐分钟看净值的最低、最高。"""
            nonlocal at, low_nav, gross, peak, dd
            if to <= at:
                return
            h, l = x["h"][t, at:to], x["l"][t, at:to]
            h, l = h[np.isfinite(h)], l[np.isfinite(l)]
            if len(h):
                n = sw * QQQM + qqq
                a, b = cash + n * h, cash + n * l
                worst, best = np.minimum(a, b), np.maximum(a, b)
                low_nav = min(low_nav, worst.min())
                top = np.maximum.accumulate(np.r_[peak, best])
                dd = min(dd, (worst / top[:-1] - 1).min())
                peak = top[-1]
                g = abs(qqq) + abs(sw) * QQQM
                gross = max(gross, (g * h / a).max(), (g * l / b).max())
            at = to

        if t in sig:
            size, way, share, stale = sig[t]
            full = None

            def money(m):
                return cash + (sw * QQQM + qqq) * c[t, m]

            def swing(m):
                price, eq = c[t, m] * QQQM, money(m)
                s = min(share, max(room * eq - abs(qqq) * c[t, m], 0) / eq)
                gap = q_int(eq * s / price) - sw
                if abs(gap) * price > band * eq:
                    fill(m, "QQQM", gap)

            for m in STEPS:
                watch(m + 1)
                if m == 388:
                    fill(m, "QQQ", -qqq)
                    if legs != "day":
                        swing(m)
                elif m == 380:
                    if legs != "day":
                        swing(m)
                elif legs != "swing" and m not in stale:
                    if full is None:
                        eq = money(m)
                        full = min(eq * size, max(room * eq - abs(sw) * QQQM * c[t, m], 0)) / x["o"][t, 0]
                    want = q_round(full * way[m])
                    if want * qqq < 0:
                        fill(m, "QQQ", -qqq)
                    fill(m, "QQQ", want - qqq)
        watch(end)
        assert qqq == 0
        # 收盘用官方收盘价计价
        pnl_s += sw * (raw[t] - px_s) * QQQM
        mark = raw[t]
        value = sw * raw[t] * QQQM
        new = cash + value
        assert abs(new - nav - (pnl_i + pnl_s + intr + d_cash - cost_day)) < 1e-6, dates[t]
        nav = new
        low_nav = min(low_nav, nav)
        dd = min(dd, nav / peak - 1)
        peak = max(peak, nav)
        tot_fee += cost_day
        rows.append((dates[t].date(), nav, cash, sw, value, pnl_i, pnl_s, intr, d_cash, cost_day, gross, low_nav, dd))
    day = pd.DataFrame(rows, columns=["date", "nav", "cash", "swing_shares", "swing_value", "intraday_pnl", "swing_pnl", "interest", "dividends", "costs", "max_gross_exposure", "intraday_low_nav", "minute_drawdown"])
    tr = pd.DataFrame(trades, columns=["date", "decided", "filled", "symbol", "side", "qty", "price", "cost"])
    assert np.allclose(day.cash + day.swing_value, day.nav)
    if keep_trades:
        assert abs(tr.cost.sum() - day.costs.sum()) < 1e-6
        sign = np.where(tr.side == "buy", 1, -1)
        flow = -(sign * tr.qty * tr.price).sum() - tr.cost.sum() + day.interest.sum() + day.dividends.sum()
        assert abs(start + flow - cash) < 0.0001 * len(tr) * tr.qty.max(), "成交表加总对不上现金"
        assert tr[tr.symbol == "QQQ"].assign(q=sign[tr.symbol == "QQQ"] * tr.qty[tr.symbol == "QQQ"]).groupby("date").q.sum().eq(0).all()
    return day, tr


def summary(day, start=10_000.0):
    nav = pd.Series(day.nav.to_numpy(), pd.to_datetime(day.date))
    r = nav.pct_change().fillna(nav.iloc[0] / start - 1)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    top = np.maximum.accumulate(np.r_[start, nav])[1:]
    dd = nav / top - 1
    ends = nav.groupby(nav.index.year).last()
    monthly = nav.resample("ME").last()
    return {"final": round(nav.iloc[-1], 2), "cagr": (nav.iloc[-1] / start) ** (1 / years) - 1, "simple_annual": r.mean() * 252, "vol": r.std() * 252 ** 0.5,
            "sharpe_rf0": r.mean() / r.std() * 252 ** 0.5, "max_dd_close": dd.min(), "max_dd_close_date": str(dd.idxmin().date()),
            "max_dd_intraday": day.minute_drawdown.min(), "max_dd_intraday_date": str(day.date[day.minute_drawdown.idxmin()]),
            "worst_day": r.min(), "losing_months": float((monthly / monthly.shift().fillna(start) - 1 < 0).mean()),
            "max_gross": day.max_gross_exposure.max(), "costs": day.costs.sum(), "interest": day.interest.sum(), "dividends": day.dividends.sum(),
            "intraday_pnl": day.intraday_pnl.sum(), "swing_pnl": day.swing_pnl.sum(),
            "yearly": {int(y): round(float(v), 4) for y, v in (ends / ends.shift().fillna(start) - 1).items()}}


if __name__ == "__main__":
    assert vote(np.r_[np.linspace(1, 9, 90), np.linspace(9, 8.7, 4)]) == 1 and vote(np.linspace(9, 1, 90)) == 0.5
    data = load()
    print("分红还原：", {str(data[0][i].date()): round(float(v), 3) for i, v in enumerate(data[7]) if v})
    sig = signals(data)
    out = {}
    for name, kw in {"with_dividends": {}, "no_dividends_like_bot_ledger": {"dividends": False}, "intraday_only": {"legs": "day"}, "swing_only": {"legs": "swing"},
                     "start_100k": {"start": 100_000.0}, "start_2k": {"start": 2_000.0}}.items():
        day, tr = replay(data, sig, **kw)
        out[name] = summary(day, kw.get("start", 10_000.0)) | {"fills": len(tr)}
        if name == "with_dividends":
            day.to_csv(OUT / "replay_daily.csv", index=False, float_format="%.6f")
            tr.to_csv(OUT / "replay_trades.csv", index=False)
            main_day = day
    day, _ = replay(data, signals(data, iex_weight=0.025), keep_trades=False)
    out["live_feed_iex_last15min"] = summary(day)
    (OUT / "replay_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(pd.DataFrame({k: {a: b for a, b in v.items() if a != "yearly"} for k, v in out.items()}).to_string())
    print(pd.DataFrame({k: v["yearly"] for k, v in out.items()}).to_string())
