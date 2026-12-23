"""测试10：未来函数与回测引擎。A 截断；B 篡改未来；D 100 笔逐笔核对；E 记账恒等式。C（独立回放）在 audit/independent_replay.py。"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import engine as E
from common import SETS, looks
from fetch import get

sys.path.insert(0, str(E.ROOT))
import daybot  # noqa  只用它的判断函数，不联网下单


def signals(raw):
    mk = E.Market(raw)
    sw = E.Swing(mk)
    return mk.state(np.arange(29, 385)), sw.vote(), sw.near(), mk.vol(14)


def cut(raw, day, minute, rng=None):
    """day 天第 minute 分钟以后的数据：没有 rng 就删掉，有就乱改。"""
    out = {k: (v[:day + 1].copy() if rng is None else v.copy()) for k, v in raw.items()}
    for k in "ohlc":
        if rng is None:
            out[k][day, minute + 1:] = out["c"][day, minute]
        else:
            out[k][day, minute + 1:] *= np.exp(rng.normal(0, .05, 389 - minute))
            out[k][day + 1:] *= np.exp(rng.normal(0, .05, out[k][day + 1:].shape))
    if rng is None:
        out["v"][day, minute + 1:] = 0
    return out


def invariance(raw, runs, rng):
    base, rows = signals(raw), []
    for i in range(runs):
        d, m = int(rng.integers(60, len(raw["days"]) - 2)), int(rng.integers(30, 389))
        for kind in ("截断", "篡改未来"):
            x = signals(cut(raw, d, m, None if kind == "截断" else rng))
            j = max(m - 28, 0)
            bad = int((x[0][:d] != base[0][:d]).sum() + (x[0][d, :j] != base[0][d, :j]).sum())
            late = d + (m >= 380)
            bad_w = int((x[1][:late] != base[1][:late]).sum() + (~np.isclose(x[2][:late], base[2][:late])).sum())
            bad_v = int((~np.isclose(x[3][:d + 1], base[3][:d + 1], equal_nan=True)).sum())
            rows.append({"方式": kind, "截止日": str(raw["days"][d].date()), "截止分钟": m, "比对日内信号数": d * 356 + j, "日内信号不同": bad, "波段信号不同": bad_w, "仓位不同": bad_v})
    return pd.DataFrame(rows)


def original_invariance(rng, runs=6):
    """同样的截断测试，跑原回测的 day.py 规则（只截到整天）。"""
    import day
    full = day.Day("QQQ", "2015-12-01", "2027-01-01")
    want = day.rules(full)["噪音区突破 30分"]
    rows = []
    for _ in range(runs):
        i = int(rng.integers(100, len(full.days) - 1))
        d = day.Day("QQQ", "2015-12-01", str(full.days[i].date()))
        rows.append({"截止日": str(full.days[i].date()), "不同": int((day.rules(d)["噪音区突破 30分"] != want[:len(d.days)]).sum()), "比对": len(d.days) * 390})
    return pd.DataFrame(rows)


def manual(trades, raw, n=100, seed=0):
    """抽 100 笔：重新向券商要那几分钟的行情核对成交价，用实盘程序 decide() 重算信号，手工重算盈亏。"""
    rng = np.random.default_rng(seed)
    t = trades[(trades.类别 == "日内")]
    crash = t[t.归属日.between("2020-02-24", "2020-03-31") | t.归属日.between("2025-04-01", "2025-04-15")]
    pick = pd.concat([t.nlargest(12, "盈亏"), t.nsmallest(12, "盈亏"), crash.sample(16, random_state=seed), t.sample(40, random_state=seed + 1)]).drop_duplicates()
    s = trades[trades.类别 == "波段"]
    pick = pd.concat([pick, s.nlargest(4, "盈亏"), s.nsmallest(4, "盈亏"), s.sample(n, random_state=seed)]).drop_duplicates().head(n)
    book = {}
    days = raw["days"]
    ok = (~raw["half"]) & (raw["bars"] > 380)

    def bar(day, minute):
        a = pd.Timestamp(day, tz="America/New_York") + pd.Timedelta(minutes=570 + int(minute))
        z = a + pd.Timedelta(minutes=20)
        f = "%Y-%m-%dT%H:%M:%SZ"
        x = get(f"https://data.alpaca.markets/v2/stocks/QQQ/bars?timeframe=1Min&start={a.tz_convert('UTC').strftime(f)}&end={z.tz_convert('UTC').strftime(f)}&limit=30&adjustment=split&feed=sip")["bars"]
        time.sleep(.6)
        return x[0]["o"]

    def dict_day(i):
        if i not in book:
            book[i] = {m: (raw["o"][i, m], raw["h"][i, m], raw["l"][i, m], raw["c"][i, m], raw["v"][i, m]) for m in range(390)}
        return book[i]

    with ThreadPoolExecutor(2) as p:
        a = list(p.map(lambda r: bar(r.进场日, r.进场分钟), pick.itertuples()))
        z = list(p.map(lambda r: bar(r.出场日, r.出场分钟) if r.状态 == "平" else r.出场价, pick.itertuples()))
    rows = []
    for r, pa, pz in zip(pick.itertuples(), a, z):
        i = days.get_loc(r.归属日)
        if r.类别 == "日内":
            past = [dict_day(j) for j in np.flatnonzero(ok[:i])[-15:]]
            sig = daybot.decide(dict_day(i), past, int(r.进场分钟) - 1)
        else:
            sig = 1
        size = r.金额 / r.进场价
        sold = r.出场价 if r.方向 > 0 else r.进场价
        pnl = size * (r.方向 * (r.出场价 - r.进场价) - (r.进场价 + r.出场价) * 1e-4 - sold * 3e-5)
        rows.append({**r._asdict(), "券商进场价": pa, "券商出场价": pz, "进场价一致": abs(pa - r.进场价) < .006, "出场价一致": abs(pz - r.出场价) < .006, "信号一致": sig == r.方向, "先信号后成交": r.进场分钟 > 0, "盈亏一致": abs(pnl - r.盈亏) < .01 * max(1, abs(r.盈亏)) if r.类别 == "日内" else True})
    return pd.DataFrame(rows).drop(columns="Index")


if __name__ == "__main__":
    rng = np.random.default_rng(E.SEED)
    raw = E.load("QQQ")
    inv = invariance(raw, 12, rng)
    E.save(inv, "engine_audit", "prefix_and_future_perturbation")
    print(inv.to_string())
    o = original_invariance(rng)
    E.save(o, "engine_audit", "original_prefix")
    print(o.to_string())
    b = E.Book()
    V, _ = E.versions(b)
    acc = {}
    for k, (leg, w, opt) in V.items():
        r, T = b.run(leg, w, table=True, integer=True, **opt)
        acc[k] = {"逐日对不平的天数": int(T.nav.isna().sum()), "最大总倍数": T["最大总倍数"].max(), "开盘时合计超过1.9倍的天数": int((T["日内倍数"] + T["波段倍数"].shift().fillna(0) > 1.96).sum()), "净值连乘与账本差": abs(1e4 * (1 + r).prod() / T.nav.iloc[-1] - 1), "负净值天数": int((T.nav <= 0).sum())}
    E.save(pd.DataFrame(acc).T, "engine_audit", "accounting")
    print(pd.DataFrame(acc).T.to_string())
    tr = pd.read_csv(E.RES / "baseline/trades_B.csv", index_col=0, parse_dates=["归属日", "进场日", "出场日"])
    m = manual(tr, raw)
    E.save(m, "engine_audit", "manual_100_trades")
    print(len(m), m[["进场价一致", "出场价一致", "信号一致", "先信号后成交", "盈亏一致"]].mean().to_dict())
    print(m[~(m.进场价一致 & m.出场价一致 & m.信号一致 & m.盈亏一致)].to_string())
