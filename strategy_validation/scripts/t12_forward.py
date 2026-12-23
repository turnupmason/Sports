"""测试12：前向测试。只读：从模拟盘拿自己下的单，用冻结的策略重算当天该怎么做，逐单逐日对账。不下单、不改任何设置。
python3 t12_forward.py              把起算日到昨天（今天收市后也算今天）还没记的交易日记上
python3 t12_forward.py selfcheck    用过去 5 个交易日检查：冻结策略重算的信号和审计引擎是否一致"""
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results/forward_testing"
CFG = json.loads((HERE / "configs/forward.json").read_text())


def frozen(day):
    f = [v for k, v in sorted(CFG["冻结版本"].items()) if k <= str(day)][-1]
    spec = importlib.util.spec_from_file_location("frozen_bot", HERE / "frozen_strategy" / f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.KEYS = HERE.parent / "cache/alpaca.curl"
    assert "paper-api" in m.BROKER
    return m, f


def history(m, day):
    a = datetime(day.year, day.month, day.day, 9, 30, tzinfo=m.NY)
    x = m.bars(a - timedelta(days=40), a + timedelta(hours=6, minutes=30), "sip")
    days = {d["date"]: d["close"] for d in m.call("GET", f"{m.BROKER}/calendar?start={day - timedelta(days=40)}&end={day}")}
    past = [x[k] for k in sorted(x) if k < day and days.get(str(k)) == "16:00" and len(x[k]) > 380]
    return x.get(day, {}), past, days.get(str(day)) == "16:00"


def theory(m, day):
    """这一天该做什么：[(第几分钟, 目标 -1..1, QQQ 下一分钟开盘价)]，和当天满仓倍数、日内理论收益（占净值）。"""
    today, past, open_ = history(m, day)
    if not open_ or len(today) < 380:
        return None
    size, rows, now, gain, turn = m.leverage(past), [], 0.0, 0.0, 0.0
    px = lambda i: next(today[j][0] for j in range(i, 390) if j in today)
    for i in [*range(29, 385, 5), 388]:
        want = 0.0 if i == 388 else m.target(today, past, i)
        if want != now:
            p = px(i + 1)
            gain -= (want - now) * p
            turn += abs(want - now) * p
            rows.append((i, want, p))
            now = want
    o = today[0][0]
    return {"满仓倍数": size, "信号": rows, "日内理论毛利": size * gain / o, "日内理论净利": size * (gain - turn * 1e-4 - turn / 2 * 3e-5) / o}


def quote(m, symbol, at):
    q = m.call("GET", f"{m.DATA.removesuffix('bars')}{symbol}/quotes?{urlencode({'start': at, 'limit': 1, 'feed': 'sip'})}")["quotes"]
    return (q[0]["bp"], q[0]["ap"]) if q else (None, None)


def record(day):
    m, version = frozen(day)
    t = theory(m, day)
    if t is None:
        return None, [{"日期": day, "事": "半天市或假日，不交易"}]
    nxt = day + timedelta(days=1)
    raw = m.call("GET", f"{m.BROKER}/orders?{urlencode({'status': 'all', 'limit': 500, 'direction': 'asc', 'after': f'{day}T05:00:00Z', 'until': f'{nxt}T05:00:00Z'})}")
    rows, cash, held = [], 0.0, {}
    main = getattr(m, "TRADE", m.SYMBOL)
    for o in raw:
        if not o["client_order_id"].startswith("ea-"):
            continue
        side, got = 1 if o["side"] == "buy" else -1, float(o["filled_qty"] or 0)
        at = datetime.fromisoformat(o["submitted_at"][:19] + "+00:00").astimezone(m.NY)
        minute = at.hour * 60 + at.minute - 570
        near = [s for s in t["信号"] if s[0] <= minute <= s[0] + 5]
        b, a = quote(m, o["symbol"], o["submitted_at"])
        mid = (a + b) / 2 if b and a else None
        price = float(o["filled_avg_price"]) if got else None
        rows.append({"日期": day, "版本": version, "代码": o["symbol"], "信号分钟": near[-1][0] if near else None, "看到的数据截至": f"{(570 + near[-1][0]) // 60}:{(570 + near[-1][0]) % 60:02d} 收线" if near else "", "理论下单": f"{(571 + near[-1][0]) // 60}:{(571 + near[-1][0]) % 60:02d}:00" if near else "", "理论价（QQQ）": near[-1][2] if near else None, "实际下单": at.strftime("%H:%M:%S"), "买卖": o["side"], "股数": float(o["qty"]), "成交": got, "没成交": float(o["qty"]) - got, "状态": o["status"], "成交价": price, "买价": b, "卖价": a, "价差bp": (a - b) / mid * 1e4 if mid else None, "预计滑点bp": 1.0, "实际滑点bp": side * (price / mid - 1) * 1e4 if mid and price else None})
        if o["symbol"] == main and price:
            cash -= side * got * price
            held[main] = held.get(main, 0) + side * got
    nav = m.equity() if day >= datetime.now(m.NY).date() - timedelta(days=1) else None
    trades = [r for r in rows if r["代码"] == main]
    odd = []
    if held.get(main):
        odd.append(f"日内收工时还剩 {held[main]} 股 {main}")
    bad = [r for r in rows if r["没成交"]]
    odd += [f"{len(bad)} 单没全成交"] if bad else []
    big = [r for r in rows if r["实际滑点bp"] is not None and abs(r["实际滑点bp"]) > CFG["报警线"]["单笔滑点bp"]]
    odd += [f"{len(big)} 单滑点超过 {CFG['报警线']['单笔滑点bp']}bp"] if big else []
    want = sum(1 for s in t["信号"])
    if len({r['信号分钟'] for r in trades if r['信号分钟'] is not None}) < want:
        odd.append(f"理论要动 {want} 次，实际下单 {len(trades)} 笔（整股凑不足一股、或程序没开时会少）")
    base = m.START if nav is None else nav
    return {"日期": day, "版本": version, "理论动作次数": want, "实际日内单数": len(trades), "理论日内收益": t["日内理论净利"], "实际日内收益": cash / base if not held.get(main) else None, "差": cash / base - t["日内理论净利"] if not held.get(main) else None, "平均实际滑点bp": pd.Series([r["实际滑点bp"] for r in rows], dtype=float).mean(), "收盘净值": nav, "异常": "；".join(odd), "明细": rows}, None


def selfcheck():
    sys.path.insert(0, str(Path(__file__).parent))
    import engine as E
    b = E.Market(E.load(), symbol="QQQ 分钟收盘")  # 机器人把 15:59 那根的最后价当昨收；引擎默认用官方收盘价
    m, _ = frozen(date(2026, 12, 28))
    rows = []
    for d in [x.date() for x in b.days[b.full][-5:]]:
        t = theory(m, d)
        i = list(b.days).index(pd.Timestamp(d))
        legs = [E.phase_leg(b, p) for p in E.SIX]
        g, turn, s = E.mean_leg(legs)
        want = min(.02 / b.vol(14)[i], 2) * (g[i] - turn[i] * 1e-4 - turn[i] / 2 * 3e-5)
        rows.append({"日期": d, "冻结策略理论": t["日内理论净利"], "审计引擎": want, "差": t["日内理论净利"] - want, "一致": abs(t["日内理论净利"] - want) < 2e-5})
    x = pd.DataFrame(rows)
    x.to_csv(OUT / "selfcheck.csv", index=False)
    print(x.to_string())
    assert x.一致.all()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "selfcheck" in sys.argv:
        selfcheck()
        sys.exit()
    m, _ = frozen(date(2026, 12, 28))
    now = datetime.now(m.NY)
    last = now.date() if now.hour * 60 + now.minute >= 16 * 60 + 20 else now.date() - timedelta(days=1)
    D, O = OUT / "daily.csv", OUT / "orders.csv"
    days = pd.read_csv(D) if D.exists() else pd.DataFrame(columns=["日期"])
    orders = pd.read_csv(O) if O.exists() else pd.DataFrame()
    d = date(2026, 12, 23)
    while d <= last:
        if d.weekday() < 5 and str(d) not in set(days.日期.astype(str)):
            r, skip = record(d)
            if r:
                orders = pd.concat([orders, pd.DataFrame(r.pop("明细"))])
                days = pd.concat([days, pd.DataFrame([r])])
            else:
                days = pd.concat([days, pd.DataFrame([{"日期": d, "异常": skip[0]["事"]}])])
        d += timedelta(days=1)
    days.to_csv(D, index=False)
    orders.to_csv(O, index=False)
    print(days.to_string() if len(days) else "还没有可以记的完整交易日")
