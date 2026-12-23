"""冻结版 daybot_v2 的安全加固版。买卖规则一条不改，全部直接用 v2 的函数；这里只管“单子怎么下、出事怎么停”。
python3 daybot_v3.py         跑完今天（risk_config.json 里 confirmed 要先改成 true）
python3 daybot_v3.py look    只看现在的判断，不下单
在本文件旁边建一个叫 STOP 的空文件 = 紧急停机。
退出码：0 正常；1 有报警（看 state/alerts/日期.txt）；2 已经有一个在跑。"""
import fcntl
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlencode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE, STOP = HERE / "state", HERE / "STOP"
CFG = json.loads((HERE / "risk_config.json").read_text(encoding="utf-8"))

sys.dont_write_bytecode = True  # 不往冻结目录里写缓存
_spec = importlib.util.spec_from_file_location("daybot_v2", ROOT / "strategy_validation/frozen_strategy/daybot_v2.py")
bot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bot)
bot.KEYS = ROOT / "cache" / "alpaca.curl"  # v2 按自己所在目录找钥匙，冻结目录里没有
old = SimpleNamespace(**{k: getattr(bot, k) for k in ("held", "snapshot", "full_size", "payouts", "today_bars", "closes", "equity")})

TRADE, OURS, BROKER = bot.TRADE, bot.OURS, bot.BROKER
STEPS = sorted({0, *range(30, 386, 5), 381, 389})  # v2 看盘的时刻，开盘后第几分钟
DONE = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}
S = {"alerts": 0, "stopping": False, "seen": {}, "splits": {}, "last_daily": None}
NETWORK = (RuntimeError, subprocess.CalledProcessError, ValueError)  # ValueError：回来的不是完整 JSON


class Stop(BaseException):
    """紧急停机。不继承 Exception，免得被 v2 的 except Exception 吃掉。"""


# ---------- 记录和报警 ----------
def now():
    return datetime.now(bot.NY)


def stamp(text):
    """券商给的时间 → datetime。小数秒位数不定，统一成 6 位（Python 3.9 只认 6 位）。"""
    return datetime.fromisoformat(re.sub(r"\.\d+", lambda m: (m[0] + "000000")[:7], text).replace("Z", "+00:00"))


def append(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def record(kind, **more):
    append(STATE / f"logs/{now().date()}.jsonl", json.dumps({"t": now().isoformat(), "kind": kind, **more}, ensure_ascii=False, default=str))


def alert(text):
    S["alerts"] += 1
    record("报警", text=text)
    append(STATE / f"alerts/{now().date()}.txt", f"{now():%H:%M:%S} {text}")
    print(f"{now():%H:%M:%S} 【报警】{text}", flush=True)


def say(*words, **_):
    """顶替 v2 的 print：屏幕照打，也存日志；v2 自己说出错的当报警。"""
    text = " ".join(map(str, words))
    if any(k in text for k in ("出错", "没调成", "！！")):
        return alert(text)
    record("说明", text=text)
    print(text, flush=True)


def limit(name, bad, text):
    """阈值类检查：没启用只报警，启用了才拦。"""
    if bad:
        on = CFG["limits"][name]["enabled"]
        alert(text + ("，不下这一单" if on else "（阈值未启用，只记录）"))
        if on:
            raise RuntimeError(text)


def value(name):
    return CFG["limits"][name]["value"]


def nap(seconds):
    """顶替 v2 的 sleep：每 5 秒看一眼有没有 STOP 文件。"""
    until = now() + timedelta(seconds=seconds)
    while True:
        if STOP.exists() and not S["stopping"]:
            raise Stop
        left = (until - now()).total_seconds()
        if left <= 0:
            return
        time.sleep(min(left, 5))


# ---------- 和券商说话 ----------
def code(e):
    m = re.search(r"返回 (\d{3})", str(e))
    return int(m[1]) if m else 0  # 0：没收到券商的回答


def call(method, url, body=None):
    """顶替 v2 的 call：每次请求和结果都存日志；查询断网、限速、券商故障会再试两次；下单不在这里重发。"""
    for wait in (2, 4, None) if method == "GET" else (None,):
        try:
            got, err = bot.send(method, url, body), None
        except NETWORK as e:
            got, err = None, e
        text = json.dumps(got, ensure_ascii=False)
        record("请求", method=method, url=url, body=body, ok=err is None, result=str(err) if err else text if len(text) < 2000 or method != "GET" else f"{len(text)} 字")
        if err is None:
            if "timeframe=1Day" in url and got.get("bars", {}).get(bot.SYMBOL):
                S["last_daily"] = stamp(got["bars"][bot.SYMBOL][-1]["t"]).astimezone(bot.NY).date()
            return tidy(got) if method == "GET" and "/orders?" in url else got
        if wait is None or 400 <= code(err) < 500 and code(err) != 429:
            raise err
        nap(wait)


def ratio(symbol, day):
    """day 那天的 1 股现在是几股。"""
    today = now().date()
    if today not in S["splits"]:
        q = {"symbols": ",".join(OURS), "types": "forward_split,reverse_split", "start": bot.SINCE, "end": str(today), "limit": 1000}
        got = call("GET", f"{bot.PAYOUT}?{urlencode(q)}")["corporate_actions"]
        S["splits"] = {today: got.get("forward_splits", []) + got.get("reverse_splits", [])}
    r = 1.0
    for a in S["splits"][today]:
        if a["symbol"] == symbol and a["ex_date"] > str(day):
            r *= a["new_rate"] / a["old_rate"]
    return r


def tidy(page):
    """补 v2 账本的两个洞：部分成交后撤掉的单可能没有 filled_at（v2 会崩）；拆股前的成交换算成现在的股数和价。"""
    for o in page:
        n = float(o.get("filled_qty") or 0)
        if n and o["symbol"] in OURS:
            o["filled_at"] = o.get("filled_at") or o.get("canceled_at") or o.get("updated_at") or o["submitted_at"]
            r = ratio(o["symbol"], stamp(o["filled_at"]).astimezone(bot.NY).date())
            if r != 1:
                o["filled_qty"], o["filled_avg_price"] = str(round(n * r, 6)), str(float(o["filled_avg_price"]) / r)
    return page


def payouts():
    """分红按除息日当时的每股算，拆股后也要换算。"""
    return [(day, symbol, rate / ratio(symbol, day)) for day, symbol, rate in old.payouts()]


# ---------- 行情 ----------
def snapshot(symbol):
    s = old.snapshot(symbol) or {}
    if not ((s.get("latestTrade") or {}).get("p") or 0) > 0:
        alert(f"{symbol} 没有最新价")
        raise RuntimeError(f"{symbol} 没有最新价")
    return s


def today_bars(open_, at):
    day = old.today_bars(open_, at)
    due = min(int((at - open_).total_seconds() // 60), 390)  # 已经走完几分钟
    behind, missing = due - 1 - max(day, default=-1), due - sum(m < due for m in day)
    limit("bars_behind_minutes", behind > value("bars_behind_minutes"), f"QQQ 行情晚了 {behind} 分钟")
    limit("bars_missing_minutes", missing > value("bars_missing_minutes"), f"QQQ 今天缺 {missing} 根分钟线")
    return day


def closes(at):
    got = old.closes(at)
    days = [d["date"] for d in call("GET", f"{BROKER}/calendar?start={at.date() - timedelta(days=10)}&end={at.date() - timedelta(days=1)}")]
    gap = sum(d > str(S["last_daily"]) for d in days if d < str(at.date()))
    limit("daily_bars_missing_days", gap > value("daily_bars_missing_days"), f"QQQ 日线只到 {S['last_daily']}，缺 {gap} 个交易日")
    return got


def full_size(money, size):
    """今天日内满仓几股，存下来：重启后用同一个数，不会因为重算差一两股又补一单。"""
    path, today = STATE / "full.json", str(now().date())
    if path.exists():
        try:
            saved = json.loads(path.read_text())
            if saved["date"] == today:
                return saved["full"]
        except (ValueError, KeyError):
            alert("full.json 坏了，重新算")
    bar = snapshot(TRADE).get("dailyBar") or {}
    if not bar.get("o") or str(stamp(bar["t"]).astimezone(bot.NY).date()) != today:
        raise RuntimeError(f"{TRADE} 还没有今天的开盘价，这次不动")
    full = old.full_size(money, size)
    path.with_suffix(".tmp").write_text(json.dumps({"date": today, "full": full}))
    path.with_suffix(".tmp").replace(path)
    return full


# ---------- 账 ----------
def held(symbol=TRADE):
    S["seen"][symbol] = n = old.held(symbol)  # 记下 v2 是照着几股算的，order() 要还原目标
    return n


def sane(money):
    if not 0 < money < 1e9:  # nan 也过不了
        alert(f"算出来的净值 {money} 不对")
        raise RuntimeError("净值不对，不下单")
    return money


def equity():
    return sane(old.equity())


def jump(money):
    """和上个交易日的净值比，变得离谱就报警。"""
    path = STATE / "equity.jsonl"
    before = [r for r in map(json.loads, path.read_text().splitlines()) if r["date"] < str(now().date())] if path.exists() else []
    if before:
        r = money / before[-1]["equity"] - 1
        limit("day_loss", r < -value("day_loss"), f"净值比 {before[-1]['date']} 少了 {-r:.1%}")
        limit("day_gain", r > value("day_gain"), f"净值比 {before[-1]['date']} 多了 {r:.1%}")


def margin(book, price, assets=None):
    """（初始, 维持）保证金占用多少美元。book：{代码: 股数，负数是空头}。assets：券商 /assets 的回答，比配置高就用券商的。"""
    first = keep = 0.0
    for s, n in book.items():
        if n:
            side = "long" if n > 0 else "short"
            r, worth = CFG["margin"][s][side], abs(n) * price[s]
            live = float(((assets or {}).get(s) or {}).get(f"margin_requirement_{side}") or 0) / 100
            first += worth * max(r["initial"], live)
            keep += max(worth * max(r["maintenance"], live), CFG["short_floor_per_share"] * -n)
    return first, keep


def sent():
    """本地账：今天发出去过的单号 → 最后的状态。"""
    path = STATE / "orders.jsonl"
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines()) if path.exists() else []
    return {r["id"]: r["state"] for r in rows if r["day"] == str(now().date())}


def note(cid, state, **more):
    append(STATE / "orders.jsonl", json.dumps({"day": str(now().date()), "t": now().isoformat(), "id": cid, "state": state, **more}, ensure_ascii=False))


def today_orders():
    """券商那边今天所有 ea- 开头的单。"""
    midnight = now().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    q = {"status": "all", "symbols": ",".join(OURS), "direction": "asc", "limit": 500, "after": f"{midnight:%Y-%m-%dT%H:%M:%SZ}"}
    return [o for o in call("GET", f"{BROKER}/orders?{urlencode(q)}") if o["client_order_id"].startswith("ea-")]


def strangers(orders):
    """今天有 ea- 的单，本地却没记过：另一个机器人（比如旧版）也在下单，或者本地记录丢了。"""
    known = sent()
    return [o["client_order_id"] for o in orders if o["client_order_id"] not in known]


def reconcile():
    """三方对账：券商持仓、按成交算的账本、本地发单记录。"""
    book, have = bot.ledger()[1], {s: old.held(s) for s in OURS}
    if have != book:
        alert(f"持仓对不上：券商 {have}，账本 {book}。可能有别的程序或人动过，或者拆股")
    orders = today_orders()
    if odd := strangers(orders):
        alert(f"有 {len(odd)} 张不是本机发的 ea- 单，另一个机器人在跑？{odd[:3]}")
    there = {o["client_order_id"] for o in orders}
    if lost := [i for i, state in sent().items() if state == "收到" and i not in there]:
        alert(f"本地记着券商收到了，券商那边却没有：{lost}")


# ---------- 下单 ----------
def market():
    """（券商时钟, 本机快几秒）"""
    c = call("GET", f"{BROKER}/clock")
    return c, (now() - stamp(c["timestamp"])).total_seconds()


def skew(off):
    limit("clock_skew_seconds", abs(off) > value("clock_skew_seconds"), f"本机时间和券商差 {off:+.1f} 秒")


def account():
    a = call("GET", f"{BROKER}/account")
    if a.get("status", "ACTIVE") != "ACTIVE" or a.get("trading_blocked") or a.get("account_blocked"):
        alert(f"账户被限制交易：{a.get('status')}")
        raise RuntimeError("账户被限制交易")
    return a


def gate(symbol, have, want, orders):
    """新开仓、加仓前的检查。减仓不走这里。"""
    a = account()
    cash, book = bot.ledger()
    price = {s: bot.price_of(s) for s in OURS if book[s] or s == symbol}
    assets = {s: call("GET", f"{BROKER}/assets/{s}") for s in price}
    money = sane(cash + sum(n * price[s] for s, n in book.items() if n))
    jump(money)
    x = assets[symbol]
    limit("asset_status", not x.get("tradable") or x.get("status") != "active" or want < 0 and not (x.get("shortable") and x.get("easy_to_borrow")), f"{symbol} 现在不能{'做空' if want < 0 else '交易'}")
    s = snapshot(symbol)
    times = [stamp(s[k]["t"]) for k in ("latestTrade", "latestQuote") if (s.get(k) or {}).get("t")]
    age = (now() - max(times)).total_seconds() if times else 1e9
    limit("quote_age_seconds", age > value("quote_age_seconds")[symbol], f"{symbol} 已经 {age:.0f} 秒没有新成交和报价，可能停牌")
    cost = abs(want - have) * price[symbol] * (CFG["short_price_buffer"] if want < 0 else 1)
    limit("max_order_equity", cost > value("max_order_equity") * money, f"这一单 {cost:,.0f} 美元，是本金的 {cost / money:.2f} 倍")
    limit("max_orders_per_day", len(orders) >= value("max_orders_per_day"), f"今天已经下了 {len(orders)} 单")
    after = book | {symbol: want}
    risk = sum(abs(n) * price[k] * (bot.TIMES if k == TRADE else 1) for k, n in after.items() if n and k != bot.BILLS) / money
    limit("max_exposure", risk > value("max_exposure"), f"下完这单等于 {risk:.2f} 倍 QQQ")
    price[symbol] *= CFG["short_price_buffer"] if want < 0 else 1
    use = max(margin(after, price, assets)) / money
    limit("margin_use", use > value("margin_use"), f"下完这单保证金占本金 {use:.0%}")
    need, have_power = margin({symbol: want - have}, price, assets)[0], float(a["buying_power"]) / float(a["multiplier"])
    limit("buying_power", need > value("buying_power") * have_power, f"这一单要 {need:,.0f} 美元保证金，券商只剩 {have_power:,.0f}")


def cancel(symbols):
    """撤掉自己挂着的单，并等券商确认真的没了。"""
    def live():
        return [o for o in call("GET", f"{BROKER}/orders?{urlencode({'status': 'open', 'symbols': ','.join(symbols), 'limit': 500})}") if o["client_order_id"].startswith("ea-")]
    for o in live():
        say(f"撤单 {o['client_order_id']}")
        try:
            call("DELETE", f"{BROKER}/orders/{quote(o['id'])}")
        except NETWORK:
            pass  # 多半是刚好成交了；成没成下面再查
    for _ in range(10):
        if not live():
            return
        nap(1)
    alert(f"{symbols} 的单 10 秒还没确认撤掉")
    raise RuntimeError("撤单没确认，先不下新单")


def order(symbol, qty):
    """顶替 v2 的 order。同一天、同一时刻、同一代码、同一目标只会有一张活着的单。"""
    want = S["seen"][symbol] + qty
    mins = (now() - now().replace(hour=9, minute=30, second=0, microsecond=0)).total_seconds() // 60
    slot = max((m for m in STEPS if m <= mins), default=0)
    base = f"ea-{now():%Y%m%d}-{(570 + slot) // 60:02d}{(570 + slot) % 60:02d}-{symbol}-{'S' if want < 0 else 'L'}{abs(want)}"
    orders = today_orders()
    mine = [o for o in orders if o["symbol"] == symbol]
    live = [o["client_order_id"] for o in mine if o["status"] not in DONE]
    if any(re.fullmatch(re.escape(base) + r"(-r\d+)?", i) for i in live):
        return say(f"{base} 已经在券商那边，不再下")
    if live:
        cancel([symbol])
        orders = today_orders()
    for _ in range(10):  # 成交和持仓两边对上才下单，防止持仓更新慢、照旧数字又下一遍
        have, booked = old.held(symbol), bot.ledger()[1][symbol]
        if have == booked:
            break
        nap(1)
    qty = want - have
    less = abs(want) < abs(have) and want * have >= 0
    if have != booked:
        alert(f"{symbol} 券商有 {have} 股，账本是 {booked} 股")
        if not less or have * booked <= 0:
            raise RuntimeError("持仓对不上，不下单")
        qty = max(-abs(booked), min(abs(booked), qty))  # 只平自己买的那部分
    if not qty:
        return
    if STOP.exists() and not (less and symbol == TRADE):
        raise RuntimeError("紧急停机中，只许平日内")
    clock, off = market()
    if not clock["is_open"]:
        raise RuntimeError("券商说现在没开市，不下单（不然会排队到下次开盘才成交）")
    if not less:
        skew(off)
        if odd := strangers(orders):
            alert(f"今天有不是本机发的 ea- 单 {odd[:3]}")
            raise RuntimeError("可能有另一个机器人在跑，不开新仓")
        gate(symbol, have, want, orders)
    used, n, cid = {o["client_order_id"] for o in orders}, 1, base
    while cid in used:  # 前一张已经了结（撤了、拒了）仓位还没到，才用下一个编号
        n += 1
        cid = f"{base}-r{n}"
    body = {"symbol": symbol, "qty": str(abs(qty)), "side": "buy" if qty > 0 else "sell", "type": "market", "time_in_force": "day", "client_order_id": cid}
    note(cid, "发", **body)  # 先记账再发，断电也知道发过什么
    for wait in (2, 4, None):
        try:
            call("POST", f"{BROKER}/orders", body)
            return note(cid, "收到")
        except NETWORK as e:
            if code(e) == 422 and "unique" in str(e):
                return note(cid, "收到")
            if 400 <= code(e) < 500 and code(e) != 429:
                note(cid, "拒单")
                alert(f"{cid} 被拒：{e}")
                raise
            nap(wait or 0)
            if any(o["client_order_id"] == cid for o in today_orders()):
                return note(cid, "收到")  # 回话丢了，单其实到了
    alert(f"{cid} 发了 3 次券商都没收到")
    raise RuntimeError("下单没成")


def settle(want, symbol=TRADE):
    """等仓位变成 want；30 秒不到就撤单，确认撤掉后再看一次。"""
    for _ in range(30):
        if held(symbol) == want:  # 用会更新 S["seen"] 的 held：多翻空时下一单要从 0 算起
            return
        nap(1)
    cancel([symbol])
    got = held(symbol)
    if got != want:
        alert(f"{symbol} 30 秒只到 {got} 股，要 {want} 股（部分成交、停牌或没成交），剩下的已撤")
        raise RuntimeError(f"还没成交到 {want} 股")


for _name, _new in {"call": call, "held": held, "snapshot": snapshot, "full_size": full_size, "payouts": payouts, "today_bars": today_bars, "closes": closes, "equity": equity, "order": order, "settle": settle, "print": say, "time": SimpleNamespace(sleep=nap)}.items():
    setattr(bot, _name, _new)


# ---------- 开工和收工 ----------
def close_out():
    """不管怎么结束，挂着的单撤掉，日内仓不留过夜。"""
    S["stopping"] = True  # 已经在平仓了，别再被 STOP 打断
    try:
        cancel(OURS)
    except NETWORK as e:
        alert(f"收尾撤单出错：{e}")
    if not old.held():
        return
    clock, _ = market()
    opens = stamp(clock["next_open"]).astimezone(bot.NY)
    if not clock["is_open"] and opens.date() == now().date():  # 半天市的早上：昨天漏平的等开盘平
        nap((opens - now()).total_seconds() + 5)
        clock, _ = market()
    if clock["is_open"]:
        bot.flat()
    if n := old.held():
        alert(f"！！{TRADE} 还有 {n} 股没平，要人工去 Alpaca 平（不处理的话，下次开盘 v3 会先平）")


def main(look):
    if look:
        S["stopping"] = True  # 只看不下单，有 STOP 文件也照看
        bot.main(True)
        return 0
    if CFG["confirmed"] is not True:
        print("risk_config.json 还没有确认（confirmed 不是 true），不开工")
        return 1
    if BROKER != "https://paper-api.alpaca.markets/v2":
        print("不是模拟盘地址，不开工")
        return 1
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 程序一死系统自动放锁，不会留下死锁
        except OSError:
            alert("已经有一个 v3 在跑，这个退出")
            return 2
        try:
            if STOP.exists():
                raise Stop
            account()
            skew(market()[1])
            cancel(OURS)  # 上次断在半路的单先撤干净，再按实际仓位重新判断
            reconcile()
            bot.main(False)
        except Stop:
            alert("看到 STOP 文件：撤单、平日内、停止。波段 QQQM 和短债 SGOV 原样留着")
        except SystemExit as e:
            say(e.code)
            if "不开市" not in str(e.code):
                alert(f"提前结束：{e.code}")
        except Exception as e:
            alert(f"程序停了：{type(e).__name__} {e}")
        try:
            close_out()
        except (Exception, SystemExit) as e:
            alert(f"收尾平仓出错：{e}")
        try:
            reconcile()
            money = equity()
            append(STATE / "equity.jsonl", json.dumps({"date": str(now().date()), "equity": money}))
            jump(money)
        except Exception as e:
            alert(f"收尾对账出错：{e}")
        return 1 if S["alerts"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] == ["look"]))
