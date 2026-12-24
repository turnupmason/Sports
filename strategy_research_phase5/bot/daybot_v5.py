"""两套策略一起跑的自动交易，在 Alpaca 模拟盘。只用 Python 自带的库，Mac 上能直接跑。
【日内】看 QQQ 的行情，买卖三倍基金 TQQQ（同样的仓位只占三分之一的钱）。规则和 day.py 的“噪音区突破 30分”一样：价格高出噪音区和均价线就做多，低于就做空，否则空仓；15:59 全平。
仓位分六份，10:00 起每 5 分钟轮到一份，每份半小时看一次：只押半点整成绩会带运气（luck.py）。
仓位让一天波动约 2%，最多 2 倍本金。该拿的和手里的差不到满仓四成就不动（A2），要空仓时照平。
【波段 QQQM】规则和 chart.py 的“过线四条平均”一样：RSI2 超跌、连跌 3 天、MACD 上零轴、站上 50 日线，四条全中拿满 1.5 倍本金，能过夜。15:51 定好该拿多少，15:59 平完日内再调，免得两套仓位叠在一起保证金不够。
【闲钱】剩下的钱买短期国债基金 SGOV 收利息；每月最后 5 个交易日换成 7–10 年国债基金 IEF，月末那天换回。跟波段一起调。
【备胎】TQQQ 那天借不到券（券商标着不好借，或者做空单被拒），当天要做空时改买反向基金 SQQQ，同样大小的钱。
账户里别的不碰。
【保险单】手里有日内仓，就在券商那边挂一张等量的收盘竞价平仓单；程序死在半路，券商 16:00 也会替它平掉，不带着杠杆过夜。每次动手前先撤，15:45 撤掉不再挂（15:50 以后券商不收也不好撤）。
【漏平】15:59 没平掉、或者中途死机过了收盘才重开，就在盘后用限价单接着平，试到 19:55。
【账】从 START 美元起，只按自己下的单（编号 ea- 开头）算盈亏，再扣模拟盘不收的借款利息和卖出规费，加上模拟盘不发的分红。两套合计最多 DAY_CAP 倍本金（券商给 4 倍也不用满，回撤小得多）。
python3 daybot.py         跑完今天（中途断了重开就行，仓位以账户里的为准）
python3 daybot.py look    只看现在的判断，不下单"""
import fcntl
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

BROKER = "https://paper-api.alpaca.markets/v2"  # 只有模拟盘。上真钱是另一个地址，要先由用户决定
DATA = "https://data.alpaca.markets/v2/stocks/bars"
PAYOUT = "https://data.alpaca.markets/v1/corporate-actions"
KEYS = Path(__file__).parent / "cache" / "alpaca.curl"
SYMBOL, LOOK, RISK, CAP = "QQQ", 14, 0.02, 2.0
TRADE, TIMES = "TQQQ", 3  # 日内实际买卖的基金和它的倍数
INVERSE = "SQQQ"  # 借不到券时做空的替身
SWING, SWING_CAP = "QQQM", 1.5
BASE, DAY_CAP = 0.0, 1.9  # QQQM 里一直拿着不卖的占本金几成（波段四条只管剩下的）；白天合计最多几倍。这两个数要用户点头才改
KEEP = 0.4  # 日内差不到满仓几成就不动
BILLS, BONDS = "SGOV", "IEF"
OURS = (SYMBOL, TRADE, INVERSE, SWING, BILLS, BONDS)  # QQQ 是 2026-12-23 那天用过的，账里要算
START, SINCE = 10_000, "2026-12-23"  # 模拟真钱账户的本金和起算日
LOAN, SELL_FEE = 0.0675, 3e-5  # Alpaca 普通账户借款年利率；卖出规费往多里算
NY = ZoneInfo("America/New_York")


def call(method, url, body=None):
    """查询类失败自动再试两次；下单不自动重发，免得下成两单，下次按账户实际仓位补。"""
    for wait in (2, 4) if method == "GET" else ():
        try:
            return send(method, url, body)
        except (RuntimeError, subprocess.CalledProcessError):
            time.sleep(wait)
    return send(method, url, body)


def send(method, url, body=None):
    cmd = ["curl", "-sS", "-m", "40", "-X", method, "-w", "\n%{http_code}", url]
    if KEYS.exists():
        cmd += ["-K", str(KEYS)]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(body)]
    text, code = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.rsplit("\n", 1)
    if not code.startswith("2"):
        raise RuntimeError(f"{method} {url.split('?')[0]} 返回 {code}：{text[:300]}")
    return json.loads(text) if text else None


def bars(start, end, feed):
    """{日期: {第几分钟: (开, 高, 低, 收, 量)}}，只要 9:30–16:00。"""
    out, token = {}, None
    while True:
        q = {"symbols": SYMBOL, "timeframe": "1Min", "start": start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "end": end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "adjustment": "split", "limit": 10000, "feed": feed}
        page = call("GET", f"{DATA}?{urlencode(q | ({'page_token': token} if token else {}))}")
        for b in (page["bars"] or {}).get(SYMBOL, []):
            t = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY)
            m = t.hour * 60 + t.minute - 570
            if 0 <= m < 390:
                out.setdefault(t.date(), {})[m] = (b["o"], b["h"], b["l"], b["c"], b["v"])
        token = page.get("next_page_token")
        if not token:
            return out


def close_at(day, m):
    """第 m 分钟的收盘价，那分钟没成交就用之前最近的。"""
    return next(day[i][3] for i in range(m, -1, -1) if i in day)


def decide(today, past, m):
    """第 m 分钟收盘时的方向：1 多、-1 空、0 空仓。past：以前的完整交易日，旧的在前。"""
    first, now = today[0][0], close_at(today, m)
    noise = statistics.fmean(abs(close_at(d, m) / d[0][0] - 1) for d in past[-LOOK:])
    before = close_at(past[-1], 389)
    seen = [today[i] for i in sorted(today) if i <= m]
    volume = sum(b[4] for b in seen)
    vwap = sum((b[1] + b[2] + b[3]) / 3 * b[4] for b in seen) / volume
    if now > max(max(first, before) * (1 + noise), vwap):
        return 1
    return -1 if now < min(min(first, before) * (1 - noise), vwap) else 0


def leverage(past):
    last = [close_at(d, 389) for d in past[-LOOK - 1:]]
    return min(RISK / statistics.stdev(b / a - 1 for a, b in zip(last, last[1:])), CAP)


def vote(c):
    """波段仓位占本金几成：四条规则里几条看多。c：每天收盘价，最后一个是现在的价。"""
    fast = slow = c[0]
    up = down = 0.0
    dip = drop = False
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        fast, slow = fast + (c[i] - fast) * 2 / 13, slow + (c[i] - slow) * 2 / 27
        up, down = (up + max(d, 0)) / 2, (down + max(-d, 0)) / 2
        if i < 5:
            continue
        dip = 100 * up < 10 * (up + down) or (dip and c[i] <= statistics.fmean(c[i - 4:i + 1]))
        drop = c[i] < c[i - 1] < c[i - 2] < c[i - 3] or (drop and d <= 0)
    return (dip + drop + (fast > slow) + (c[-1] > statistics.fmean(c[-50:]))) / 4


def closes(now):
    """QQQ 过去三年每天的收盘价，不含今天。"""
    q = {"symbols": SYMBOL, "timeframe": "1Day", "start": str(now.date() - timedelta(days=1100)), "end": str(now.date() - timedelta(days=1)), "adjustment": "split", "limit": 10000, "feed": "sip"}
    out, token = [], None
    while True:
        page = call("GET", f"{DATA}?{urlencode(q | ({'page_token': token} if token else {}))}")
        out += [b["c"] for b in page["bars"][SYMBOL]]
        token = page.get("next_page_token")
        if not token:
            return out


def snapshot(symbol):
    return call("GET", f"{DATA.removesuffix('bars')}{symbol}/snapshot?feed=iex")


def price_of(symbol):
    return snapshot(symbol)["latestTrade"]["p"]


def full_size(money, size):
    """今天日内满仓几股 {代码: 股数}：按今天开盘价定，免得跟着价格零碎买卖。有 INVERSE 就表示今天做空改买它。"""
    risk = min(min(money * size, max(cap() * money - worth(SWING), 0)) / TIMES, room(money, TRADE))
    full = {TRADE: risk / snapshot(TRADE)["dailyBar"]["o"]}
    asset = call("GET", f"{BROKER}/assets/{TRADE}")
    return full if asset["shortable"] and asset["easy_to_borrow"] and not held(INVERSE) else swap(full)


def swap(full):
    """做空改买 INVERSE：同样大小的钱。"""
    o = {s: snapshot(s)["dailyBar"]["o"] for s in (TRADE, INVERSE)}
    print(f"{datetime.now(NY):%H:%M:%S} {TRADE} 借不到券，今天做空改买 {INVERSE}", flush=True)
    return full | {INVERSE: full[TRADE] * o[TRADE] / o[INVERSE]}


def payouts():
    """[(除息日, 代码, 每股分红, 一股变几股)]：分红那行最后是 1，拆股那行分红是 0。"""
    q = {"symbols": f"{SWING},{BILLS},{BONDS}", "types": "cash_dividend,forward_split,reverse_split", "start": SINCE, "end": str(datetime.now(NY).date()), "limit": 1000}
    found = call("GET", f"{PAYOUT}?{urlencode(q)}")["corporate_actions"]
    when = lambda d: datetime.fromisoformat(d["ex_date"]).date()
    return [(when(d), d["symbol"], d["rate"], 1) for d in found.get("cash_dividends", [])] + [(when(d), d["symbol"], 0, d["new_rate"] / d["old_rate"]) for k in ("forward_splits", "reverse_splits") for d in found.get(k, [])]


def ledger():
    """自己这本账：现金（借钱就是负的）和各有几股。每过一夜按欠款扣一天利息；除息日开盘前拿着的算分红。"""
    cash, have, after, day = float(START), dict.fromkeys(OURS, 0), f"{SINCE}T00:00:00Z", None
    fills = []
    while True:
        page = call("GET", f"{BROKER}/orders?{urlencode({'status': 'all', 'symbols': ','.join(OURS), 'direction': 'asc', 'limit': 500, 'after': after})}")
        fills += [o for o in page if o["client_order_id"].startswith("ea-") and float(o["filled_qty"])]
        if len(page) < 500:
            break
        after = page[-1]["submitted_at"]
    events = [(datetime.fromisoformat(o["filled_at"][:19] + "+00:00").astimezone(NY).date(), 1, o["symbol"], int(float(o["filled_qty"])) * (1 if o["side"] == "buy" else -1), float(o["filled_avg_price"])) for o in fills]
    events += [(date, 0, symbol, times, rate) for date, symbol, rate, times in payouts()]  # 0 排在当天买卖前面
    for date, trade, symbol, qty, price in sorted(events) + [(datetime.now(NY).date(), 1, SYMBOL, 0, 0.0)]:
        cash += min(cash, 0) * LOAN / 360 * (date - (day or date)).days
        cash += -qty * price - max(-qty, 0) * price * SELL_FEE if trade else have[symbol] * price
        have[symbol] = have[symbol] + qty if trade else int(have[symbol] * qty + 1e-6)  # 拆股后按新股数算，零头不计
        day = date
    return cash, have


def equity():
    cash, have = ledger()
    return cash + sum(n * price_of(s) for s, n in have.items() if n)


def order(symbol, qty, limit=None, tif="day"):
    """limit：盘后才用，盘后只收限价单。tif="cls"：只在收盘竞价成交。"""
    kind = {"type": "limit", "limit_price": f"{limit:.2f}", "extended_hours": True} if limit else {"type": "market"}
    call("POST", f"{BROKER}/orders", {"symbol": symbol, "qty": str(abs(qty)), "side": "buy" if qty > 0 else "sell", "time_in_force": tif, "client_order_id": f"ea-{symbol}-{time.time_ns()}"} | kind)


def most():
    """两套合计最多几倍：2 倍，券商给得少就按券商的，留 5% 余地。"""
    return min(float(call("GET", f"{BROKER}/account")["multiplier"]), 2) * 0.95


def cap():
    """白天波段加日内合计最多几倍（风险上限）；占多少额度另由 room 管。"""
    return most() * DAY_CAP / 1.9


def hold(c):
    """波段那只该拿几倍：底仓一直拿，四条规则管剩下的。"""
    return BASE + (1 - BASE) * vote(c) * SWING_CAP


def worth(symbol):
    n = held(symbol)
    return abs(n) * price_of(symbol) if n else 0


def room(money, symbol):
    """还能买多少美元的 symbol。TQQQ 做空要全额保证金，别的一半，所以它一块算两块。"""
    day = (TRADE, INVERSE)
    used = sum(worth(s) * (2 if s in day else 1) for s in (*day, SWING, BILLS, BONDS) if s != symbol and not (s in day and symbol in day))
    return max(most() * money - used, 0) / (2 if symbol == TRADE else 1)


def bond_night(day, trading):
    """今天收盘后本月还剩 1 到 5 个交易日，闲钱就放 BONDS。trading：交易日（含半日市），要包括本月余下的。"""
    return 1 <= sum(d > day and d[:7] == day[:7] for d in trading) <= 5


def rebalance(share, size, money, bond):
    """波段调到本金的 share 倍（差不到一成不动），剩下的闲钱买短债，bond 时买国债（差不到半成不动），给明天的日内（size 倍）留够保证金。先卖后买。"""
    park, out = (BONDS, BILLS) if bond else (BILLS, BONDS)
    price, now = {s: price_of(s) for s in (SWING, park, out)}, {s: held(s) for s in (SWING, park, out)}
    want = {SWING: int(money * min(share, cap()) / price[SWING])}
    if abs(want[SWING] - now[SWING]) * price[SWING] <= 0.1 * money:
        want[SWING] = now[SWING]
    share = want[SWING] * price[SWING] / money
    spare = max(min(0.98 - share, most() - share - 2 * min(size, max(cap() - share, 0)) / TIMES), 0)
    want[park] = int(money * spare / price[park])
    if want[park] and abs(want[park] - now[park]) * price[park] <= 0.05 * money:
        want[park] = now[park]
    want[out], old = 0, now[out] * price[out]  # 换品种那天，波段的额度按旧的还占着算，和回测、影子账一致
    for s in sorted(want, key=lambda s: want[s] - now[s]):
        gap = want[s] - now[s]
        if gap > 0:
            gap = min(gap, max(int((room(money, s) - (old if s == SWING else 0)) / price[s]) - now[s], 0))
        if gap:
            order(s, gap)
            settle(now[s] + gap, s)
            print(f"{datetime.now(NY):%H:%M:%S} {({SWING: '波段', BILLS: '短债', BONDS: '国债'}[s])}调到 {now[s] + gap} 股", flush=True)


def held(symbol=TRADE):
    return next((int(float(p["qty"])) for p in call("GET", f"{BROKER}/positions") if p["symbol"] == symbol), 0)


def settle(want, symbol=TRADE):
    """等到仓位变成 want。等不到（比如熔断停牌）就把挂着的单撤掉，免得 5 分钟后再下一单、复牌时两单一起成交。"""
    for _ in range(30):
        if held(symbol) == want:
            return
        time.sleep(1)
    cancel(symbol)
    raise RuntimeError(f"30 秒还没成交到 {want} 股")


def mine(symbols):
    """自己还挂着没成交的单。"""
    return [o for o in call("GET", f"{BROKER}/orders?status=open&symbols={symbols}") if o["client_order_id"].startswith("ea-")]


def cancel(symbols):
    for o in mine(symbols):
        call("DELETE", f"{BROKER}/orders/{o['id']}")


def guard(on):
    """保险单和手里的日内仓对齐；on=False 只撤。撤不掉就报错，这次不动手，免得和它重复平。"""
    for s in (TRADE, INVERSE):
        want = -held(s) if on else 0
        if [(o["time_in_force"], o["side"], int(float(o["qty"]))) for o in mine(s)] == [("cls", "buy" if want > 0 else "sell", abs(want))]:
            continue
        cancel(s)
        for _ in range(10):
            if not mine(s):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"{s} 的挂单撤不掉")
        if want:
            order(s, want, tif="cls")


def target(today, past, m):
    """六份的平均方向，-1 到 1。每次都从今天的行情重算，中途重启也一样。"""
    return sum(decide(today, past, i) for i in range(m, m - 30, -5) if i >= 29) / 6


def move(want, symbol=TRADE):
    """调到 want 股，负数是做空。多空要先过零。"""
    now = held(symbol)
    if now == want:
        return
    if now * want < 0:
        order(symbol, -now)
        settle(0, symbol)
        now = 0
    order(symbol, want - now)
    settle(want, symbol)
    print(f"{datetime.now(NY):%H:%M:%S} {symbol} 调到 {want} 股", flush=True)


def follow(full, way):
    """日内调到满仓 full 的 way 倍；差不到 KEEP 成满仓就不动，要空仓时照平。做空单被拒就当场换成 INVERSE。"""
    use = INVERSE if way < 0 and INVERSE in full else TRADE
    want = round(full[use] * way) * (-1 if use == INVERSE else 1)
    now = {s: held(s) for s in full}
    if want:
        part = lambda s, n: n / full[s] * (-1 if s == INVERSE else 1)
        if abs(part(use, want) - sum(part(s, n) for s, n in now.items())) < KEEP - 1e-9 / full[use]:
            return
    guard(False)
    for s in full:
        if s != use and now[s]:
            move(0, s)
    try:
        move(want, use)
    except RuntimeError as e:
        if want >= 0 or "返回 4" not in str(e) or held() < 0:
            raise
        full |= swap(full)
        follow(full, way)


def flat():
    """日内仓位必须平掉，失败就每 5 秒再来，最多试 10 次。返回平干净了没有。"""
    for _ in range(10):
        try:
            guard(False)
            move(0)
            move(0, INVERSE)
            return True
        except Exception as e:
            print(f"{datetime.now(NY):%H:%M:%S} 平仓出错：{e}", flush=True)
            time.sleep(5)
    return False


def late_flat():
    """收盘了日内仓还在：先等收盘竞价走完（保险单可能正在成交），再用盘后限价单接着平，一次比一次多让 0.5%，最多让 5%，试到 19:55。"""
    give, now = 0, datetime.now(NY)
    time.sleep(max((now.replace(hour=16, minute=1, second=0) - now).total_seconds(), 0))
    while (now := datetime.now(NY)).hour * 60 + now.minute < 1195:
        try:
            cancel(f"{TRADE},{INVERSE}")
            left = {s: n for s in (TRADE, INVERSE) if (n := held(s))}
            if not left:
                return print(f"{now:%H:%M:%S} 盘后平干净了", flush=True)
            give = min(give + 0.005, 0.05)
            for s, n in left.items():
                print(f"{now:%H:%M:%S} ！！{s} 收盘后还有 {n} 股，盘后让价 {give:.1%} 接着平", flush=True)
                order(s, -n, price_of(s) * (1 - give if n > 0 else 1 + give))
                settle(0, s)
        except Exception as e:
            print(f"{now:%H:%M:%S} 盘后平仓出错：{e}", flush=True)
            time.sleep(20)
    sys.exit("！！日内仓盘后也没平掉，要人工去 Alpaca 平")


def today_bars(open_, now):
    """免费行情：15 分钟以前用全市场的，最近 15 分钟只有 IEX 交易所的。"""
    old = now - timedelta(minutes=16)
    day = bars(open_, now, "iex").get(open_.date(), {})
    return day | (bars(open_, old, "sip").get(open_.date(), {}) if old > open_ else {})


def main(look):
    now = datetime.now(NY)
    if not look:  # 不许两个一起跑；锁跟着程序走，死了自动松开
        global lock
        lock = open(KEYS.parent / "daybot.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("已经有一个在跑，这个不开")
    open_, days = now.replace(hour=9, minute=30, second=0, microsecond=0), {}
    for d in call("GET", f"{BROKER}/calendar?start={now.date() - timedelta(days=40)}&end={now.date() + timedelta(days=31)}"):
        days[d["date"]] = d["close"]
    if days.get(str(now.date())) != "16:00":
        sys.exit("今天不开市或提前收市，不做")
    history = bars(open_ - timedelta(days=40), open_ - timedelta(hours=9), "sip")
    past = [history[k] for k in sorted(history) if days.get(str(k)) == "16:00" and len(history[k]) > 380]
    if len(past) < LOOK + 1:
        sys.exit("历史行情不够，不做")
    size = leverage(past)
    print(f"{now:%m-%d %H:%M} 今天仓位 {size:.2f} 倍", flush=True)
    if look:
        day = today_bars(open_, now) if now > open_ else {}
        m = min(int((now - open_).total_seconds() // 60) - 1, 389)
        if m < 0 or 0 not in day:
            return print(f"还没开盘。昨天收盘时波段该拿 {hold(closes(now)):.0%}，现在 {held(SWING)} 股")
        m -= (m - 29) % 5
        return print(f"日内判断 {target(day, past, m):.2f}，持仓 {held()} 股 {TRADE}、{held(INVERSE)} 股 {INVERSE}；波段该拿 {hold(closes(now) + [close_at(day, m)]):.0%}，现在 {held(SWING)} 股")
    try:
        cancel(",".join(OURS))  # 上次死掉时可能还挂着单
    except Exception as e:
        print(f"{now:%H:%M:%S} 旧单没撤掉：{e}", flush=True)
    if now < open_ + timedelta(minutes=29) and (held() or held(INVERSE)):  # 日内的不该过夜，有就是昨天漏平的
        time.sleep(max((open_ + timedelta(seconds=5) - now).total_seconds(), 0))
        flat()
    share, full, bond = None, None, bond_night(str(now.date()), days)
    for m in sorted([*range(29, 385, 5), 380, 388]):  # 第 m 分钟走完就看；380 定波段该拿多少；388 走完是 15:59，日内的全平，再调波段和闲钱
        at = open_ + timedelta(minutes=m + 1, seconds=3)
        wait = (at - datetime.now(NY)).total_seconds()
        if wait < -60:
            continue
        time.sleep(max(wait, 0))
        if m == 388:
            if flat() and share is not None:  # 日内没平干净，或 15:51 那次没做成，波段今天就不动
                try:
                    rebalance(share, size_next, equity(), bond)
                except Exception as e:
                    print(f"{datetime.now(NY):%H:%M:%S} 波段没调成：{e}", flush=True)
            continue
        try:
            day = today_bars(open_, datetime.now(NY))
            if 0 not in day or max(day) < m - 5:
                raise RuntimeError(f"行情只到第 {max(day, default=None)} 分钟，太旧，这次不动")
            if m == 380:
                size_next = leverage([*past, day])
                share = hold(closes(now) + [close_at(day, m)])
                print(f"{at:%H:%M} 波段该拿 {share:.0%}", flush=True)
                continue
            if full is None:  # 今天满仓几股，一天只定一次，免得跟着价格零碎买卖
                full = full_size(equity(), size)
            way = target(day, past, m)
            print(f"{at:%H:%M} 价 {close_at(day, m)} 判断 {way:.2f}", flush=True)
            follow(full, way)
        except Exception as e:  # 这次没做成，5 分钟后按账户实际仓位再来
            print(f"{datetime.now(NY):%H:%M:%S} 出错：{e}", flush=True)
        try:
            guard(m < 374)  # 374 是 15:45 那次
        except Exception as e:
            print(f"{datetime.now(NY):%H:%M:%S} 保险单没弄好：{e}", flush=True)
    late_flat() if held() or held(INVERSE) else None
    have = {k: held(k) for k in OURS}
    print(f"收工，这本账 {equity():,.0f} 美元（起始 {START:,}），{have}{'' if have == ledger()[1] else '，！！和账本对不上，有别的程序或人动过'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] == ["look"])
