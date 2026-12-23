"""两套策略一起跑的自动交易，在 Alpaca 模拟盘。只用 Python 自带的库，Mac 上能直接跑。
【日内 QQQ】规则和 day.py 的“噪音区突破 30分”一样：价格高出噪音区和均价线就做多，低于就做空，否则空仓；15:59 全平。
仓位分六份，10:00 起每 5 分钟轮到一份，每份半小时看一次：只押半点整成绩会带运气（luck.py）。
仓位让一天波动约 2%，最多 2 倍本金。
【波段 QQQM】规则和 chart.py 的“过线四条平均”一样：RSI2 超跌、连跌 3 天、MACD 上零轴、站上 50 日线，四条全中拿满 1.5 倍本金，15:51 调一次，能过夜。
两套用同一个指数的两只基金，账不会混。账户里别的不碰。
【账】从 START 美元起，只按自己下的单（编号 ea- 开头）算盈亏，再扣模拟盘不收的借款利息和卖出规费。两套合计最多 1.9 倍本金（券商给 4 倍也不用满，回撤小得多）。
python3 daybot.py         跑完今天（中途断了重开就行，仓位以账户里的为准）
python3 daybot.py look    只看现在的判断，不下单"""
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
KEYS = Path(__file__).parent / "cache" / "alpaca.curl"
SYMBOL, LOOK, RISK, CAP = "QQQ", 14, 0.02, 2.0
SWING, SWING_CAP = "QQQM", 1.5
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


def price_of(symbol):
    return call("GET", f"{DATA.removesuffix('bars')}{symbol}/snapshot?feed=iex")["latestTrade"]["p"]


def ledger():
    """自己这本账：现金（借钱就是负的）和各有几股。每过一夜按欠款扣一天利息。"""
    cash, have, after, day = float(START), {SYMBOL: 0, SWING: 0}, f"{SINCE}T00:00:00Z", None
    fills = []
    while True:
        page = call("GET", f"{BROKER}/orders?{urlencode({'status': 'all', 'symbols': f'{SYMBOL},{SWING}', 'direction': 'asc', 'limit': 500, 'after': after})}")
        fills += [o for o in page if o["client_order_id"].startswith("ea-") and float(o["filled_qty"])]
        if len(page) < 500:
            break
        after = page[-1]["submitted_at"]
    fills = sorted((datetime.fromisoformat(o["filled_at"][:19] + "+00:00").astimezone(NY).date(), o["symbol"], int(float(o["filled_qty"])) * (1 if o["side"] == "buy" else -1), float(o["filled_avg_price"])) for o in fills)
    for date, symbol, qty, price in fills + [(datetime.now(NY).date(), SYMBOL, 0, 0.0)]:
        cash += min(cash, 0) * LOAN / 360 * (date - (day or date)).days
        cash -= qty * price + max(-qty, 0) * price * SELL_FEE
        have[symbol] += qty
        day = date
    return cash, have


def equity():
    cash, have = ledger()
    return cash + sum(n * price_of(s) for s, n in have.items() if n)


def order(symbol, qty):
    call("POST", f"{BROKER}/orders", {"symbol": symbol, "qty": str(abs(qty)), "side": "buy" if qty > 0 else "sell", "type": "market", "time_in_force": "day", "client_order_id": f"ea-{symbol}-{time.time_ns()}"})


def room(money, other):
    """除了 other 那只以外，还能买多少美元：最多 2 倍，券商给得少就按券商的，留 5% 余地。"""
    n = held(other)
    return max(min(float(call("GET", f"{BROKER}/account")["multiplier"]), 2) * 0.95 * money - (abs(n) * price_of(other) if n else 0), 0)


def rebalance(share, equity):
    """把 QQQM 调到本金的 share 倍；差不到一成就不动。"""
    price = price_of(SWING)
    share = min(share, room(equity, SYMBOL) / equity)
    gap = int(equity * share / price) - held(SWING)
    if abs(gap) * price > 0.1 * equity:
        want = held(SWING) + gap
        order(SWING, gap)
        settle(want, SWING)
        print(f"{datetime.now(NY):%H:%M:%S} 波段调到 {want} 股", flush=True)


def held(symbol=SYMBOL):
    return next((int(float(p["qty"])) for p in call("GET", f"{BROKER}/positions") if p["symbol"] == symbol), 0)


def settle(want, symbol=SYMBOL):
    """等到仓位变成 want。"""
    for _ in range(30):
        if held(symbol) == want:
            return
        time.sleep(1)
    raise RuntimeError(f"30 秒还没成交到 {want} 股")


def target(today, past, m):
    """六份的平均方向，-1 到 1。每次都从今天的行情重算，中途重启也一样。"""
    return sum(decide(today, past, i) for i in range(m, m - 30, -5) if i >= 29) / 6


def move(want):
    """QQQ 调到 want 股，负数是做空。多空要先过零。"""
    now = held()
    if now == want:
        return
    if now * want < 0:
        order(SYMBOL, -now)
        settle(0)
        now = 0
    order(SYMBOL, want - now)
    settle(want)
    print(f"{datetime.now(NY):%H:%M:%S} QQQ 调到 {want} 股", flush=True)


def flat():
    """日内仓位必须平掉，失败就每 5 秒再来，最多试到收盘。"""
    for left in range(9, -1, -1):
        try:
            return move(0)
        except Exception as e:
            print(f"{datetime.now(NY):%H:%M:%S} 平仓出错：{e}", flush=True)
            if not left:
                sys.exit("！！QQQ 没平掉，要人工去 Alpaca 平")
            time.sleep(5)


def today_bars(open_, now):
    """免费行情：15 分钟以前用全市场的，最近 15 分钟只有 IEX 交易所的。"""
    old = now - timedelta(minutes=16)
    day = bars(open_, now, "iex").get(open_.date(), {})
    return day | (bars(open_, old, "sip").get(open_.date(), {}) if old > open_ else {})


def main(look):
    now = datetime.now(NY)
    open_, days = now.replace(hour=9, minute=30, second=0, microsecond=0), {}
    for d in call("GET", f"{BROKER}/calendar?start={now.date() - timedelta(days=40)}&end={now.date()}"):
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
            return print(f"还没开盘。昨天收盘时波段该拿 {vote(closes(now)) * SWING_CAP:.0%}，现在 {held(SWING)} 股")
        m -= (m - 29) % 5
        return print(f"日内判断 {target(day, past, m):.2f}，持仓 {held()} 股；波段该拿 {vote(closes(now) + [close_at(day, m)]) * SWING_CAP:.0%}，现在 {held(SWING)} 股")
    if now < open_ + timedelta(minutes=29) and held():  # 日内的不该过夜，有就是昨天漏平的
        time.sleep(max((open_ + timedelta(seconds=5) - now).total_seconds(), 0))
        flat()
    share = full = None
    for m in sorted([*range(29, 385, 5), 380, 388]):  # 第 m 分钟走完就看；380 调波段；388 走完是 15:59，日内的全平
        at = open_ + timedelta(minutes=m + 1, seconds=3)
        wait = (at - datetime.now(NY)).total_seconds()
        if wait < -60:
            continue
        time.sleep(max(wait, 0))
        if m == 388:
            flat()
            if share is not None:  # 日内占着额度时波段可能没买够，平完再补
                try:
                    rebalance(share, equity())
                except Exception as e:
                    print(f"{datetime.now(NY):%H:%M:%S} 波段没调成：{e}", flush=True)
            continue
        try:
            day = today_bars(open_, datetime.now(NY))
            if 0 not in day or max(day) < m - 5:
                raise RuntimeError(f"行情只到第 {max(day, default=None)} 分钟，太旧，这次不动")
            if m == 380:
                share = vote(closes(now) + [close_at(day, m)]) * SWING_CAP
                print(f"{at:%H:%M} 波段该拿 {share:.0%}", flush=True)
                rebalance(share, equity())
                continue
            if full is None:  # 今天满仓几股，一天只定一次，免得跟着价格零碎买卖
                money = equity()
                full = min(money * size, room(money, SWING)) / day[0][0]
            way = target(day, past, m)
            print(f"{at:%H:%M} 价 {close_at(day, m)} 判断 {way:.2f}", flush=True)
            move(round(full * way))
        except Exception as e:  # 这次没做成，5 分钟后按账户实际仓位再来
            print(f"{datetime.now(NY):%H:%M:%S} 出错：{e}", flush=True)
    have = {k: held(k) for k in (SYMBOL, SWING)}
    print(f"收工，这本账 {equity():,.0f} 美元（起始 {START:,}），{have}{'' if have == ledger()[1] else '，！！和账本对不上，有别的程序或人动过'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] == ["look"])
