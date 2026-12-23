"""QQQ 日内自动交易，在 Alpaca 模拟盘跑。规则和 day.py 的“噪音区突破 30分”一样，只用 Python 自带的库，Mac 上能直接跑。
10:00 到 15:30 每半小时看一次：价格高出噪音区和均价线就做多，低于就做空，否则空仓；15:59 全平。
仓位让一天波动约 2%，最多 2 倍本金。只动 QQQ，账户里别的不碰。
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
NY = ZoneInfo("America/New_York")


def call(method, url, body=None):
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


def held():
    return next((int(float(p["qty"])) for p in call("GET", f"{BROKER}/positions") if p["symbol"] == SYMBOL), 0)


def settle(want):
    """等到仓位变成 want。"""
    for _ in range(30):
        if held() == want:
            return
        time.sleep(1)
    raise RuntimeError(f"30 秒还没成交到 {want} 股")


def move(way, shares):
    now = held()
    if (now > 0) - (now < 0) == way:
        return
    if now:
        call("DELETE", f"{BROKER}/positions/{SYMBOL}")
        settle(0)
    if way:
        call("POST", f"{BROKER}/orders", {"symbol": SYMBOL, "qty": str(shares), "side": "buy" if way > 0 else "sell", "type": "market", "time_in_force": "day"})
        settle(way * shares)
    print(f"{datetime.now(NY):%H:%M:%S} {'做多' if way > 0 else '做空' if way < 0 else '平仓'} {shares if way else ''}", flush=True)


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
        day = today_bars(open_, now)
        m = min(int((now - open_).total_seconds() // 60) - 1, 389)
        return print("还没开盘" if m < 0 or 0 not in day else f"现在的判断：{decide(day, past, m)}，持仓 {held()} 股")
    for m in list(range(29, 360, 30)) + [388]:  # 第 m 分钟走完就看；388 走完是 15:59，全平
        at = open_ + timedelta(minutes=m + 1, seconds=3)
        wait = (at - datetime.now(NY)).total_seconds()
        if wait < -60:
            continue
        time.sleep(max(wait, 0))
        try:
            if m == 388:
                move(0, 0)
                continue
            day = today_bars(open_, datetime.now(NY))
            way = decide(day, past, m)
            print(f"{at:%H:%M} 价 {close_at(day, m)} 判断 {way}", flush=True)
            equity = float(call("GET", f"{BROKER}/account")["equity"])
            move(way, int(equity * size / close_at(day, m)))
        except Exception as e:  # 这次没做成，下个半点再来；15:59 的平仓不能漏
            print(f"{datetime.now(NY):%H:%M:%S} 出错：{e}", flush=True)
            if m == 388:
                time.sleep(5)
                move(0, 0)
    print(f"收工，账户 {float(call('GET', f'{BROKER}/account')['equity']):,.0f} 美元，QQQ 剩 {held()} 股", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] == ["look"])
