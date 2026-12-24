"""慢慢取 Dukascopy 纳指差价合约的分钟线（一天一个小文件，新的先取），只作自用研究，不进仓库。
对方说太快（429）就歇 10 分钟，歇满 30 次就停。可中断续跑。python3 duka.py USATECHIDXUSD 2012-01-01 2016-12-31"""
import sys, time, urllib.error, urllib.request
from datetime import date, timedelta
from pathlib import Path

s, a, b = sys.argv[1], *map(date.fromisoformat, sys.argv[2:4])
out = Path(__file__).resolve().parents[2] / "cache/duka" / s
out.mkdir(parents=True, exist_ok=True)
todo = [d for d in (b - timedelta(i) for i in range((b - a).days + 1)) if d.weekday() < 5 and not (out / f"{d}.bi5").exists()]
rest = 0
print(len(todo), "天要取", flush=True)
for n, d in enumerate(todo, 1):
    while True:
        time.sleep(6)
        try:
            x = urllib.request.urlopen(f"https://datafeed.dukascopy.com/datafeed/{s}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5", timeout=30).read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                x = b""
                break
            why = e.code
        except OSError as e:
            why = type(e).__name__
        rest += 1
        print("歇 10 分钟，第", rest, "次", why, d, time.strftime("%H:%M:%S"), flush=True)
        if rest >= 30:
            sys.exit("歇满 30 次，停")
        time.sleep(600)
    (out / f"{d}.bi5").write_bytes(x)
    if n % 50 == 0:
        print(n, "/", len(todo), d, len(x), time.strftime("%H:%M:%S"), flush=True)
print("取完", flush=True)
