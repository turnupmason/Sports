"""慢慢取 Dukascopy 纳指差价合约的分钟线（一天一个小文件），只作自用研究，不进仓库。对方说太快（429）就加倍等。python3 duka.py USATECHIDXUSD 2013-01-01 2015-12-31"""
import sys, time, urllib.request, urllib.error
from datetime import date, timedelta
from pathlib import Path

s, a, b = sys.argv[1], *map(date.fromisoformat, sys.argv[2:4])
out = Path(__file__).resolve().parents[2] / "cache/duka" / s
out.mkdir(parents=True, exist_ok=True)
todo = [d for d in (b - timedelta(i) for i in range((b - a).days + 1)) if d.weekday() < 5 and not (out / f"{d}.bi5").exists()]
gap, got = 4.0, 0
print(len(todo), "天要取", flush=True)
for d in todo:
    while True:
        time.sleep(gap)
        try:
            x = urllib.request.urlopen(f"https://datafeed.dukascopy.com/datafeed/{s}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5", timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                x = b""
            elif e.code == 429 and gap < 300:
                gap *= 2; print("太快了，改成每", gap, "秒一次", d, flush=True); continue
            else:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            gap = min(gap * 2, 300); continue
        break
    (out / f"{d}.bi5").write_bytes(x); got += 1
    gap = max(gap * .9, 4.0)
    if got % 20 == 0: print(got, "/", len(todo), d, len(x), time.strftime("%H:%M:%S"), flush=True)
print("取完", flush=True)
