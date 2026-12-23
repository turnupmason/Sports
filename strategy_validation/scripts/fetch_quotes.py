"""给测试09 抽真实买卖报价：B 版真实换仓时刻之后 1、5、10、30、60 秒的盘口（只读行情接口，每分钟约 100 次请求，不影响正在跑的模拟盘）。可中断续跑。"""
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import engine as E

OUT = E.ROOT / "cache/us/audit_quotes.csv"
b = E.market()
rng = np.random.default_rng(E.SEED + 9)
at = np.arange(29, 385, 5)
pos = sum(np.where((j := np.searchsorted(a := E.looks(p), at, side="right") - 1) >= 0, b.state(a)[:, np.maximum(j, 0)], 0) for p in E.SIX) / 6
ch = np.diff(np.c_[np.zeros(b.n), pos], axis=1)
d, j = np.nonzero(ch)
k = b.days[d] >= "2022-01-01"
pick = rng.permutation(np.flatnonzero(k))[:300]
done = set(pd.read_csv(OUT).键) if OUT.exists() else set()
f = open(OUT, "a")
if not done:
    f.write("键,日期,分钟,方向,秒,买价,卖价,回测价\n")
for i in pick:
    day, m, side = b.days[d[i]], at[j[i]] + 1, np.sign(ch[d[i], j[i]])
    t0 = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(minutes=570 + int(m))
    for sec in (1, 5, 10, 30, 60):
        key = f"{day.date()}-{m}-{sec}"
        if key in done:
            continue
        t = (t0 + pd.Timedelta(seconds=sec)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        x = subprocess.run(["curl", "-sS", "-m", "30", "-K", str(E.ROOT / "cache/alpaca.curl"), f"https://data.alpaca.markets/v2/stocks/QQQ/quotes?start={t}&limit=1&feed=sip"], capture_output=True, text=True).stdout
        try:
            q = json.loads(x)["quotes"][0]
            f.write(f"{key},{day.date()},{m},{side:.0f},{sec},{q['bp']},{q['ap']},{b.o[d[i], m]}\n")
            f.flush()
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            print("缺", key, x[:120], file=sys.stderr)
        time.sleep(.45)
