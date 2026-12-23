"""拿 daybot.py 自己的 leverage / target / vote 在真实历史日上逐点对照独立重放的信号。只调用纯计算函数，不联网。
python3 strategy_validation/audit/test_replay_matches_bot.py"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

import daybot
import independent_replay as R

data = R.load()
dates, x, c, nxt, count, half, raw, div = data
sig = R.signals(data)
good = np.flatnonzero((count > 380) & ~half)


def bot_day(t):
    return {m: tuple(float(x[k][t, m]) for k in "ohlcv") for m in np.flatnonzero(np.isfinite(x["c"][t]))}


days = np.random.default_rng(0).choice(sorted(sig), 150, replace=False)
days = {*days, *(t for t in sig if count[t] <= 381)}  # 再加上熔断日和缺分钟的日子
points = 0
for t in days:
    past = [bot_day(i) for i in good[good < t][-20:]]
    today, (size, way, share, _) = bot_day(t), sig[t]
    assert abs(daybot.leverage(past) - size) < 1e-12
    for m, v in way.items():
        points += 1
        assert abs(daybot.target({k: b for k, b in today.items() if k <= m}, past, m) - v) < 1e-12, (dates[t], m)
rng = np.random.default_rng(1)
for _ in range(500):
    p = [float(v) for v in 100 * np.exp(np.cumsum(rng.normal(0, .012, 300)))]
    assert daybot.vote(p) == R.vote(np.array(p))
print(f"{len(days)} 天 {points} 个时点的方向、当天倍数，和 500 条随机价格的波段投票，全部与 daybot.py 一致")
