"""把 EA 源码用 g++ 编进假的 MT5，核对慢线仓位和 ea.py 一致、快线特征和预测同 fast.py 一致。需要 g++、行情数据和 export.py 的模型。"""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import deep
import ea
import export
import fast
import fx
import minute
import paper

HERE = Path(__file__).parent
FIXED = {"纳指": "US100", "日经": "JP225", "黄金": "XAUUSD"}


def build(d, hold, us=False):
    code = (HERE / "MultiStrategy.mq5").read_text().replace("#include <Trade/Trade.mqh>", "").replace("const double &w[]", "const double* w")
    if not us:
        for old, new in (("HoldOnly    = false", f"HoldOnly    = {str(hold).lower()}"), ('Symbols     = ""', 'Symbols     = "US100,JP225,XAUUSD"'),
                         ('CarryPairs  = ""', 'CarryPairs  = "EURUSD,GBPUSD,AUDUSD,NZDUSD,USDJPY,USDCHF,USDCAD,USDNOK,USDSEK,USDMXN,USDZAR"'), ("TargetVol   = 0.20", "TargetVol   = 0.10")):
            assert old in code, old
            code = code.replace(old, new)
    (d / "ea_under_test.h").write_text(code)
    subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-I", str(d), "-I", str(HERE), str(HERE / "test_ea.cpp"), "-o", str(d / "ea")], check=True)


def crosses(shown):
    """快线要用的三个交叉盘，由直盘算出来。"""
    eur, gbp, jpy = shown["EURUSD"], shown["GBPUSD"], shown["USDJPY"]
    return {"EURJPY": eur * jpy, "GBPJPY": gbp * jpy, "EURGBP": eur / gbp}


def market(d, price, lend, is_fx, end):
    close = price.to_numpy()[end - ea.BARS:end]
    lines, shown = [], {}
    for i, c in enumerate(price):
        flip = is_fx[i] and fx.PAIRS[c][1]
        s = FIXED.get(c) or (f"USD{c}" if flip else f"{c}USD")
        base, quote = (s[:3], s[3:]) if is_fx[i] or c == "黄金" else ("USD", "USD")
        shown[s] = 1 / close[:, i] if flip else close[:, i]
        lines.append((s, base, quote, lend[i] * (-1 if flip else 1), shown[s]))
    if "EURUSD" in shown:
        lines += [(s, s[:3], s[3:], 0.0, x) for s, x in crosses(shown).items()]
    (d / "market.txt").write_text("\n".join(" ".join([s, b, q, repr(float(c)), str(len(x)), *map(repr, map(float, x))]) for s, b, q, c, x in lines))
    return close


def run(d, *files, **env):
    done = subprocess.run([str(d / "ea"), *map(str, files)], capture_output=True, text=True, env=env)
    out = done.stdout.split("\n")
    assert out[-2] == "ok", (out[-3:], done.stderr[-500:])
    return {x.split()[0]: list(map(float, x.split()[1:])) for x in out[:-2]}


def slow(hold):
    price, carry = ea.panel(hold)
    is_fx = np.array([c in carry for c in price])
    lend = carry.reindex(price.index).reindex(columns=price.columns).fillna(0).to_numpy()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        build(d, hold)
        for end in (1500, 3500, len(price)):
            close = market(d, price, lend[end - 1], is_fx, end)
            want = ea.targets(close, lend[end - 1], is_fx, hold)
            got, worst = run(d, d / "market.txt"), 0
            assert run(d, d / "market.txt", NETTING="1") == got  # 净额账户结果相同
            for i, c in enumerate(price):
                flip = is_fx[i] and fx.PAIRS[c][1]
                s = FIXED.get(c) or (f"USD{c}" if flip else f"{c}USD")
                worst = max(worst, abs(got[s][0] - want[i] * (-1 if flip else 1)))
            assert worst < 1e-6, worst
            print(price.index[end - 1].date(), "持有模式" if hold else "三合一慢线", f"EA 和 Python 仓位一致，最大差 {worst:.1e}")


def mt5_bars(job):
    """FXCM 分钟线合成 MT5 样子的 5 分钟线：只有买价和整数点差。"""
    name, years = job
    m = minute.load(name, years)
    g = m.groupby(m.index.floor("5min"))
    point = 1e-3 if name.endswith("JPY") else 1e-5
    return name, pd.DataFrame({"open": g.bo.first(), "high": g.bh.max(), "low": g.bl.min(), "close": g.bc.last(),
                               "spread": ((g.ao.first() - g.bo.first()) / point).round().astype("int64")}), point


def quick(us):
    """us：美国版默认设置，2 倍仓位。"""
    with ThreadPoolExecutor(4) as pool:
        bars = {n: (b, p) for n, b, p in pool.map(mt5_bars, [(n, range(2024, 2026)) for n in minute.PAIRS])}
    model, (found, mean, std) = export.live(), export.net()
    net = deep.mean_of(deep.table, found)

    def predict(x):
        """原始模型的预测：树和网络平均，四个时长平均。"""
        a = pd.DataFrame({"ny": x[:, 25]})
        return (np.mean([m.predict(x) for m in model.values()], axis=0) + np.asarray(net(deep.ready(x, deep.clocks(a), mean, std), None)).mean(1)) / 2
    rows = np.random.default_rng(0).normal(0, 1, (500, 35)).astype("float32")
    rows[:, 34] = np.arange(500) % 10
    np.testing.assert_allclose(sum(f(rows) for f in paper.frozen()) / 2, predict(rows), atol=1e-6)  # 每周记账用的是同一个模型
    price, carry = ea.panel()
    is_fx = np.array([c in carry for c in price])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        build(d, False, us)
        market(d, price, np.zeros(len(price)), is_fx, len(price))
        kind = np.dtype([("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"), ("spread", "<i8")])
        for end in ("2024-06-12 13:00", "2024-10-30 09:35", "2025-03-12 18:20", "2025-07-01 02:10"):  # 夏令时、欧美夏令时错开的两周、亚洲盘
            end = pd.Timestamp(end, tz="UTC")
            raw = {}
            with open(d / "m5.bin", "wb") as f:
                for n, (b, point) in bars.items():
                    b = b[b.index <= end].iloc[-18000:]
                    row = np.zeros(len(b), kind)
                    row["time"] = (b.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s") + 3 * 3600
                    for k in b:
                        row[k] = b[k]
                    f.write(n.encode() + np.int64(len(b)).tobytes() + row.tobytes())
                    s = b.spread * point
                    raw[n] = pd.DataFrame({"mid": b.close + s / 2, "hi": b.high + s / 2, "lo": b.low + s / 2, "bo": b.open, "ao": b.open + s})
            got, worst, traded = run(d, d / "market.txt", d / "m5.bin"), [0, 0], 0
            for n, x, info in fast.features({n: x[x.index >= max(r.index[0] for r in raw.values())] for n, x in raw.items()}):
                assert x.index[-1] == end, (n, x.index[-1])
                ok, v, p, way, held, *mine = got[n]
                # 末位误差会让个别值跨过树的分叉点，所以特征和模型分开比：特征比 Python，预测用 EA 的特征算
                want = predict(np.float32([mine]))[0]
                worst = [max(worst[0], np.abs(np.array(mine) - x.to_numpy()[-1]).max()), max(worst[1], abs(p - want))]
                assert ok and abs(v / info.v.iloc[-1] - 1) < 1e-6, n
                b, point = bars[n]
                last = b[b.index <= end].iloc[-1]
                cost = last.spread * point / last.close + 6e-5
                e = want * v * 24 ** 0.5
                size = (1 + us) * min(ea.FAST_DAY / (v * 288 ** 0.5), ea.FAST_CAP) * np.sign(e) if abs(e) > fast.EDGE * cost else 0
                assert abs(way - size) < 1e-6 and abs(held - size) < 1e-3, (n, way, held, size)
                traded += size != 0
            assert worst[0] < 1e-3 and worst[1] < 1e-6, worst
            print(end, f"快线特征最大差 {worst[0]:.1e}，预测最大差 {worst[1]:.1e}，进场 {traded} 个")


if __name__ == "__main__":
    slow(True)
    slow(False)
    quick(False)
    quick(True)
    print("换仓、反手、止损、回撤停机检查通过")
