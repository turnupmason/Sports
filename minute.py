"""分钟级检验：剥头皮、新闻冲击、定盘价。数据是 FXCM 1 分钟买卖价，每笔都按真实买价卖价成交，再加佣金滑点。
python minute.py          2012–2019
python minute.py --final  只对定稿的规则打开 2020 年以后"""
import gzip
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np
import pandas as pd
from numba import njit

from fx import CACHE
from hourly import SLIP

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY", "EURGBP"]
SEALED = 2020
NEWS_SLIP = 1e-4  # 新闻后头几分钟成交再多滑万分之一


def load(name, years):
    parts = []
    for y in years:
        saved = CACHE / "m1" / f"{name}_{y}.pkl"
        if not saved.exists():
            files = sorted((CACHE / "m1").glob(f"{name}_{y}_*.csv.gz"), key=lambda f: int(f.name.split("_")[2].split(".")[0]))
            texts = [t for t in (gzip.decompress(f.read_bytes()) for f in files) if len(t) > 100]
            d = pd.concat([pd.read_csv(io.BytesIO(t)) for t in texts])
            d.index = pd.to_datetime(d.pop("DateTime"), format="%m/%d/%Y %H:%M:%S.%f", utc=True)
            d = d[~d.index.duplicated()].sort_index()
            d.columns = ["bo", "bh", "bl", "bc", "ao", "ah", "al", "ac"]
            for side in ("o", "h", "l", "c"):  # 报价倒挂的修正为零点差
                d["a" + side] = d[["a" + side, "b" + side]].max(axis=1)
            d.to_pickle(saved)
        parts.append(pd.read_pickle(saved))
    d = pd.concat(parts)
    d = d[~d.index.duplicated()].sort_index()
    ny, ldn, tky = (d.index.tz_convert(z) for z in ("America/New_York", "Europe/London", "Asia/Tokyo"))
    d["ny"], d["ldn"], d["tky"] = ny.hour * 60 + ny.minute, ldn.hour * 60 + ldn.minute, tky.hour * 60 + tky.minute
    d["day"] = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
    d["mid"] = (d.bc + d.ac) / 2
    return d


@njit(cache=True)
def play(t, bo, bh, bl, bc, ao, ah, al, ac, sig, scale, wait, hold, tp, sl, slip):
    """sig[i] 在第 i 分钟收盘时给出方向。wait=0：下一分钟开盘市价进；wait>0：在当前买价（卖价）挂单，wait 分钟内被打穿才成交。
    tp、sl 以 scale[i]（该时刻的波动，比例）为单位，0 表示不用。同一分钟内先算止损。返回 (进场序号, 净收益, 中间价收益)。"""
    n, out, i = len(t), [], 0
    while i < n - 1:
        w = sig[i]
        if w == 0 or not scale[i] > 0:
            i += 1
            continue
        j = i + 1
        if wait == 0:
            if t[j] - t[i] > 5:
                i += 1
                continue
            entry = ao[j] if w > 0 else bo[j]
            start = j
        else:
            price = bc[i] if w > 0 else ac[i]
            while j < n and t[j] - t[i] <= wait and not (al[j] < price if w > 0 else bh[j] > price):
                j += 1
            if j >= n or t[j] - t[i] > wait:
                i += 1
                continue
            entry, start = price, j + 1  # 成交那一分钟不算止盈止损
        up, dn = entry * (1 + w * tp * scale[i]), entry * (1 - w * sl * scale[i])
        k, price, cost = start, 0.0, slip * (2 if wait == 0 else 1)
        while True:
            if k >= n:
                return out
            if t[k] - t[j] >= hold:
                price = bo[k] if w > 0 else ao[k]
                break
            if sl > 0 and (bl[k] <= dn if w > 0 else ah[k] >= dn):
                price = min(dn, bo[k]) if w > 0 else max(dn, ao[k])
                break
            if tp > 0 and (bh[k] > up if w > 0 else al[k] < up):
                price = up
                break
            k += 1
        out.append((i, w * (price / entry - 1) - cost, w * ((bo[k] + ao[k]) / (bo[j] + ao[j]) - 1)))
        i = max(k, i + 1)
    return out


@njit(cache=True)
def straddle(t, bo, bh, bl, ao, ah, al, arm, gap, hold, sl, slip):
    """新闻前一分钟在上下 gap 处各挂一张突破单，先成交的算，另一张撤掉。"""
    n, out = len(t), []
    for i in np.flatnonzero(arm):
        up, dn = ao[i] * (1 + gap[i]), bo[i] * (1 - gap[i])
        j = i + 1
        while j < n and t[j] - t[i] <= 5 and ah[j] < up and bl[j] > dn:
            j += 1
        if j >= n or t[j] - t[i] > 5 or not gap[i] > 0:
            continue
        both = ah[j] >= up and bl[j] <= dn
        w = 1 if ah[j] >= up else -1
        entry = (max(up, ao[j]) if w > 0 else min(dn, bo[j])) * (1 + w * slip)
        stop = entry * (1 - w * sl * gap[i])
        if both:
            out.append((i, -sl * gap[i] - slip, 0.0))
            continue
        k = j + 1
        while k < n and t[k] - t[j] < hold and not (bl[k] <= stop if w > 0 else ah[k] >= stop):
            k += 1
        if k >= n:
            break
        hit = bl[k] <= stop if w > 0 else ah[k] >= stop
        price = (min(stop, bo[k]) if w > 0 else max(stop, ao[k])) if hit else (bo[k] if w > 0 else ao[k])
        out.append((i, w * (price / entry - 1) - slip, 0.0))
    return out


def rules(d):
    """产出 (类别, 名字, 方向数组, 参数)。"""
    m, r = d.mid, d.mid.pct_change()
    sd = r.ewm(halflife=1440, min_periods=1440).std()                      # 一分钟波动
    ny, ldn, tky = d.ny, d.ldn, d.tky
    busy, calm = (ldn >= 420) & (ny < 960), (ny >= 1110) | (ny < 120)
    whole = (ny >= 1110) | (ny < 1000)
    for hours, on in (("全天", whole), ("欧美盘", busy), ("亚洲盘", calm)):
        for n in (15, 60):
            z = (m / m.rolling(n).mean() - 1) / (sd * n ** 0.5)
            for k in (1.5, 2.5):
                sig = np.where(on & (z < -k), 1, np.where(on & (z > k), -1, 0))
                for wait in (0, 5):
                    yield "剥头皮回归", f"偏离{n}分均线{k}倍 {hours} {'挂单' if wait else '市价'}", sig, dict(wait=wait, hold=n, tp=n ** 0.5, sl=2 * n ** 0.5)
        for n, k in ((1, 6), (5, 4), (30, 3)):
            z = (m / m.shift(n) - 1) / (sd * n ** 0.5)
            up = np.where(on & (z > k), 1, np.where(on & (z < -k), -1, 0))
            for hold in (15, 120):
                yield "急动追", f"{n}分急动{k}倍 追{hold}分 {hours}", up, dict(hold=hold)
                yield "急动反做", f"{n}分急动{k}倍 反做{hold}分 {hours}", -up, dict(hold=hold)
                yield "急动反做", f"{n}分急动{k}倍 反做{hold}分 {hours} 挂单", -up, dict(hold=hold, wait=5)
        hi, lo = d.bh.rolling(240).max().shift(), d.bl.rolling(240).min().shift()
        go = np.where(on & (d.bc > hi), 1, np.where(on & (d.bc < lo), -1, 0))
        yield "突破", f"破4小时高低 {hours} 盈亏比2", go, dict(hold=240, tp=40.0, sl=20.0)
        yield "突破", f"破4小时高低反做 {hours}", -go, dict(hold=120, tp=20.0, sl=20.0)
    friday1 = (d.day.dt.dayofweek == 4) & (d.day.dt.day <= 7)
    for label, at in (("美国8:30", ny == 510), ("美国10:00", ny == 600), ("美联储14:00", ny == 840), ("英国数据", ldn == 420), ("非农", (ny == 510) & friday1)):
        for n in (1, 5):
            at_n = at.shift(n - 1, fill_value=False)
            z = (m / m.shift(n) - 1) / (sd * n ** 0.5)
            up = np.where(at_n & (z > 4), 1, np.where(at_n & (z < -4), -1, 0))
            for hold in (15, 60, 240):
                yield "新闻追", f"{label} 首{n}分冲击 追{hold}分", up, dict(hold=hold, slip=SLIP + NEWS_SLIP)
                yield "新闻反做", f"{label} 首{n}分冲击 反做{hold}分", -up, dict(hold=hold, slip=SLIP + NEWS_SLIP)
        yield "新闻挂单", f"{label} 双向突破单", at.shift(-1, fill_value=False).to_numpy(), dict(gap=6.0, hold=60)


def usd(name):
    """做多这个品种等于做多几倍美元。"""
    return 1 if name.startswith("USD") else -1 if name.endswith("USD") else 0


def score(d, trades):
    if not trades:
        return pd.DataFrame(columns=["day", "net", "gross", "unit"])
    i, net, gross = map(np.array, zip(*trades))
    vol = d.mid.pct_change().ewm(halflife=1440 * 5, min_periods=1440).std().to_numpy() * 1440 ** 0.5
    i = i.astype(int)
    return pd.DataFrame({"day": d.day.to_numpy()[i], "net": net, "gross": gross, "unit": np.nan_to_num(0.01 / vol[i]).clip(0, 5)})


def run(job):
    name, years = job
    d = load(name, years)
    a = {k: d[k].to_numpy(np.float64) for k in ("bo", "bh", "bl", "bc", "ao", "ah", "al", "ac")}
    t = (d.index.asi8 // (60 * 10 ** (9 if d.index.unit == "ns" else 6 if d.index.unit == "us" else 3 if d.index.unit == "ms" else 0))).astype(np.int64)
    sd = d.mid.pct_change().ewm(halflife=1440, min_periods=1440).std().to_numpy()
    out = {}
    for kind, label, sig, p in rules(d):
        if "gap" in p:
            tr = straddle(t, a["bo"], a["bh"], a["bl"], a["ao"], a["ah"], a["al"], sig, p["gap"] * sd, p["hold"], 1.5, SLIP + NEWS_SLIP)
        else:
            tr = play(t, *a.values(), sig.astype(np.int64), sd, p.get("wait", 0), p["hold"], float(p.get("tp", 0)), float(p.get("sl", 0)), p.get("slip", SLIP))
        out[kind, label] = score(d, tr)
    return name, out


def summary(got):
    rows = []
    for key in next(iter(got.values())):
        x = pd.concat([g[key] for g in got.values()])
        if len(x) < 100:
            continue
        day = (x.net * x.unit).groupby(x.day).sum()
        years = day.groupby(day.index.year).sum()
        span = len(pd.bdate_range(day.index.min(), day.index.max()))
        t = day.sum() / (day.pow(2).sum() ** 0.5 + 1e-12)
        rows.append([*key, len(x), 1e4 * x.gross.mean(), 1e4 * x.net.mean(), (x.net > 0).mean(), t / (span / 252) ** 0.5, (years > 0).mean(), t, 2 * NormalDist().cdf(-abs(t))])
    d = pd.DataFrame(rows, columns=["类别", "规则", "笔数", "毛bp", "净bp", "胜率", "夏普", "盈利年份", "t", "p"])
    order = d.p.rank(method="first")
    good = d.p <= 0.10 * order / len(d)
    d["过FDR"] = (order <= order[good].max()) if good.any() else False
    return d.sort_values("t", ascending=False)


if __name__ == "__main__":
    years = range(2012, SEALED)
    with ProcessPoolExecutor(4) as pool:
        got = dict(pool.map(run, [(n, years) for n in PAIRS]))
    d = summary(got)
    d.to_pickle(CACHE / "minute.pkl")
    print(f"{len(d)} 条分钟级规则，2012–2019，{len(PAIRS)} 个货币对合计，已扣真实点差和佣金")
    print(d.head(25).round(3).to_string(index=False))
    print(d.groupby("类别")[["毛bp", "净bp", "夏普"]].agg(["median", "max"]).round(2).to_string())
