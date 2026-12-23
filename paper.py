"""每周模拟记账：下载最新真实报价，用 Model.mqh 里冻结的模型和 ea.py 的规则，从 START 起记美国版的每日盈亏。慢线和旧快线只作对照。
python paper.py          记到 paper.csv，已经记下的日子不改
python paper.py 日期     试算，从该日期起，不写文件"""
import io
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import deep
import ea
import fast
import fx
import limit
import minute
import portfolio

SIZE = 2  # 美国版：只做快线，2 倍仓位，和 EA 的默认设置一样
START = pd.Timestamp("2026-12-21")  # 模型的训练数据到 2026-12-18 为止
LEDGER = Path(__file__).parent / "paper.csv"
FXCM = "https://candledata.fxcorporate.com/m1/{}/{}/{}.csv.gz"
# 黄金用币安上的黄金代币 PAXG 代替，免费的黄金日线已经没有可靠来源
PAXG = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/{0}/klines/PAXGUSDT/1h/PAXGUSDT-1h-{1}.zip"


def fetch(url, file):
    """下载一次就留着；还没发布的返回 None。"""
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        code = subprocess.run(["curl", "-s", "-m", "40", "--retry", "2", "-o", str(part), "-w", "%{http_code}", url], capture_output=True, text=True).stdout
        if code != "200":
            part.unlink(missing_ok=True)
            if code == "404":
                return None
            raise RuntimeError(f"{url} 下载失败：{code}")
        part.rename(file)
    return file


def quotes(start):
    """10 个货币对的 5 分钟线，往前多取 14 周给指标预热。"""
    weeks = pd.date_range(start - pd.Timedelta(weeks=14), pd.Timestamp.now(), freq="W-SUN")
    jobs = [(n, w.year, int(w.strftime("%U"))) for n in minute.PAIRS for w in weeks]
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(lambda j: fetch(FXCM.format(*j), fx.CACHE / "m1" / "{}_{}_{}.csv.gz".format(*j)), jobs))
    return {n: fast.five(minute.read([f for f, j in zip(files, jobs) if f and j[0] == n])) for n in minute.PAIRS}


def gold(start):
    """纽约中午价。"""
    first, now = start - pd.Timedelta(days=430), pd.Timestamp.now()
    jobs = [("monthly", f"{m:%Y-%m}") for m in pd.date_range(first.replace(day=1), now, freq="MS")]
    jobs += [("daily", f"{d:%Y-%m-%d}") for d in pd.date_range(now.normalize() - pd.Timedelta(days=70), now)]
    with ThreadPoolExecutor(8) as pool:
        files = [f for f in pool.map(lambda j: fetch(PAXG.format(*j), fx.CACHE / "paxg" / f"{j[1]}.zip"), jobs) if f]
    d = pd.concat([pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None) for z in map(zipfile.ZipFile, files)])
    x = pd.Series(d[4].to_numpy(float), pd.to_datetime(d[0], unit="us", utc=True).dt.tz_convert("America/New_York").to_numpy())
    x = x[~x.index.duplicated()].sort_index()
    x = x[(x.index.hour == 11) & (x.index.dayofweek < 5)]
    x.index = x.index.normalize().tz_localize(None)
    return x


@njit(cache=True)
def walk(x, base, start, feature, skip, value):
    out = np.zeros(len(x))
    for i in range(len(x)):
        for k in start:
            while feature[k] != 255:
                k += 1 if x[i, feature[k]] <= value[k] else skip[k]
            out[i] += value[k]
    return (out + base.sum()) / len(base)


def frozen():
    """EA 用的同一个模型文件。返回 (树, 网络) 两个预测函数，都对四个时长取平均。"""
    text = (Path(__file__).parent / "Model.mqh").read_text()
    base, start, feature, skip, value, mean, std, weight = (np.array(re.search(rf"{k}\[\d+\] = {{(.*?)}};", text, re.S)[1].split(","), float)
                                                            for k in ("BASE", "START", "FEATURE", "SKIP", "VALUE", "MEAN", "STD", "WEIGHT"))
    whole = [v.astype(int) for v in (start, feature, skip)]
    sizes = [(49, 128), (128, 64), (64, 4)]
    nets = weight.reshape(-1, sum((i + 1) * o for i, o in sizes))

    def net(x):
        a = 2 * np.pi * x[:, 25] / 1440
        first, total = deep.ready(x, np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], 1), mean, std), 0
        for w in nets:
            h, at = first, 0
            for i, o in sizes:
                h = h @ w[at:at + i * o].reshape(i, o) + w[at + i * o:at + (i + 1) * o]
                at += (i + 1) * o
                h = np.maximum(h, 0) if o > 4 else h
            total = total + h.mean(1) / len(nets)
        return total
    return lambda x: walk(np.asarray(x, np.float64), base, *whole, value), net


def account(start):
    """每日盈亏（占本金）：快线（tastyfx 点差）、低成本（FXCM 原始点差的快线）、慢线、旧快线、合计，以及快线趟数和慢线最新仓位。"""
    raw, (tree, net), info, p = quotes(start), frozen(), [], []
    for _, x, i in fast.features(raw):
        ok = x.notna().all(axis=1).to_numpy() & (i.day >= start).to_numpy()
        info.append(i[ok])
        x = x.to_numpy()[ok]
        p.append(np.stack([tree(x), net(x)], 1))
    info, p = pd.concat(info), np.concatenate(p)
    if len(info) == 0:
        sys.exit("新数据还没发布")
    size = {"scale": ea.FAST_DAY, "cap": ea.FAST_CAP}
    both, old = (dict.fromkeys(fast.AHEAD, z) for z in (p.mean(axis=1), p[:, 0]))
    runs = [fast.book(limit.tasty(info), both, slip=limit.SLIP, **size), fast.book(info, both, **size), fast.book(info, old, **size)]  # 旧快线只有树模型
    (quick, cheap, plain), trips = (n.sum(axis=1) for n, _, _ in runs), runs[0][2]
    metal = gold(start)
    fx.CACHE = fx.CACHE / f"fred_{pd.Timestamp.now():%Y%m%d}"  # FRED 每天重新下载
    slow, held = ea.backtest(fx.SWAP_MARKUP, portfolio.INDEX_MARKUP, gold=metal)
    d = pd.DataFrame({"快线": quick, "低成本": cheap, "慢线": slow.loc[start:], "旧快线": plain})
    # 数据都公布了的日子才记，不然缺的价格会被当成没涨没跌
    known = min(x.index[-1] for x in (quick, held, fx.fred("DEXUSEU").dropna(), fx.fred("NASDAQCOM").dropna()))
    return d.loc[:known].fillna(0).assign(合计=lambda y: SIZE * y.快线), trips, held.iloc[-1]


if __name__ == "__main__":
    start = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else START
    days, trips, held = account(start)
    if start == START:
        old = pd.read_csv(LEDGER, index_col=0, parse_dates=True) if LEDGER.exists() else days.iloc[:0]
        days = pd.concat([old, days[~days.index.isin(old.index)]]).sort_index()
        days.round(7).to_csv(LEDGER, index_label="日期")
    if len(days) == 0:
        sys.exit("新数据还没发布")
    level = (1 + days.合计).cumprod()
    print(f"{days.index[0].date()} 到 {days.index[-1].date()}，{len(days)} 天，快线 {trips:.0f} 趟")
    print(f"累计 {level.iloc[-1] - 1:+.2%}（1 倍仓位的对照：快线 {days.快线.sum():+.2%}，换成低成本 {days.低成本.sum():+.2%}，旧快线 {days.旧快线.sum():+.2%}，利差和股指黄金 {days.慢线.sum():+.2%}），最大回撤 {(level / level.cummax().clip(lower=1) - 1).min():.2%}，15% 停机 {ea.halts(days.合计)}")
    print("每周 %", (100 * days.合计.resample("W-FRI").sum()).round(2).rename(lambda t: str(t.date())).to_dict())
    print("慢线最新仓位（占本金）", held.round(2).to_dict())
