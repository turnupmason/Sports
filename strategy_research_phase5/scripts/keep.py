"""挑出来的规则到了没看过的年份还剩几成。只量折扣，不挑规则。python3 keep.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import books, chart, day, hot  # noqa
from options import series  # noqa

CUT = {"日内": "2022", "日线": "2011"}
sh = lambda x: x.mean() / x.std() * 252 ** .5


def intraday(name):
    """day.py 和 books.py 的全部规则，一只基金一张日收益表；最后一列是大盘。"""
    d, out = day.Day(name, "2016-01-01", "2027-01-01"), {}
    for k, w in day.rules(d).items():
        out[f"{name} {k}"] = d.result(w)[0]
    for k, w in books.rules(d).items():
        out[f"{name} 书 {k}"] = d.result(w)[0]
    pc, atr = d.before, pd.Series(d.h.max(1) - d.l.min(1)).rolling(14).mean().shift().to_numpy()
    for k, label in enumerate(hot.NAMES):
        if k != 6:
            out[f"{name} 书 {label}"] = pd.Series(sum(np.nan_to_num(hot.play(k, s, d.o, d.h, d.l, d.c, d.v, d.vwap, np.nan_to_num(atr, nan=1e9), np.nan_to_num(pc, nan=1.0), d.h[:, :5].max(1), d.l[:, :5].min(1), 0.01, day.COST, 0.0)[:, 0]) for s in (1, -1)), d.days)
    t = pd.DataFrame(out).fillna(0)
    return clean(t, pd.Series(d.c[:, -1] / d.o[:, 0] - 1, d.days), CUT["日内"]), t


def daily():
    c = series("NASDAQ100")
    cash = series("DGS3MO").reindex(c.index, method="ffill").fillna(5) / 100 / 252
    m = c.pct_change() - cash
    t = pd.DataFrame({k: w.shift() * m - w.diff().abs().shift().fillna(0) * chart.COST for k, w in chart.signals(c).items()})["1987":].fillna(0)
    return clean(t, m["1987":], CUT["日线"]), t


def clean(t, m, cut):
    """两段各自回归掉大盘。"""
    out = []
    for x in (t[:str(int(cut) - 1)], t[cut:]):
        y = m.reindex(x.index)
        out.append(x - np.outer(y, x.apply(lambda s: s.cov(y) / y.var())))
    return pd.concat(out)


def keep(z, raw, cut, pick):
    a, b = z[:str(int(cut) - 1)].apply(sh), z[cut:].apply(sh)
    r = raw[:str(int(cut) - 1)]
    s, h = r.apply(sh), len(r) // 2
    who = {"过线（主指标）": (s * (len(r) / 252) ** .5 >= 2) & (r[:h].mean() > 0) & (r[h:].mean() > 0), "前一成": s.rank(ascending=False) <= max(1, round(len(s) / 10)), "第一名": s.rank(ascending=False) == 1}[pick]
    return who.sum(), a[who].mean(), b[who].mean()


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        q, s, d = p.submit(intraday, "QQQ"), p.submit(intraday, "SPY"), p.submit(daily)
        (zq, rq), (zs, rs), (zd, rd) = q.result(), s.result(), d.result()
    pools = {"日内": (zq.join(zs).fillna(0), rq.join(rs).fillna(0)), "日线": (zd, rd)}
    rng, rows = np.random.default_rng(20261225), []
    for name, (z, r) in pools.items():
        z = z.loc[:, r.std() > 0]; r = r[z.columns]; cut = CUT[name]
        for pick in ("过线（主指标）", "前一成", "第一名"):
            n, a, b = keep(z, r, cut, pick)
            # 封存段按月整块重抽，看留下几成的区间；挑选段不动（那就是当时看到的数）
            o = z[cut:]; months = [g.to_numpy() for _, g in o.groupby(o.index.strftime("%Y%m"))]
            rs_, h = r[:str(int(cut) - 1)], len(r[:str(int(cut) - 1)]) // 2
            sr = rs_.apply(sh)
            sel = {"过线（主指标）": (sr * (len(rs_) / 252) ** .5 >= 2) & (rs_[:h].mean() > 0) & (rs_[h:].mean() > 0), "前一成": sr.rank(ascending=False) <= max(1, round(len(sr) / 10)), "第一名": sr.rank(ascending=False) == 1}[pick].to_numpy()
            boot = []
            for _ in range(2000):
                x = np.concatenate([months[i][:, sel] for i in rng.integers(0, len(months), len(months))])
                boot.append((x.mean(0) / x.std(0) * 252 ** .5).mean() / a if sel.any() else np.nan)
            rows.append({"池": name, "全部规则": z.shape[1], "怎么挑": pick, "挑中": n, "挑选段夏普": a, "封存段夏普": b, "留下几成": b / a, "低": np.nanpercentile(boot, 2.5), "高": np.nanpercentile(boot, 97.5)})
        a, b = z[:str(int(cut) - 1)].apply(sh), z[cut:].apply(sh)
        rows.append({"池": name, "全部规则": z.shape[1], "怎么挑": "全池回归斜率", "挑中": z.shape[1], "挑选段夏普": a.mean(), "封存段夏普": b.mean(), "留下几成": np.polyfit(a, b, 1)[0]})
    t = pd.DataFrame(rows)
    t.to_csv(Path(__file__).resolve().parents[1] / "results/寅.csv", index=False, encoding="utf-8-sig")
    print(t.round(2).to_string())
    for name, (z, r) in pools.items():
        cut = CUT[name]; a = r[:str(int(cut) - 1)].apply(sh); i = a.nlargest(8).index
        print(pd.DataFrame({"挑选段": a[i], "封存段": r[cut:][i].apply(sh)}).round(2).to_string())
