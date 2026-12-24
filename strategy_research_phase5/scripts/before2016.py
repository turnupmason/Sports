"""巳的补充：日内规则原样放到 2010-11 至 2015 年，谁都没看过的年份。行情是 HistData 的纳指 100 差价合约分钟线（只作自用研究，不进仓库）。
它没有成交量，均价线用每分钟等权。先验两件事再看成绩。python3 before2016.py → results/巳.csv、巳_逐日.csv"""
import zipfile

from cross import *
from options import series

HD, ALL = ROOT / "cache/histdata", (2010, 2025)


def load():
    """→ V1.Market 要的字典：天 × 390 分钟。交易日以纳指 100 有收盘价的为准。
    时间戳：网站说是不调夏令时的美东标准时间，拿每周开盘那一下的跳动一对，不是。2018 年以前就是纽约当地时间；2019 年起是伦敦时间减 5 小时（欧美夏令时错开的那几周差一小时）。"""
    f = ROOT / "cache/histdata/nsx.pkl"
    if f.exists():
        return pd.read_pickle(f)
    x = []
    for y in range(ALL[0], ALL[1] + 1):
        z = zipfile.ZipFile(HD / f"NSXUSD_{y}.zip")
        x.append(pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), sep=";", header=None, names=list("tohlcv")))
        t = pd.to_datetime(x[-1].t, format="%Y%m%d %H%M%S")
        x[-1]["t"] = t if y < 2019 else (t + pd.Timedelta(hours=5)).dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("America/New_York").dt.tz_localize(None)
    d = pd.concat(x).dropna(subset=["t"]); t = d.t
    m = (t.dt.hour * 60 + t.dt.minute - 570).to_numpy(); dd = series("NASDAQ100").index; dd = dd[(dd >= t.iloc[0].normalize()) & (dd <= t.iloc[-1])]
    i = dd.get_indexer(t.dt.normalize()); ok = (m >= 0) & (m < 390) & (i >= 0)
    r = {k: np.full((len(dd), 390), np.nan) for k in "ohlc"}
    for k in "ohlc":
        r[k][i[ok], m[ok]] = d[k].to_numpy(float)[ok]
    got = ~np.isnan(r["c"]); n = got.sum(1)
    r["half"] = (got[:, 230:].sum(1) < 60) & (n > 0)
    r["bars"] = np.where((n >= 300) & got[:, :10].any(1), 390, 0)  # 差价合约没报价的分钟就没有这一根，八成以上有就算完整
    keep = got.any(1)
    c = pd.Series(r["c"].ravel()).ffill().to_numpy().reshape(-1, 390); prev = np.c_[c[:, :1], c[:, :-1]]
    r["raw_o"] = r["o"].copy(); o = pd.DataFrame(r["o"]).bfill(axis=1).to_numpy().copy(); o[np.isnan(o)] = c[np.isnan(o)]
    r |= {"o": o, "c": c, "h": np.where(got, r["h"], prev), "l": np.where(got, r["l"], prev), "v": got * 1.0, "days": dd}
    r = {k: v[keep] for k, v in r.items()}
    pd.to_pickle(r, f)
    return r


def play_(r, sym, stale_from):
    """规则和在用的一字不差：六份、四成门槛、2%÷14 日波动、最多 2 倍；下一分钟开盘成交。→ 每天毛、换手（占净值）"""
    mk = M.V1.Market({k: r[k] for k in ("o", "h", "l", "c", "v", "days", "bars", "half")}, sym)
    W = M.way(mk.state(M.DEC)).copy()
    t = np.where(~np.isnan(stale_from), np.arange(390.0), np.nan); old = np.arange(390) - pd.DataFrame(t).ffill(axis=1).to_numpy()
    W[~(old[:, M.DEC] <= 5)] = np.nan
    size = np.nan_to_num(np.minimum(.02 / mk.vol(14), 2.0))
    a, t = walk1(W, M.DEC, stale_from, r["c"], .4)
    ok = mk.full & (np.arange(mk.n) >= 15)
    return pd.DataFrame({"毛": a * size, "换": t * size}, pd.DatetimeIndex(mk.days))[ok]


if __name__ == "__main__":
    q = dict(M.ev.data()["QQQ"]); raw = M.V1.load("QQQ") if hasattr(M.V1, "load") else None
    real = play_(raw, "x", np.where(raw["v"] > 0, raw["o"], np.nan))
    even = play_(raw | {"v": (raw["v"] > 0) * 1.0}, "x", np.where(raw["v"] > 0, raw["o"], np.nan))
    r = load(); cfd = play_(r, "x", r["raw_o"])
    c1 = np.corrcoef(real.毛, even.毛)[0, 1]
    j = real.index.intersection(cfd.index); z = {y: round(np.corrcoef(real.毛[j][j.year == y], cfd.毛[j][j.year == y])[0, 1], 3) for y in sorted(set(j.year))}
    print("① 真 QQQ：等权均价和按量均价 每日收益相关", round(c1, 4), "｜② 差价合约和真 QQQ 相关", round(np.corrcoef(real.毛[j], cfd.毛[j])[0, 1], 4), z)
    h = pd.Series(r["half"], r["days"]); hh = pd.Series(np.asarray(half), days); k = h.index.intersection(hh.index); print("半日市判得对不对（2016 年起）：不一致的天", [str(x.date()) for x in k[(h[k] != hh[k])]][:12])
    net = cfd.毛 - cfd.换 * 1e-4; rows = []
    for n, a, b in (("2010-11 至 2011", "2010", "2011"), ("2012–2015（及格线看这段）", "2012", "2015"), ("2010-11 至 2015", "2010", "2015"), ("2016–2021", "2016", "2021"), ("2022–2025", "2022", "2025")):
        s, g = net[a:b], cfd.毛[a:b]; t = lambda x: sh(x) * (len(x) / 252) ** .5
        rows.append({"段": n, "天": len(s), "毛每年": g.mean() * 252, "净每年": s.mean() * 252, "毛夏普": sh(g), "净夏普": sh(s), "净 t": t(s), "最深跌": (1 - (1 + s).cumprod() / (1 + s).cumprod().cummax()).max(), "真 QQQ 净夏普": sh((real.毛 - real.换 * 1e-4)[a:b]) if a >= "2016" else np.nan})
    x = pd.DataFrame(rows); x.to_csv(RES / "巳.csv", index=False, encoding="utf-8-sig"); print(x.round(3).to_string())
    y = pd.DataFrame({"差价合约净": net.groupby(net.index.year).sum(), "换手一天": cfd.换.groupby(cfd.index.year).mean(), "真 QQQ 净": (real.毛 - real.换 * 1e-4).groupby(real.index.year).sum(), "天": net.groupby(net.index.year).size()}); print(y.round(3).to_string())
    pd.DataFrame({"毛": cfd.毛, "换": cfd.换, "净": net}).to_csv(RES / "巳_逐日.csv", encoding="utf-8-sig")
