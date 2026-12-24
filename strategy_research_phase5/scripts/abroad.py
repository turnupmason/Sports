"""十一戊：日内规则原样换到别国指数，各按当地现货时段。行情 HistData 差价合约。python3 abroad.py → results/十一戊.csv、十一戊_逐年.csv
先自检：同一段代码跑纳指，要和 before2016.play_ 逐日相等。python3 abroad.py clock 只核对时间戳。
哪天算整天：开盘 10 分钟和收盘前 30 分钟都有报价、全天至少四成分钟有报价。头一版要求七成七，会把冷清的日子剔掉（日经早年剔了九成），等于偷看当天，看成绩之前改的。"""
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

from before2016 import *

MK = {"标普 500": ("SPXUSD", "America/New_York", 570, 390), "德国 DAX": ("GRXEUR", "Europe/Berlin", 540, 510), "法国 CAC 40": ("FRXEUR", "Europe/Paris", 540, 510), "欧洲斯托克 50": ("ETXEUR", "Europe/Berlin", 540, 510),
      "英国富时 100": ("UKXGBP", "Europe/London", 480, 510), "日经 225": ("JPXJPY", "Asia/Tokyo", 540, 360), "恒生": ("HKXHKD", "Asia/Hong_Kong", 570, 390), "澳洲 200": ("AUXAUD", "Australia/Sydney", 600, 360)}


def raw(sym, tz, op):
    """→ 分钟线（t 换成当地时间）和离开盘几分钟。HistData 的时间戳 2018 年以前是纽约当地，2019 年起是伦敦减 5 小时。"""
    x = []
    for y in range(ALL[0], ALL[1] + 1):
        p = HD / f"{sym}_{y}.zip"
        if not p.exists(): continue
        z = zipfile.ZipFile(p); d = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), sep=";", header=None, names=list("tohlcv")); t = pd.to_datetime(d.t, format="%Y%m%d %H%M%S")
        u = t.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT") if y < 2019 else (t + pd.Timedelta(hours=5)).dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
        d["t"] = u.dt.tz_convert(tz).dt.tz_localize(None); x.append(d.dropna(subset=["t"]))
    d = pd.concat(x)
    return d, (d.t.dt.hour * 60 + d.t.dt.minute - op).to_numpy()


def clock(n):
    """时间戳核对：每天头一笔报价离现货开盘几分钟（年中位，和它差 3 分钟以内的天数占比）；每周波动最大的 5 分钟是不是现货开盘。"""
    sym, tz, op, _ = MK[n]; d, m = raw(sym, tz, op); k = (m >= -125) & (m < 125); d, m = d[k], m[k]; day = d.t.dt.normalize()
    head = pd.Series(m).groupby(day.to_numpy()).min(); mid = head.groupby(head.index.year).transform("median")
    five = ((d.h - d.l) / d.c).groupby([d.t.dt.to_period("W").to_numpy(), m]).mean().unstack().T.rolling(5).mean().T.shift(-4, axis=1); at = five.dropna(how="all").idxmax(axis=1)
    return n, pd.DataFrame({"头一笔离开盘": mid.groupby(mid.index.year).first(), "和它一样的天": ((head - mid).abs() <= 3).groupby(head.index.year).mean(), "开盘波动最大的周": (at.abs() <= 3).groupby([p.year for p in at.index]).mean()})


def grid(sym, tz, op, T):
    """→ 天 × T 分钟的开高低收、有没有报价、哪天算整天。"""
    f = HD / f"{sym}_local.pkl"
    if f.exists():
        return pd.read_pickle(f)
    d, m = raw(sym, tz, op); day = d.t.dt.normalize()
    ok = (m >= 0) & (m < T) & (day.dt.dayofweek < 5).to_numpy(); dd = pd.DatetimeIndex(sorted(day[ok].unique())); i = dd.get_indexer(day[ok])
    r = {k: np.full((len(dd), T), np.nan) for k in "ohlc"}
    for k in "ohlc":
        r[k][i, m[ok]] = d[k].to_numpy(float)[ok]
    got = ~np.isnan(r["c"]); c = pd.Series(r["c"].ravel()).ffill().to_numpy().reshape(-1, T); prev = np.c_[c[:, :1], c[:, :-1]]
    out = dict(O=r["o"], c=c, h=np.where(got, r["h"], prev), l=np.where(got, r["l"], prev), got=got, days=dd, full=(got.mean(1) >= .4) & got[:, :10].any(1) & got[:, -30:].any(1))
    pd.to_pickle(out, f)
    return out


def state(r, T, look=14, wide=1.0, vwap=True):
    """→ 每 5 分钟的原始方向（天 × 时刻），和每天该给的份量。look 回看几天，wide 边界几倍，vwap 破均价线走不走。"""
    c, full, n = r["c"], r["full"], len(r["days"]); at = np.arange(29, T - 5, 5)
    o0 = pd.DataFrame(r["O"]).bfill(axis=1).to_numpy()[:, 0]; ix = np.flatnonzero(full); cl = pd.Series(np.where(full, c[:, -1], np.nan))
    before = cl.shift().ffill().to_numpy(); before = np.where(np.isnan(before), o0, before)
    mv = pd.DataFrame(np.abs(c / o0[:, None] - 1)[ix]).rolling(look).mean().to_numpy().astype(np.float32); vv = pd.Series(c[ix, -1]).pct_change().rolling(14).std().to_numpy()
    last = np.searchsorted(ix, np.arange(n)) - 1; nz, vol = np.full((n, T), np.nan, np.float32), np.full(n, np.nan); nz[last >= 0] = mv[last[last >= 0]]; vol[last >= 0] = vv[last[last >= 0]]
    v = r["got"] * 1.0; vw = np.cumsum((r["h"] + r["l"] + c) / 3 * v, 1) / np.maximum(np.cumsum(v, 1), 1)
    up, dn = np.maximum(o0, before)[:, None] * (1 + wide * nz[:, at]), np.minimum(o0, before)[:, None] * (1 - wide * nz[:, at])
    if vwap: hi, lo = np.maximum(up, vw[:, at]), np.minimum(dn, vw[:, at])
    else: hi, lo = up, dn
    with np.errstate(invalid="ignore"):
        s = np.where(c[:, at] > hi, 1.0, np.where(c[:, at] < lo, -1.0, 0.0))
    s[~full] = 0
    return s, np.nan_to_num(np.minimum(.02 / vol, 2.0))


def rule(r, T, thr=.4, six=True, fixed=None, agree=None, **o):
    """在用的日内规则，一天 T 分钟。→ 每天毛、换手（占净值），满仓最多 2 倍。agree：另一个指数同一时刻的方向，不一样就空着。"""
    s, size = state(r, T, **o); at = np.arange(29, T - 5, 5); full, n = r["full"], len(r["days"])
    if agree is not None: s = np.where(s == agree, s, 0.0)
    W = (M.way(s) if six else s[:, np.arange(len(at)) // 6 * 6]).copy(); old = np.arange(T) - pd.DataFrame(np.where(r["got"], np.arange(float(T)), np.nan)).ffill(axis=1).to_numpy(); W[~(old[:, at] <= 5)] = np.nan
    if fixed: size = np.where(size > 0, fixed, 0.0)
    g, t = walkT(W, at, r["O"], r["c"], thr); k = full & (np.arange(n) >= 15)
    return pd.DataFrame({"毛": g * size, "换": t * size}, r["days"])[k]


@nb.njit(cache=True, nogil=True)
def walkT(W, at, O, C, thr):
    """cross.walk1 的写法，一天多少分钟都行。"""
    n, T = O.shape; g, t = np.zeros(n), np.zeros(n)
    for i in range(n):
        h, px, want, k, o0 = 0.0, np.nan, 0.0, 0, np.nan
        for m in range(T):
            if want != h and not np.isnan(O[i, m]):
                p = O[i, m]
                if np.isnan(o0): o0 = p
                if h != 0: g[i] += h * (p - px) / o0
                t[i] += abs(want - h); h, px = want, p
            if k < len(at) and m == at[k]:
                w = W[i, k]
                if not np.isnan(w) and (w == 0 or abs(w - h) >= thr - 1e-9): want = w
                k += 1
            if m == T - 2: want = 0.0
        if h != 0:
            g[i] += h * (C[i, T - 1] - px) / o0; t[i] += abs(h)
    return g, t


def one(n):
    r = grid(*MK[n]); return n, rule(r, MK[n][3])


if __name__ == "__main__":
    if sys.argv[1:] == ["clock"]:
        with ProcessPoolExecutor(3) as ex: got = dict(ex.map(clock, MK))
        t = pd.concat(got, names=["市场", "年"]); t.to_csv(RES / "十一戊_时间戳.csv", encoding="utf-8-sig"); print(t.unstack("市场").round(2).to_string()); raise SystemExit
    a = load(); b = rule({"O": a["raw_o"], "c": a["c"], "h": a["h"], "l": a["l"], "got": a["v"] > 0, "days": a["days"], "full": ~a["half"] & (a["bars"] > 380)}, 390); p = play_(a, "x", a["raw_o"]); j = b.index.intersection(p.index)
    gap = (b.loc[j] - p.loc[j]).abs().max().max(); print("自检：和 before2016 逐日最大差", gap, "天数", len(j), len(p)); assert gap < 1e-6
    with ProcessPoolExecutor(3) as ex: got = list(ex.map(one, MK))
    rows, yr = [], {}; T_ = lambda x: sh(x) * (len(x) / 252) ** .5
    for n, x in got:
        e = x.毛 - x.换 * 1e-4; y = e.groupby(e.index.year).sum(); y = y[e.groupby(e.index.year).size() > 60]; yr[n] = y; jj = x.index.intersection(p.index)
        rows.append({"市场": n, "天": len(x), "不算成本每年": x.毛.mean() * 252, "不算成本夏普": sh(x.毛), "不算成本 t": T_(x.毛), "扣 1bp 夏普": sh(e), "扣 2bp 夏普": sh(x.毛 - x.换 * 2e-4), "2010–2018 扣 1bp": sh(e[:"2018"]), "2019–2025 扣 1bp": sh(e["2019":]), "为正的年份": (y > 0).mean(), "每天换手": x.换.mean(), "和纳指日内相关": np.corrcoef(x.毛[jj], p.毛[jj])[0, 1]})
    t = pd.DataFrame(rows); t.to_csv(RES / "十一戊.csv", index=False, encoding="utf-8-sig"); print(t.round(3).to_string()); print("不算成本为正", (t.不算成本夏普 > 0).sum(), "/", len(t), "平均 t", round(t["不算成本 t"].mean(), 2))
    y = pd.DataFrame(yr); y.to_csv(RES / "十一戊_逐年.csv", encoding="utf-8-sig"); print(y.round(3).to_string())
    # 旁证（看完上面以后加的，不算及格线）：合起来有多大把握；恒生换不同成本
    g = {n: x for n, x in got}; asia, eu = ["日经 225", "恒生", "澳洲 200"], ["德国 DAX", "法国 CAC 40", "欧洲斯托克 50", "英国富时 100"]; rows = []
    for lab, c in (("八个等权", list(MK)), ("美国以外七个", asia + eu), ("亚太三个", asia), ("欧洲四个", eu)):
        x = pd.DataFrame({n: g[n].毛 for n in c}).mean(axis=1).dropna(); rows.append({"": lab + "（不算成本）", "每年": x.mean() * 252, "夏普": sh(x), "t": T_(x), "2010–2018 夏普": sh(x[:"2018"]), "2019–2025 夏普": sh(x["2019":])})
    for bp in (.5, .7, 1, 1.5, 2):
        x = g["恒生"].毛 - g["恒生"].换 * bp * 1e-4; rows.append({"": f"恒生，每边 {bp} 个基点", "每年": x.mean() * 252, "夏普": sh(x), "t": T_(x), "2010–2018 夏普": sh(x[:"2018"]), "2019–2025 夏普": sh(x["2019":])})
    z = pd.DataFrame(rows); z.to_csv(RES / "十一戊_旁证.csv", index=False, encoding="utf-8-sig"); print(z.round(3).to_string())
