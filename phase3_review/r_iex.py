"""第 3、9 项：历史信号用的是全市场分钟线，真机器人最近 15 分钟只看得到 IEX 一家交易所。这个差别平时多大、少赚多少。
规则、参数、价格、成本全不动，只把“判断时看到的分钟线”换成机器人真能看到的。约 1 分钟，要先跑 iex_get.py。"""
import copy
import pickle

import numpy as np
import pandas as pd

import boot
from boot import E, M
from iex_get import FILE

days, half, qbars = M.cal()
LAG = 15  # 第 m 分钟走完时，全市场线只到第 m-15 分钟
sig = M.ev.Sig()
mk, n = sig.mk, len(days)


def table():
    """IEX 的 天×390 表：高低收，没成交的分钟是 NaN，量是 0。"""
    r = pd.DataFrame([x for v in pickle.loads(FILE.read_bytes()).values() for x in v], columns=list("tohlcv")).drop_duplicates("t")
    t = pd.DatetimeIndex(pd.to_datetime(r.t, utc=True)).tz_convert("America/New_York")
    m = t.hour * 60 + t.minute - 570
    i = days.get_indexer(t.tz_localize(None).normalize())
    ok = (m >= 0) & (m < 390) & (i >= 0)
    out = {k: np.full((n, 390), np.nan) for k in "ohlc"} | {"v": np.zeros((n, 390))}
    for k in "ohlcv":
        out[k][i[ok], m[ok]] = r[k].to_numpy()[ok]
    return out


def seen(X, k, tail):
    """第 k 分钟这一份，最近 tail 分钟换成 IEX 时的方向（1、0、-1）。规则和 decide() 一样：收盘过沿、再过均价线。"""
    raw = pickle.loads((M.V1.CKPT / "market_QQQ.pkl").read_bytes())
    h, l, c, v = (raw[x].copy().astype(float) for x in "hlcv")
    a = max(k - tail + 1, 0)
    if tail:
        for z, y in ((h, "h"), (l, "l"), (c, "c")):
            z[:, a:k + 1] = X[y][:, a:k + 1]
        v[:, a:k + 1] = X["v"][:, a:k + 1]
    z = c[:, :k + 1]
    last = np.where(~np.isnan(z), np.arange(k + 1), 0).max(1)
    now = z[np.arange(n), last]
    p = np.nan_to_num((h + l + c)[:, :k + 1] / 3)
    w = np.where(np.isnan((h + l + c)[:, :k + 1]), 0, v[:, :k + 1])
    vw = (p * w).sum(1) / np.maximum(w.sum(1), 1)
    o0 = raw["o"][:, 0]
    pc = pd.Series(np.where(mk.full, mk.c[:, 389], np.nan), days).ffill().shift().to_numpy()  # 上个完整日的收盘
    sg = mk.noise(14)[:, k]
    up, dn = np.maximum(np.maximum(o0, pc) * (1 + sg), vw), np.minimum(np.minimum(o0, pc) * (1 - sg), vw)
    with np.errstate(invalid="ignore"):
        return np.where(now > up, 1.0, np.where(now < dn, -1.0, 0.0))


if __name__ == "__main__":
    X = table()
    base = sig.tranche()  # 天×72，引擎用的
    full = np.stack([seen(X, k, 0) for k in M.DEC], 1)
    ok = np.asarray(sig.full) & (np.nansum(X["v"], 1) > 0) & ~np.isnan(sig.mk.noise(14)[:, 200])
    print("我这样重算的全市场信号和引擎不同的格数", int((full[ok] != base[ok]).sum()), "/", full[ok].size)
    assert (full[ok] == base[ok]).mean() > .9999
    L = {j: np.stack([seen(X, k, LAG - 5 * j) for k in M.DEC], 1) for j in range(3)}  # 这一份是 0、5、10 分钟前定的，还有 15、10、5 根是 IEX 的
    K = len(M.DEC)
    real, live = np.zeros((n, K)), np.zeros((n, K))
    for j in range(6):
        a = L.get(j, base)
        real[:, j:] += base[:, :K - j] / 6
        live[:, j:] += a[:, :K - j] / 6
    S = pd.Index(days[ok])
    d = np.abs(live - real) > 1e-9
    fr = {"比较的天数": int(ok.sum()), "从": str(S[0].date()), "到": str(S[-1].date()), "判断次数": int(d[ok].size), "仓位判断不同的比例": d[ok].mean(), "当场那一份不同的比例": (L[0][ok] != base[ok]).mean(), "至少差一次的天数比例": d[ok].any(1).mean(), "差一次平均差几成满仓": np.abs(live - real)[ok][d[ok]].mean()}
    # 波段：15:50 那一口价换成 IEX 的
    sw = copy.copy(sig.sw)
    sw.memo = {}
    lv = np.asarray(sig.sw.live, float).copy()
    c = pd.DataFrame(X["c"][:, :381]).ffill(axis=1)[380].to_numpy()
    lv[sig.sw.k:] = np.where(ok & ~np.isnan(c), c, lv[sig.sw.k:])
    sw.live = pd.Series(lv, sig.sw.live.index)
    rules = lambda w: np.stack([w.cut(x) for x in (w.oversold(), w.drops(), w.macd(), w.above())], 1)
    s0 = M.signals("QQQ")
    r1 = rules(sw)
    assert np.array_equal(rules(sig.sw), s0["rules"])
    fr["波段投票不同的天数比例"] = (r1 != s0["rules"])[ok].any(1).mean()
    # 引擎里的 way 是“每次判断时要的方向”：直接给已经平均好的六份
    w0, w1 = real.copy(), np.where(ok[:, None], live, real)
    rows, D = [], {}
    st = str(S[0].date())
    for name, o in {"B+": {}, "A2": dict(thr=.4), "A2用QQQ": dict(thr=.4, legs={"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}), "七成A2": dict(thr=.4, f=[.7])}.items():
        for tag, way, rl in (("全市场分钟线（回测）", w0, s0["rules"]), ("机器人当时看得到的（最近 15 分钟只有 IEX）", w1, r1)):
            old = M.signals
            M.signals = lambda s, rl=rl: dict(old(s)) | {"rules": rl}
            try:
                T = E.run(["QQQ"], ways=[way], bp=E.measured(), start=st, **{"legs": E.FIRST} | o)[0]
            finally:
                M.signals = old
            q = E.stats(T.r, T)
            D[name, tag] = T.r
            rows.append({"版本": name, "信号用": tag, "区间": f"{st} 起", **{x: q[x] for x in ("年化", "回撤", "夏普")}, "最差一天": T.r.min()})
    from r_port import diff
    for i in range(0, len(rows), 2):
        a, b = rows[i]["版本"], [r["信号用"] for r in rows[i:i + 2]]
        rows[i + 1] |= diff(D[a, b[1]], D[a, b[0]]) | {"日收益相关": D[a, b[1]].corr(D[a, b[0]])}
    t = boot.save(pd.DataFrame(rows), "iex_effect")
    boot.save(pd.DataFrame([fr]), "iex_signal_diff")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(pd.Series(fr).to_string()); print(t.round(4).to_string())
    y = pd.DataFrame({"年": S.year, "差": d[ok].mean(1), "IEX占全市场量": (np.nansum(X["v"], 1) / np.nansum(pickle.loads((M.V1.CKPT / "market_QQQ.pkl").read_bytes())["v"], 1))[ok]}).groupby("年").mean()
    print(boot.save(y.reset_index(), "iex_by_year"))
