"""第 3 节：不许开空、跌满一成限空、随机没券、连续 5 天、高波动、各种故障；全部重跑整个引擎，不是在日收益上扣。
python3 s3_short.py fixed（约 20 秒）| random（约 5 分钟，3 核）| window（约 5 分钟）"""
import sys
from concurrent.futures import ProcessPoolExecutor

from base import *  # noqa
from base import E, K, M, VS, days, gap, half, line, play, save

n, KN = len(days), 71  # 全日历天数；每天 71 个判断时刻
rng = lambda *a: np.random.default_rng([SEED, *a])


def ssr(s):
    """201 规则：当天分钟最低价碰到前收的九成，下一分钟起到第二个交易日收盘不许新开空。→ 每天从第几分钟起不许"""
    t = M.table(s)
    lo, c = t["l"] * t["f"][:, None], t["close"]
    pre = np.r_[np.nan, c[:-1] * t["f"][1:] / t["f"][:-1]]  # 拆股那天把前收换成新股的价
    hit = lo <= .9 * pre[:, None]
    on = hit.any(1)
    return np.where(np.r_[False, on[:-1]], 0, np.where(on, hit.argmax(1) + 1, 390)), on


def high_vol():
    """昨天为止的 14 日日内波动高于此前全部历史的 90% 分位。引擎里的仓位＝min(2%÷波动, 2)，倒过来就是仓位低于 10% 分位。"""
    z = pd.Series(M.signals("QQQ")["size"], days).replace(0, np.nan)
    top = z.expanding(60).quantile(.1).shift()
    return np.where(z < top, 0, 390)


def ban_days(p, k):
    """随机没券：5 天一块往里填，直到占满 p。四个版本用同一份日期。"""
    ix = np.flatnonzero(K)
    g, off = rng(int(p * 100), k), np.zeros(len(ix), bool)
    while off.mean() < p:
        j = g.integers(0, len(ix) - 4)
        off[j:j + 5] = True
    out = np.full(n, 390)
    out[ix[off]] = 0
    return out


def cases(v):
    s = DAY(v)
    b5 = np.full(n, -1)
    for y in range(2016, 2027):
        ix = np.flatnonzero((days.year == y) & K & ~half)
        b5[rng(5, y).choice(ix, min(5, len(ix)), replace=False)] = rng(6, y).integers(30, 380)
    r = rng(7).random((n, KN))
    return {"3a 照原规则": {}, "3b 完全不许新开空": dict(ban=np.zeros(n)), f"3d 跌满一成限空（{s}）": dict(ban=ssr(s)[0]), "3g 高波动没券": dict(ban=high_vol()),
            "3h 反手只平不反": dict(noflip=True), "3h 每单最多那分钟量的万分之一，第 60 分钟起没券": dict(part=1e-4, ban=np.full(n, 60)), "3h 每单最多那分钟量的万分之一，不缺券（对照）": dict(part=1e-4), "3h 开空有 10% 被拒": dict(rej=(r < .1) * 1), "3h 开空有 10% 被拒，反手单连平多一起拒": dict(rej=(r < .1) * 2), "3h 每年 5 天被强制买回": dict(buyin=b5),
            "3h 每天预约费万分之 1": dict(locate=1e-4), "3h 15:59 全过夜、不收借券费": dict(dend=1), "3h 15:59 全过夜、借券年费 10%": dict(dend=1, borrow=.1)}


def fixed_one(v):
    rows, D = [], {}
    base = play(v)[0]
    n0 = base.nav.shift().fillna(1e4)
    for k, o in cases(v).items():
        T, _, L, mv = play(v, log=True, keep=True, **o)
        assert E.balance(T) < 1e-9 and ("dend" in o or (T.收盘残留日内倍 > 0).sum() == 0 or "part" in o), k  # 除了专门让它过夜的场景，15:59 必须平得掉
        d = {"版本": v, "场景": k, **line(T), **gap(v, T, mv), "空仓最大等效倍": T.空仓最大等效倍.max(), "不许新开空的天数": int((o["ban"][K] < 390).sum()) if "ban" in o else 0, "从多直接翻空的单数": int(((L.腿 == 0) & (L.原仓 > 0) & (L.原仓 + L.股数 < 0) & (L.状态 != 3)).sum()), "少赚的空头毛利（占净值合计）": (base.空头毛利 / n0).sum() - (T.空头毛利 / T.nav.shift().fillna(1e4)).sum(),
             "日内仓过夜的天数": int((T.收盘残留日内倍 > 0).sum()), "借券费＋预约费（占净值合计）": ((T.借券费 + T.预约费) / T.nav.shift().fillna(1e4)).sum(), "标签": "压力假设" if k[1] == "h" or k[1] == "g" else "模型"}
        rows.append(d)
        D[f"{v}|{k}"] = T.r
        if k.startswith(("3b", "3d")):
            a, b = REG["区间"]["最深一段"]
            d["2020-02-19 至 03-23 收益"] = (1 + T.r[a:b]).prod() - 1
    return rows, D


def fixed():
    with ProcessPoolExecutor(3) as p:
        got = list(p.map(fixed_one, VS))
    t = pd.DataFrame([r for g in got for r in g[0]])
    pd.DataFrame({k: r for g in got for k, r in g[1].items()}).to_parquet(OUT / "s3_daily.parquet")
    F = pd.read_parquet(OUT / "bench_daily.parquet")["三分之二QQQ＋短债"]
    s = E.stats(F)
    y = lambda a: (1 + F[a]).prod() - 1
    z = t[t.场景 == "3a 照原规则"].set_index("版本").年化
    q = t[t.场景 == "3b 完全不许新开空"].assign(**{"基准年化": s["年化"], "基准2018": y("2018"), "基准2022": y("2022")})
    q["剩下的超额占原来几成"] = (q.年化 - s["年化"]) / (q.版本.map(z) - s["年化"])
    q["严重依赖做空"] = np.where(q.剩下的超额占原来几成 < .5, "是", "否")
    q["熊年保护还在"] = np.where((q["2018"] > y("2018")) & (q["2022"] > y("2022")), "在", "不在")
    save(q[["版本", "年化", "夏普", "收盘回撤", "盘中回撤", "2018", "2022", "基准年化", "基准2018", "基准2022", "剩下的超额占原来几成", "严重依赖做空", "熊年保护还在"]], "s3_判断")
    sr = []
    for x in ("TQQQ", "QQQ"):
        b, on = ssr(x)
        g = pd.DataFrame({"触发": on[K], "受限": (on | (b < 390))[K]}, days[K])
        for a, h in [("全程", g), *[(str(k), h) for k, h in g.groupby(g.index.year)]]:
            sr.append({"代码": x, "年": a, "触发天数": int(h.触发.sum()), "受限天数": int(h.受限.sum())})
    save(pd.DataFrame(sr), "s3_跌满一成天数")
    return save(t, "s3_做空场景"), q


def random_one(a):
    p, ks = a
    rows = []
    for k in ks:
        b = ban_days(p, k)
        for v in VS:
            T = play(v, ban=b)[0]
            rows.append({"版本": v, "没券的日子": p, "条": k, **line(T)})
    return rows


def random():
    J = [(p, range(i, i + 25)) for p in (.05, .10, .25) for i in range(0, 1000, 25)]
    with ProcessPoolExecutor(3) as pool:
        t = pd.DataFrame([r for g in pool.map(random_one, J) for r in g])
    t.to_parquet(OUT / "s3_随机没券_全部.parquet")
    rows = []
    for (v, p), g in t.groupby(["版本", "没券的日子"], sort=False):
        rows.append({"版本": v, "没券的日子": p, "条数": len(g), **{f"{c}·{m}": f(g[c]) for c in ("年化", "夏普", "收盘回撤", "盘中回撤", "最差一天", "2018", "2020", "2022", "2026", "实际有空仓的天数", "空头毛利合计（占前一日净值）") for m, f in (("中位", np.median), ("P5", lambda x: np.quantile(x, .05)), ("P95", lambda x: np.quantile(x, .95)))}, "标签": "压力假设"})
    return save(pd.DataFrame(rows), "s3_随机没券")


def window_one(a):
    v, js = a
    rows, ix = [], np.flatnonzero(K)
    for j in js:
        b = np.full(n, 390)
        b[ix[j:j + 5]] = 0
        T = play(v, ban=b)[0]
        rows.append((v, str(days[ix[j]].date()), T.nav.iloc[-1], (1 - T.盘中最低 / T.盘中最高.cummax()).max(), (1 + T.r.iloc[j:j + 5]).prod() - 1))
    return rows


def window():
    m = int(K.sum())
    J = [(v, range(i, min(i + 60, m - 4))) for v in VS for i in range(0, m - 4, 60)]
    with ProcessPoolExecutor(3) as pool:
        t = pd.DataFrame([r for g in pool.map(window_one, J) for r in g], columns=["版本", "从哪天起连续5天没券", "终值", "盘中回撤", "那5天收益"])
    base = {v: play(v)[0] for v in VS}
    t["原来那5天收益"] = [(1 + base[v].r[d:].iloc[:5]).prod() - 1 for v, d in zip(t.版本, t.从哪天起连续5天没券)]
    t["那5天少赚"] = t.原来那5天收益 - t.那5天收益
    save(t, "s3_连续5天没券_全部")
    rows = []
    for v, g in t.groupby("版本", sort=False):
        w = g.loc[g.那5天少赚.idxmax()]
        rows.append({"版本": v, "窗口数": len(g), "最坏的5天": w.从哪天起连续5天没券, "最坏少赚": w.那5天少赚, "少赚P95": g.那5天少赚.quantile(.95), "平均少赚": g.那5天少赚.mean(), "没影响或反而多赚的窗口": (g.那5天少赚 <= 1e-9).mean(), "最深盘中回撤（任何窗口）": g.盘中回撤.max(), "原盘中回撤": (1 - base[v].盘中最低 / base[v].盘中最高.cummax()).max(), "标签": "压力假设"})
    return save(pd.DataFrame(rows), "s3_连续5天没券")


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
    if sys.argv[1] == "fixed":
        a, q = fixed()
        print(a[["版本", "场景", "年化", "夏普", "收盘回撤", "盘中回撤", "最差一天", "2018", "2020", "2022", "2026", "实际有空仓的天数", "不许新开空的天数", "日内仓过夜的天数", "少赚的空头毛利（占净值合计）"]].round(4).to_string())
        print(q.T.to_string())
    else:
        print({"random": random, "window": window}[sys.argv[1]]().round(4).T.to_string())
