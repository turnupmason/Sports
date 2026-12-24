"""第 5 节：每分钟净值、三种回撤、倍数和保证金两把尺子、15:51–15:59、五年抽样（含盘中）、税。约 1 分钟。
python3 s5_risk.py minute | mc | tax   （mc、tax 要先跑完 s4）"""
import sys

import numba as nb

from base import *  # noqa
from base import BP, E, K, M, VS, days, half, line, play, px, save

FEE = M.CFG["costs"]["sell_fee"]
# 券商接口 2026-12-24 只读查到的要求（/v2/assets）：TQQQ 多 75%、空 100%；QQQ、QQQM、SGOV 30%。初始按 50% 和维持两者取大。
MAINT = {"TQQQ": (.75, 1.0), "QQQ": (.30, .30), "QQQM": (.30, .30), "SGOV": (.30, .30)}
INIT = {k: tuple(max(x, .5) for x in v) for k, v in MAINT.items()}
clock = lambda ix, z: f"{ix[z // 391].date()} " + ("收盘" if z % 391 == 390 else f"{9 + (30 + z % 391) // 60:02d}:{(30 + z % 391) % 60:02d}")


def wide(T, mv):
    """每天 390 分钟加一个官方收盘。半日市 13:00 以后停住不算。"""
    v = mv.sum(2)
    v[half[K][: len(v)] if len(v) == K.sum() else half[days.get_indexer(T.index)], 210:] = np.nan
    return pd.DataFrame(np.c_[v, T.nav.to_numpy()]).ffill(axis=1).to_numpy()


def deep(w, ix):
    """→ 最大回撤和高点、低点、收复时刻"""
    q = np.r_[MONEY, w.ravel()]
    pk = np.maximum.accumulate(q)
    d = 1 - q / pk
    j = int(d.argmax())
    h = int(np.flatnonzero(q[:j + 1] == pk[j])[-1])
    back = np.flatnonzero(q[j:] >= pk[j])
    t = lambda z: "开始" if z == 0 else clock(ix, z - 1)
    return {"回撤": d[j], "高点": t(h), "高点净值": q[h], "低点": t(j), "低点净值": q[j], "收复": t(j + back[0]) if len(back) else "还没收复"}


def minute():
    rows, lev, brk, lad, mar = [], [], [], [], []
    for v in VS:
        s, tm = DAY(v), 1.0 if v == "A2用QQQ" else 3.0
        T, _, L, mv = play(v, log=True, keep=True)
        i, ix = days.get_indexer(T.index), T.index
        w = wide(T, mv)
        nv = mv.sum(2)
        c = np.full((1, 390), BP[s][0]); c[0, 381], c[0, 389] = BP[s][1], BP[s][2]
        x, y, b = mv[..., 0], mv[..., 1], mv[..., 2]
        cut = (np.abs(x) * c + y * BP["QQQM"][0] + b * BP["SGOV"][0]) * 1e-4 + (np.maximum(x, 0) + y + b) * FEE
        T2 = T.assign(nav=T.nav - (y[:, -1] * BP["QQQM"][0] + b[:, -1] * BP["SGOV"][0]) * 1e-4 - (y[:, -1] + b[:, -1]) * FEE)
        for n_, z in (("收盘净值", np.repeat(T.nav.to_numpy()[:, None], 391, 1)), ("每分钟按最后成交价估值", w), ("每分钟按马上全平算", wide(T2, np.stack([nv - cut, *[np.zeros_like(nv)] * 3], 2)))):
            g = deep(z, ix)
            if n_ == "收盘净值":
                g |= {k: g[k].split()[0] + " 收盘" for k in ("高点", "低点", "收复")}
            rows.append({"版本": v, "净值口径": n_, **g})
        # 最深的五次的回撤段（盘中口径）
        q = np.r_[MONEY, w.ravel()]
        pk = np.maximum.accumulate(q)
        seg = np.flatnonzero(np.r_[True, pk[1:] > pk[:-1]])
        dd = np.maximum.reduceat(1 - q / pk, seg)
        for r_, a in enumerate(np.argsort(dd)[::-1][:5]):
            h, e = seg[a], seg[a + 1] if a + 1 < len(seg) else len(q) - 1
            j = h + int(np.argmin(q[h:e + 1]))
            t = lambda z: "开始" if z == 0 else clock(ix, z - 1)
            lad.append({"版本": v, "第几深": r_ + 1, "跌幅": dd[a], "高点": t(h), "低点": t(j), "收复": t(e) if q[e] >= q[h] and a + 1 < len(seg) else "还没收复"})
        live = np.ones_like(nv, bool)
        live[half[i], 210:] = False
        gross = (np.abs(x) * tm + y) / nv
        chg = np.diff(np.c_[np.r_[MONEY, T.nav.to_numpy()[:-1]], nv], axis=1) / np.r_[MONEY, T.nav.to_numpy()[:-1]][:, None]
        late = np.zeros(390, bool); late[381:] = True
        for seg_, m in (("15:51–15:59", late), ("其余时间", ~late)):
            for lim in (1.90, 1.95, 2.0):
                over = (gross > lim) & live & m
                prev = np.c_[np.zeros(len(over), bool), over[:, :-1]]
                brk.append({"版本": v, "时段": seg_, "线": lim, "超线的分钟": int(over.sum()), "超线的天数": int(over.any(1).sum()), "超线期间的盈亏（占净值合计）": chg[prev & m].sum(), "超线期间最差一分钟": chg[prev & m].min() if (prev & m).any() else 0.0, "这段最高倍数": gross[:, m][live[:, m]].max()})
        # 估值新不新：手里有仓、那分钟却没成交
        O = [np.isnan(px(z)["o"][i]) for z in (s, "QQQM", "SGOV")]
        stale = [(o & (np.abs(p) > 0) & live).sum() / max(((np.abs(p) > 0) & live).sum(), 1) for o, p in zip(O, (x, y, b))]
        lowm = int(np.nanargmax(1 - q[1:] / pk[1:]))
        lev.append({"版本": v, "最大等效倍": gross[live].max(), "最高在": clock(ix, int(np.argmax(np.where(live, gross, 0)) // 390 * 391 + np.argmax(np.where(live, gross, 0)) % 390)), "超过1倍的天数": int(((gross > 1) & live).any(1).sum()), "超过1.9的天数": int(((gross > 1.9) & live).any(1).sum()), "平均等效倍": gross[live].mean(), "收盘平均倍": (y[:, -1] / nv[:, -1]).mean(),
                    f"日内腿那分钟没成交、沿用旧价的比例": stale[0], "QQQM 沿用旧价的比例": stale[1], "SGOV 沿用旧价的比例": stale[2], "最低点那分钟有没有用旧价": "有" if lowm % 391 < 390 and any(o[lowm // 391, lowm % 391] and p[lowm // 391, lowm % 391] != 0 for o, p in zip(O, (x, y, b))) else "没有"})
        # 保证金：和倍数分开看
        for n_, R in (("初始（开新仓要看它）", INIT), ("维持（低于它会被追缴）", MAINT)):
            need = (np.maximum(x, 0) * R[s][0] + np.maximum(-x, 0) * R[s][1] + y * R["QQQM"][0] + b * R["SGOV"][0])
            u = need / nv
            z = L[(L.状态 != 3) & (L.腿 < 2)]
            z = z[np.abs(z.原仓 + z.股数) > np.abs(z.原仓)]
            zi, zm = ix.get_indexer(z.日期), z.成交分钟.astype(int).to_numpy()
            bad = u[zi, zm] > 1
            mar.append({"版本": v, "哪种保证金": n_, "占净值最高": u[live].max(), "最高在": clock(ix, int(np.argmax(np.where(live, u, 0)) // 390 * 391 + np.argmax(np.where(live, u, 0)) % 390)), "缺口最大（占净值）": max(u[live].max() - 1, 0), "有缺口的分钟": int(((u > 1) & live).sum()), "有缺口的天数": int(((u > 1) & live).any(1).sum()), "其中在15:51以后的分钟": int(((u > 1) & live & late).sum()), "加仓单里成交后会超的": int(bad.sum()), "加仓单总数": len(z), "收盘时占净值最高": u[:, 389][~half[i]].max()})
    a = save(pd.DataFrame(rows), "s5_三种回撤"), save(pd.DataFrame(lev), "s5_倍数和旧价"), save(pd.DataFrame(brk), "s5_超限"), save(pd.DataFrame(mar), "s5_保证金"), save(pd.DataFrame(lad), "s5_最深五次")
    return a


def day4(T, mv):
    """每天四个数：最低、最高、当天内最大跌幅（都相对昨收）、收盘。盘中回撤只要这四个就和逐分钟完全一样。"""
    n0 = np.r_[MONEY, T.nav.to_numpy()[:-1]]
    z = np.c_[n0, wide(T, mv)] / n0[:, None]
    return np.c_[z.min(1), z.max(1), (1 - z / np.maximum.accumulate(z, 1)).max(1), z[:, -1]]


def own(v):
    """正式的真实报价成本（到达后第一个）。"""
    import s4_exec as X
    D = pd.read_parquet(OUT / "s4_逐单报价.parquet")
    s = DAY(v)
    return dict(cost=X.matrix(s, "到达后")[:2], bp=BP | {s: X.fallback(D, v, "到达后")})


@nb.njit(cache=True, parallel=True)
def five(d, D, bl, runs, seed):
    """d：天×4。→ 终值、收盘回撤、盘中回撤。所有版本同一个种子＝同一串日期。"""
    m, out = len(d), np.zeros((runs, 3))
    for k in nb.prange(runs):
        np.random.seed(seed + k)
        v = p1 = p2 = 1.0
        g1 = g2 = 0.0
        t = 0
        while t < D:
            j = np.random.randint(0, m)
            for h in range(min(bl, D - t)):
                i = (j + h) % m
                g2 = max(g2, max(1 - v * d[i, 0] / p2, d[i, 2]))
                p2 = max(p2, v * d[i, 1])
                v *= d[i, 3]
                p1 = max(p1, v); g1 = max(g1, 1 - v / p1)
            t += bl
        out[k] = v, g1, g2
    return out


def mc():
    import s3_short as S
    f = rf[K].to_numpy()
    rows = []

    def add(v, sc, d):
        o = five(d, 1260, 21, 50000, SEED)
        r = {"版本": v, "情景": sc, "年化P5": np.quantile(o[:, 0], .05) ** .2 - 1, "年化中位": np.median(o[:, 0]) ** .2 - 1, "期末亏本": (o[:, 0] < 1).mean(), "赚不过拿短债": (o[:, 0] < np.exp(np.log1p(f).mean() * 1260)).mean()}
        for n_, c in (("收盘", 1), ("盘中", 2)):
            r |= {f"{n_}·回撤中位": np.median(o[:, c]), f"{n_}·回撤P95": np.quantile(o[:, c], .95), **{f"{n_}·跌过{x:.0%}": (o[:, c] > x).mean() for x in (.10, .13, .15, .20)}}
        rows.append(r)
    half_ = lambda d: d - np.array([1, 1, 0, 1]) * .5 * (d[:, 3] - 1 - f).mean()
    for v in VS:
        def go(**o):
            T, _, mv = play(v, keep=True, **o)
            return day4(T, mv)
        a, q = go(), own(v)
        s = DAY(v)
        b = go(**q)
        add(v, "像历史一样（固定成本表）", a)
        add(v, "像历史一样（真实报价成本）", b)
        add(v, "超额减半（真实报价成本）", half_(b))
        z = dict(cost=tuple(x + 1e-4 for x in q["cost"]), bp=q["bp"] | {s: tuple(np.array(q["bp"][s]) + 1)})
        add(v, "真实报价再加 1bp", go(**z))
        add(v, "跌满一成限空", go(**q, ban=S.ssr(s)[0]))
        c = go(**q, ban=np.zeros(len(days)))
        add(v, "完全不许开空", c)
        add(v, "完全不许开空＋超额减半", half_(c))
    B = pd.read_parquet(OUT / "bench_daily.parquet")
    for k in B:
        r = B[k].to_numpy()
        d = np.c_[np.minimum(1, 1 + r), np.maximum(1, 1 + r), np.maximum(-r, 0), 1 + r]
        if k in ("一直拿 QQQ", "一直拿 SPY"):
            p = px(k[-3:])
            i = np.flatnonzero(K)
            z = np.c_[p["close"][i - 1] - p["div"][i], np.where(half[i][:, None] & (np.arange(390) >= 210), np.nan, p["c"][i]), p["close"][i]]
            z = pd.DataFrame(z).ffill(axis=1).to_numpy() / (p["close"][i - 1] - p["div"][i])[:, None]
            d = np.c_[z.min(1), z.max(1), (1 - z / np.maximum.accumulate(z, 1)).max(1), 1 + r]
        add(k, "像历史一样", d)
    t = pd.DataFrame(rows)
    t.loc[~t.版本.isin([*VS, "一直拿 QQQ", "一直拿 SPY"]), [c for c in t if c.startswith("盘中")]] = np.nan  # 没有分钟组合净值，不编
    a = t[(t.版本 == "七成A2") & t.情景.isin(["像历史一样（真实报价成本）", "超额减半（真实报价成本）"])]["盘中·跌过15%"].max()
    print("七成A2 盘中跌过 15%：", round(a, 4), "→", "低" if a < .10 else "中" if a <= .25 else "高")
    return save(t, "s5_五年抽样")


def tax():
    from tax_fix import Person, after, ledger
    import r_tax as R
    rows = []
    CASE = [(f, n) for f in (0, .10, .12, .22, .24, .32, .35, .37) for n in (False, True) if not (f < .22 and n)]
    for k in [*VS, *R.HOLD]:
        if k in VS:
            T, _, L = play(k, log=True, **own(k))
            b, m = ledger(T, L), len(T)
        else:
            b, m = R.books(k)
        pre = (b["nav"] / b["money"]) ** (252 / m) - 1
        for f, x in CASE:
            e = after(b, Person(fed=f, niit=x), m)
            rows.append({"策略": k, "联邦税率": f, "加3.8%投资税": x, "州税": .0575, "税前年化": pre, "税后年化": e[1], "税后终值": e[0], "累计交税": e[2], "标签": "压力假设（没有用户的收入和身份，全部档位都列）"})
    t = save(pd.DataFrame(rows), "s5_税")
    return t.pivot_table(index=["联邦税率", "加3.8%投资税"], columns="策略", values="税后年化", sort=False)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    o = {"minute": minute, "mc": mc, "tax": tax}[sys.argv[1]]()
    for x in o if isinstance(o, tuple) else (o,):
        print(x.round(4).T.to_string() if len(x) < 20 else x.round(4).to_string())
