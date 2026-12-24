"""第 4 节：每一单自己的真实报价、到达后逐笔、限量、延迟、撤单不明、隔夜拆分，A2 和 QQQ 成交版的配对比较。取数做完以后跑，约 1 分钟。
三样东西分开：历史报价和逐笔＝实测行情；按它们推出来的成交＝模型；模拟盘成交见 s6；真钱成交 0 单。"""
import json

import numba as nb

from base import *  # noqa
from base import BP, E, K, M, VS, days, gap, line, play, px, quotes, save

n = len(days)
LOT = lambda d: np.where(pd.to_datetime(d) >= "2025-11-03", 1, 100)  # 2025-11-03 起报价量按股，以前按手
BAD = set("TUZ47VCNRPWBMQHG9")  # 收盘价、均价、迟报、盘后之类，不算能吃到的成交
COL = {"目标时刻看得到的": "看得到", "到达后第一个": "到达后"}


def matrix(s, col):
    """→ (买, 卖) 每个时刻相对那分钟第一笔的成本（小数），(买, 卖) 对手盘股数；没有报价的留空。"""
    q = quotes()
    q = q[q.代码 == s]
    i, m = days.get_indexer(pd.to_datetime(q.日期)), q.分钟.astype(int).to_numpy()
    out = [np.full((n, 390), np.nan) for _ in range(4)]
    o = px(s)["o"][i, m]
    b, a, lot = q[f"{col}_买一"].to_numpy(float), q[f"{col}_卖一"].to_numpy(float), LOT(q.日期)
    for x, y in zip(out, (a / o - 1, 1 - b / o, q[f"{col}_卖量"] * lot, q[f"{col}_买量"] * lot)):
        x[i, m] = y
    return out


def ticks():
    f = M.US / "exec/trades.jsonl"
    out = {}
    for x in map(json.loads, open(f)) if f.exists() else ():
        for s in ("TQQQ", "QQQ"):
            y = [(z[1], z[2]) for z in x[s] if not BAD & set(z[3])]
            if y:
                out[s, x["d"], x["m"]] = np.array(y, float)
    return out


def tick_matrix(L, s, T):
    """按这个版本自己的股数，从到达那一刻起一笔一笔吃，吃够为止的均价。没有未来：只用到达以后的成交，够了就停。"""
    XB, XS = np.full((n, 390), np.nan), np.full((n, 390), np.nan)
    L = L[(L.腿 == 0) & (L.状态 != 3)]
    miss = 0
    for d, m, q, p in zip(L.日期, L.成交分钟.astype(int), L.股数, L.价):
        y = T.get((s, str(d.date()), m))
        if y is None:
            miss += 1
            continue
        c = np.minimum(np.cumsum(y[:, 1]), abs(q))
        w = np.diff(c, prepend=0)
        if c[-1] < abs(q):
            miss += 1
            continue
        i = days.get_loc(d)
        a = (w @ y[:, 0]) / abs(q) / p - 1
        (XB if q > 0 else XS)[i, m] = a if q > 0 else -a
    return XB, XS, miss


def kind(L):
    now, new = L.原仓, L.原仓 + L.股数
    return np.select([L.成交分钟 == 389, now * new < 0, (new.abs() < now.abs())], ["15:59 强平", "反手", "减仓、平仓"], "开仓、加仓")


def coverage():
    """覆盖率、价差、报价年龄、等了多久、深度，按年份、买卖、时段、单子类型分开；按成交美元加权。"""
    q, rows, det = quotes(), [], []
    old = set(pd.read_csv(M.US / "phase3_review_quotes.csv", usecols=["键"]).键)
    for v in VS:
        T, _, L = play(v, log=True)
        L = L[(L.腿 == 0) & (L.状态 != 3)].copy()
        L["类"], L["金额"], L["年"] = kind(L), L.股数.abs() * L.价, L.日期.dt.year.astype(str)
        L["占净值"] = L.金额 / T.nav.shift().fillna(1e4).reindex(L.日期).to_numpy()
        L["边"] = np.where(L.股数 > 0, "买", "卖")
        L["时段"] = np.select([L.成交分钟 == 389, L.成交分钟 >= 330, L.成交分钟 < 60], ["15:59", "15:00–15:58", "10:00–10:30"], "10:30–15:00")
        L["键"] = L.代码 + "-" + L.日期.dt.strftime("%Y-%m-%d") + "-" + L.成交分钟.astype(int).astype(str)
        x = L.merge(q.drop(columns=["代码", "日期", "分钟"]), on="键", how="left")
        g, lot = np.sign(x.股数), LOT(x.日期)
        x["旧样本里有"] = x.键.isin(old)
        for n_, c in COL.items():
            b, a = x[f"{c}_买一"], x[f"{c}_卖一"]
            x[f"半价差bp·{c}"] = (a - b) / (a + b) * 1e4
            x[f"成本bp·{c}"] = np.where(g > 0, a / x.价 - 1, 1 - b / x.价) * 1e4
            x[f"对手量·{c}"] = np.where(g > 0, x[f"{c}_卖量"], x[f"{c}_买量"]) * lot
        x["版本"] = v
        det.append(x[["版本", "代码", "日期", "判断分钟", "成交分钟", "类", "边", "时段", "股数", "价", "金额", "占净值", "占那分钟成交量", "旧样本里有", "看得到_已过秒", "到达后_等了秒"] + [f"{k}·{c}" for c in COL.values() for k in ("半价差bp", "成本bp", "对手量")]] if "占那分钟成交量" in x else x.assign(占那分钟成交量=x.股数.abs() / x.那分钟成交量.clip(lower=1))[["版本", "代码", "日期", "判断分钟", "成交分钟", "类", "边", "时段", "股数", "价", "金额", "占净值", "占那分钟成交量", "旧样本里有", "看得到_已过秒", "到达后_等了秒"] + [f"{k}·{c}" for c in COL.values() for k in ("半价差bp", "成本bp", "对手量")]])
    D = pd.concat(det)
    D.to_parquet(OUT / "s4_逐单报价.parquet")

    def one(v, by, k, y):
        w = lambda c, z=None: np.average(y[c].dropna(), weights=y.金额[y[c].notna()]) if y[c].notna().any() else np.nan
        ok = y["成本bp·到达后"].notna()
        return {"版本": v, "分法": by, "组": k, "单数": len(y), "旧样本覆盖": y.旧样本里有.mean(), "现在覆盖": ok.mean(), "覆盖（按美元）": y.金额[ok].sum() / y.金额.sum(), "成本bp·看得到": w("成本bp·看得到"), "成本bp·到达后": w("成本bp·到达后"), "半价差bp·到达后": w("半价差bp·到达后"), "报价年龄中位秒": y.看得到_已过秒.median(), "报价年龄P95秒": y.看得到_已过秒.quantile(.95), "到达后等了中位秒": y.到达后_等了秒.median(), "等了P95秒": y.到达后_等了秒.quantile(.95),
                "单子占那分钟成交量P95": y.占那分钟成交量.quantile(.95), "最大占比": y.占那分钟成交量.max(), "超过5%的单": int((y.占那分钟成交量 > .05).sum()), "超过1%的单": int((y.占那分钟成交量 > .01).sum()), "单子比显示的对手量大": (y.股数.abs() > y["对手量·到达后"])[ok].mean() if ok.any() else np.nan, "单子占对手量中位": (y.股数.abs() / y["对手量·到达后"])[ok].median()}
    for v, y in D.groupby("版本", sort=False):
        rows.append(one(v, "全部", "全部", y))
        for by in ("年", "边", "时段", "类"):
            z = y.日期.dt.year.astype(str) if by == "年" else y[by]
            rows += [one(v, by, k, h) for k, h in y.groupby(z)]
    cov = save(pd.DataFrame(rows), "s4_覆盖和成本")
    # A2 的旧样本是借 B+ 的下单时刻碰巧对上的：和后来补齐的比，有没有偏
    bias, g = [], np.random.default_rng(SEED)
    for v in VS:
        y = D[(D.版本 == v) & (D.类 != "15:59 强平") & D["成本bp·到达后"].notna()]
        a, b = y[y.旧样本里有], y[~y.旧样本里有]
        if len(a) and len(b):
            f = lambda z, c: (z[c] * z.占净值).groupby(z.日期).sum().to_numpy(), lambda z: z.占净值.groupby(z.日期).sum().to_numpy()
            r = {"版本": v, "旧样本单数": len(a), "旧样本占比": len(a) / len(D[(D.版本 == v) & (D.类 != "15:59 强平")]), "补进来的单数": len(b)}
            for c in COL.values():
                (na, da), (nb_, db) = [(f[0](z, f"成本bp·{c}"), f[1](z)) for z in (a, b)]
                ia, ib = g.integers(0, len(da), (5000, len(da))), g.integers(0, len(db), (5000, len(db)))
                dif = na[ia].sum(1) / da[ia].sum(1) - nb_[ib].sum(1) / db[ib].sum(1)
                r |= {f"旧样本成本bp·{c}": na.sum() / da.sum(), f"补进来的成本bp·{c}": nb_.sum() / db.sum(), f"差95%低·{c}": np.quantile(dif, .025), f"差95%高·{c}": np.quantile(dif, .975)}
            bias.append(r)
    return cov, save(pd.DataFrame(bias), "s4_旧样本有没有偏"), D


def fallback(D, v, c):
    """没有报价的那几单用这个版本自己样本的平均成本（按占净值加权），15:59 单独算。"""
    y = D[(D.版本 == v) & D[f"成本bp·{c}"].notna()]
    f = lambda z: np.average(z[f"成本bp·{c}"], weights=z.占净值) if len(z) else np.nan
    return (f(y[y.类 != "15:59 强平"]),) * 2 + (f(y[y.类 == "15:59 强平"]),)


def runs(D):
    TK, rows, R, extra = ticks(), [], {}, []
    n0 = lambda T: T.nav.shift().fillna(1e4)
    for v in VS:
        s = DAY(v)
        T0, _, L0 = play(v, log=True)
        X = {k: matrix(s, c) for k, c in COL.items()}
        own = {k: BP | {s: fallback(D, v, c)} for k, c in COL.items()}
        C = {"固定成本表（旧主检验）": {}, **{f"自己每一单的真实报价：{k}": dict(cost=X[k][:2], bp=own[k]) for k in COL}}
        tb, ts, miss = tick_matrix(L0, s, TK)
        if TK:
            C["到达后真实逐笔，吃到够量"] = dict(cost=(tb, ts), bp=own["到达后第一个"])
            extra.append({"版本": v, "日内单": int(((L0.腿 == 0) & (L0.状态 != 3)).sum()), "逐笔里没有或 200 笔还不够吃的": miss})
        A = C["自己每一单的真实报价：到达后第一个"]
        S = C | {"限量：每单不超过那分钟的 5%": A | dict(part=.05), "限量：不超过 1%": A | dict(part=.01), "限量：只吃显示的那一档": A | dict(depth=X["到达后第一个"][2:]), "延迟：所有时段都晚 1 分钟": A | dict(delay=1), "延迟：只有 15:59 晚 1 分钟（当天没平掉，过夜）": A | dict(dend=1),
                 "撤单回报慢 10 分钟、限量 1%，第二天开盘前对完账": A | dict(cxl=10, part=.01), "同上，第二天 30 分钟后才对完账": A | dict(cxl=10, recon=30, part=.01)}
        for k, o in S.items():
            T, _, L, mv = play(v, log=True, keep=True, **o)
            R[v, k] = T
            x = L[(L.腿 == 0) & (L.状态 != 3)]
            rows.append({"版本": v, "情形": k, **line(T), **gap(v, T, mv), "滑点一年占净值": (T.滑点 / n0(T)).mean() * 252, "规费一年占净值": (T.规费 / n0(T)).mean() * 252, "日内单数": len(x), "只成交一部分的单": int((L.状态 == 1).sum()), "收盘作废的单": int((L.状态 == 3).sum()), "日内仓过夜的天数": int((T.收盘残留日内倍 > 0).sum()), "终态不明的天数": int((T.终态不明 > 0).sum()), "标签": "模型"})
    pd.DataFrame({f"{a}|{b}": T.r for (a, b), T in R.items()}).to_parquet(OUT / "s4_daily.parquet")
    save(pd.DataFrame(extra), "s4_逐笔缺口")
    return save(pd.DataFrame(rows), "s4_撮合场景"), R


@nb.njit(cache=True)
def blocks(a, b, f, bl, runs, seed):
    """同一天配对的整块重抽。→ 年化差、夏普差"""
    np.random.seed(seed)
    m, out = len(a), np.zeros((runs, 2))
    for k in range(runs):
        la = lb = sa = sb = qa = qb = 0.0
        t = 0
        while t < m:
            j = np.random.randint(0, m)
            for h in range(min(bl, m - t)):
                i = (j + h) % m
                x, y = a[i] - f[i], b[i] - f[i]
                la += np.log1p(a[i]); lb += np.log1p(b[i])
                sa += x; sb += y; qa += x * x; qb += y * y
            t += bl
        va, vb = qa / m - (sa / m) ** 2, qb / m - (sb / m) ** 2
        out[k, 0] = np.exp(la / m * 252) - np.exp(lb / m * 252)
        out[k, 1] = (sa / m / va ** .5 - sb / m / vb ** .5) * 252 ** .5
    return out


def versus(D):
    """A2 减 A2用QQQ。每一单都是自己的真实报价，所以报价误差已经跟着日期一起重抽。"""
    X = {(s, k): matrix(s, c) for s in ("TQQQ", "QQQ") for k, c in COL.items()}
    f = rf[K].to_numpy()
    rows, be = [], []
    y = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
    sh = lambda r: (r - f).mean() / (r - f).std() * 252 ** .5
    for k, c in COL.items():
        fa, fb = fallback(D, "A2", c), fallback(D, "A2用QQQ", c)

        def run(v, more):
            s = DAY(v)
            z = more * 1e-4
            return play(v, cost=(X[s, k][0] + z, X[s, k][1] + z), bp=BP | {s: tuple(np.array(fa if s == "TQQQ" else fb) + more)})[0]
        d0 = run("A2用QQQ", 0)
        for more in (0, *REG["场景"]["4 撮合"]["A2减QQQ成交版"]["TQQQ 每边多付"]):
            a = run("A2", more)
            for tag, d in (("QQQ 不变", d0), ("QQQ 同步多付", run("A2用QQQ", more))) if more else (("", d0),):
                for bl in (5, 21, 63):
                    o = blocks(a.r.to_numpy(), d.r.to_numpy(), f, bl, 20000, SEED + bl)
                    rows.append({"报价": k, "TQQQ 每边多付bp": more, "QQQ": tag, "块": bl, "A2 年化": y(a.r), "QQQ成交版年化": y(d.r), "年化差": y(a.r) - y(d.r), "年化差95%低": np.quantile(o[:, 0], .025), "年化差95%高": np.quantile(o[:, 0], .975), "夏普差": sh(a.r) - sh(d.r), "夏普差95%低": np.quantile(o[:, 1], .025), "夏普差95%高": np.quantile(o[:, 1], .975), "A2 更好的比例": (o[:, 0] > 0).mean()})
        a0 = run("A2", 0)
        gap = y(a0.r) - y(d0.r)
        turn = (a0.日内成交额 / a0.nav.shift().fillna(1e4)).mean() * 252
        lo, hi = -5.0, 5.0
        for _ in range(18):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if y(run("A2", m).r) > y(d0.r) else (lo, m)
        # 只重抽报价成本：按日整块，看两边一年成本差多少
        cst = [(T.滑点 / T.nav.shift().fillna(1e4)).to_numpy() for T in (a0, d0)]
        g = np.random.default_rng(SEED)
        ix = g.integers(0, len(f), (5000, len(f)))
        w = (cst[0] - cst[1])[ix].mean(1) * 252
        be.append({"报价": k, "年化差": gap, "TQQQ 日内一年成交额是净值几倍": turn, "成交量不变时的平衡点bp": gap / (1 + y(a0.r)) / turn * 1e4, "整个引擎重跑的平衡点bp": lo, "A2 日内以外都相同时的滑点一年多付": (cst[0] - cst[1]).mean() * 252, "滑点差95%低": np.quantile(w, .025), "滑点差95%高": np.quantile(w, .975)})
    t, b = save(pd.DataFrame(rows), "s4_A2减QQQ成交版"), save(pd.DataFrame(be), "s4_平衡点")
    return t, b


def overnight():
    """波段仓隔夜的真盈亏（昨收到今天第一笔）和开盘后第一分钟的盈亏分开。"""
    rows = []
    for v in VS:
        T, _, _, mv = play(v, log=True, keep=True)
        i = days.get_indexer(T.index)
        p = px("QQQM")
        q = np.r_[0, mv[:-1, 389, 1] / np.nan_to_num(p["c"][i[:-1], 389], nan=1)]
        o = pd.DataFrame(p["o"][i]).bfill(axis=1)[0].to_numpy()
        pre = np.r_[np.nan, p["close"][i[:-1]]]
        n0 = T.nav.shift().fillna(1e4).to_numpy()
        night = q * (o + p["div"][i] - pre) / n0
        first = q * (p["c"][i, 0] - o) / n0
        rows.append({"版本": v, "隔夜一年合计": np.nansum(night) / len(T) * 252, "隔夜最差": np.nanmin(night), "最差那天": str(T.index[np.nanargmin(night)].date()), "开盘第一分钟一年合计": np.nansum(first) / len(T) * 252, "第一分钟最差": np.nanmin(first), "旧表把两段合在一起的最差": T.隔夜盈亏.min()})
    return save(pd.DataFrame(rows), "s4_隔夜拆分")


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
    cov, bias, D = coverage()
    print(cov[cov.分法.isin(["全部", "类"])].round(3).T.to_string(), "\n", bias.round(3).T.to_string())
    t, R = runs(D)
    print(t[["版本", "情形", "年化", "夏普", "收盘回撤", "盘中回撤", "滑点一年占净值", "日内单数", "只成交一部分的单", "收盘作废的单", "日内仓过夜的天数", "终态不明的天数"]].round(4).to_string())
    a, b = versus(D)
    print(a.round(4).to_string(), "\n", b.round(4).T.to_string())
    print(overnight().round(4).to_string())
