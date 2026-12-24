"""第 1、2 节：基线复现、多空账、成立前的单逐笔溯源、换成真能买的重放、2021 重开与切片、2020 年那一跌、长历史波段的严格滞后。约 40 秒。"""
from base import *  # noqa
from base import E, K, M, Q, RUN, VS, days, line, play, px, save
import r_main as OLD

main = pd.read_parquet(ROOT / "phase3_review/results/main_daily.parquet")  # 同名 csv 只留了 8 位小数，比不到 1e-9
SW, SB = M.PROXY["QQQM"][1], M.PROXY["SGOV"][1]
GO = {"QQQM": ("QQQ", "2020-10-13", SW), "SGOV": ("BIL", "2020-05-28", SB)}  # 首个交易日、用自己行情的第一天


def baseline():
    rows, led, att = [], [], []
    B = {"只拿短债": E.hold("SGOV"), "一直拿 SPY": E.hold("SPY"), "六四": OLD.mix({"SPY": .6, "IEF": .4}), "三分之二QQQ＋短债": OLD.mix({"QQQ": 2 / 3, "SGOV": 1 / 3}), "一直拿 QQQ": E.hold("QQQ"), "四成QQQ＋短债（只作描述）": OLD.mix({"QQQ": .4, "SGOV": .6})}
    for v in VS:
        T = play(v)[0]
        gap = (T.r - main[v]).abs()
        rows.append({"谁": v, "和旧复核逐日最大差": gap.max(), "第一处不同": "没有" if gap.max() <= 1e-9 else str(gap[gap > 1e-9].index[0].date()), "账目误差": E.balance(T), **line(T)})
        n0 = T.nav.shift().fillna(1e4)
        led.append(T[["nav", "r", "多头毛利", "空头毛利", "多头成本", "空头成本", "波段毛利", "波段成本", "短债毛利", "短债分红", "分红", "利息", "滑点", "规费", "有空仓的分钟", "空仓最大等效倍", "盘中最低", "盘中最高", "最大等效倍", "收盘残留日内倍"]].assign(版本=v))
        sh = T.有空仓的分钟 > 0
        for n, r in {"原来": T.r, "静态：有空仓的日子，只扣掉空头毛利、加回空头成本": T.r - (T.空头毛利 - T.空头成本) / n0, "静态：反过来只扣掉多头": T.r - (T.多头毛利 - T.多头成本) / n0}.items():
            s = E.stats(r)
            g = lambda y: (1 + r[y]).prod() - 1
            att.append({"版本": v, "算法": n, "有空仓的天数": int(sh.sum()), "年化": s["年化"], "夏普": s["夏普"], "收盘回撤": s["回撤"], "2018": g("2018"), "2020": g("2020"), "2022": g("2022"), "2026": g("2026")})
    for k, r in B.items():
        r = r[FULL:END]
        s = E.stats(r)
        g = lambda y: (1 + r[y]).prod() - 1
        rows.append({"谁": k, "年化": s["年化"], "波动": s["波动"], "夏普": s["夏普"], "收盘回撤": s["回撤"], "最差一天": r.min(), "2018": g("2018"), "2020": g("2020"), "2022": g("2022"), "2026": g("2026")})
    pd.DataFrame({k: r[FULL:END] for k, r in B.items()}).to_parquet(OUT / "bench_daily.parquet")
    pd.concat(led).to_parquet(OUT / "ledger_daily.parquet")
    return save(pd.DataFrame(rows), "s1_基线"), save(pd.DataFrame(att), "s3_多空静态归因")


def trace():
    """成立前标着 QQQM、SGOV 的每一单：真实来源、能不能买、价格怎么换算的。"""
    rows, tot = [], []
    raw = {"QQQM": px("QQQ"), "SGOV": px("BIL")}
    for v in VS:
        L = play(v, log=True)[2]
        L = L[L.腿 > 0]
        for s, (src, first, own) in GO.items():
            x = L[(L.代码 == s) & (L.日期 < own)]
            i, m = days.get_indexer(x.日期), x.成交分钟.clip(upper=389).astype(int)
            k = px(s)["o"][i, m] / raw[s]["o"][i, m]
            y = pd.DataFrame({"版本": v, "日期": x.日期, "成交分钟": x.成交分钟, "报告里的代码": s, "真实价格来源": src, "当天能买到": np.where(x.日期 >= first, "能（首日，但仍用了代理价）", "不能，还没上市"), "买卖": np.where(x.股数 > 0, "买", "卖"), "股数": x.股数.abs(), "来源当天真实价": raw[s]["o"][i, m], "换算倍数": k, "换算后的价": x.价, "成交量来源": src, "那分钟成交量": raw[s]["v"][i, m], "每边成本bp": BP[s][0], "状态": x.状态.map({0: "全部成交", 1: "部分成交", 3: "收盘作废", 4: "次日补平"}), "标签": "模型（代理行情，不是真实成交）"})
            rows.append(y)
            tot.append({"版本": v, "代码": s, "首个交易日": first, "首日以前的单": int((x.日期 < first).sum()), "首日以前标成全部成交的": int(((x.日期 < first) & (x.状态 == 0)).sum()), "用代理价的单（含首日）": len(x), "占这只基金全部单": len(x) / (L.代码 == s).sum(), "换算倍数": "、".join(f"{z:.4f}" for z in sorted(set(np.round(k[~np.isnan(k)], 4)))), "倍数说明": "一直不变" if np.nanstd(k) < 1e-9 else "变过一次：BIL 在 2017-11-30 两股并一股"})
    save(pd.concat(rows), "s2_成立前逐单溯源")
    # 接缝：代理价换成自己的价那天，有没有不该有的跳
    seam = []
    for s, (src, first, own) in GO.items():
        i = days.get_loc(pd.Timestamp(own))
        a, b = px(s), raw[s]
        first_o = lambda p: p["o"][i][~np.isnan(p["o"][i])][0]
        seam.append({"代码": s, "接缝那天": own, "自己隔夜涨跌": first_o(a) / a["close"][i - 1] - 1, "来源隔夜涨跌": first_o(b) / b["close"][i - 1] - 1, "成立前一年代理的日收益和来源最大差": np.abs((a["close"][1:i] * 1 + a["div"][1:i]) / a["close"][:i - 1] - (b["close"][1:i] * b["ratio"][1:i] + b["div"][1:i]) / b["close"][:i - 1]).max(), "代理期的现金、融资": "和正式期一样：借款 6.75%÷360；代理期没有单收换基金的成本"})
    return save(pd.DataFrame(tot), "s2_成立前汇总"), save(pd.DataFrame(seam), "s2_接缝")


CO = {"2a 原代理": {}, "2b 真能买的（现金按国债利率）": dict(real="国债"), "2c 真能买的（现金 0%）": dict(real="零"), "2d 真能买的（闲钱买 BIL）": dict(real="BIL")}


def replay():
    rows, path = [], []
    a, b = REG["区间"]["最深一段"]
    for v in VS:
        for k, o in CO.items():
            T, _, L, mv = play(v, log=True, keep=True, **o)
            nv = pd.DataFrame(mv.sum(2), T.index)
            w = nv.loc[a:b]
            q = w.to_numpy().ravel()
            j = int(np.argmin(q / np.maximum.accumulate(q)))
            h = int(np.argmax(q[:j + 1]))
            at = lambda z: f"{w.index[z // 390].date()} {9 + (30 + z % 390) // 60:02d}:{(30 + z % 390) % 60:02d}"
            rows.append({"版本": v, "列": k, **line(T), "换基金成本（美元）": T.换基金成本.sum(), "2020 那段：高点": at(h), "高点净值": q[h], "低点": at(j), "低点净值": q[j], "那段跌幅": 1 - q[j] / q[h], "2020-02-19 至 03-23 收益": (1 + T.r[a:b]).prod() - 1, "单数": len(L)})
            path.append(T.r.rename(f"{v}|{k}"))
        T = play(v, start=REG["区间"]["重开"][0])[0]
        rows.append({"版本": v, "列": "2e 2021 年第一天空仓重开", **line(T)})
        r = play(v)[0].loc[REG["区间"]["重开"][0]:]
        s = E.stats(r.r)
        rows.append({"版本": v, "列": "2f 原路径 2021 起的切片", "年化": s["年化"], "波动": s["波动"], "夏普": s["夏普"], "收盘回撤": s["回撤"], "盘中回撤": (1 - r.盘中最低 / r.盘中最高.cummax()).max(), "最差一天": r.r.min(), "2022": (1 + r.r["2022"]).prod() - 1, "2026": (1 + r.r["2026"]).prod() - 1})
    t = pd.DataFrame(rows)
    z = t[t.列.str[:2] == "2a"].set_index("版本")
    for c in ("年化", "收盘回撤", "盘中回撤"):
        t[f"{c}比原代理多"] = t[c] - t.版本.map(z[c])
    ok = (t.年化比原代理多.abs() < .005) & (t.收盘回撤比原代理多.abs() < .005) & (t.盘中回撤比原代理多.abs() < .005)
    t["判断"] = np.where(t.列.str[:2].isin(["2b", "2c", "2d"]), np.where(ok, "影响小", "影响明显"), "")
    pd.concat(path, axis=1).to_parquet(OUT / "s2_daily.parquet")
    return save(t, "s2_真能买的重放")


def long_swing():
    """收盘算出信号，当天那个收盘价已经买不到；严格的做法是下一个收盘才成交。指数没有分红、没有费用，所以叫“指数替代”。"""
    p = M.V1.index_history()[:END]
    s = M.V1.Swing.__new__(M.V1.Swing)
    s.c = s.live = p
    s.days, s.k, s.memo = p.index, 0, {}
    v = pd.Series(np.mean([np.nan_to_num(x) for x in (s.oversold(), s.drops(), s.macd(), s.above())], axis=0) * 1.5, p.index)
    y = pd.to_numeric(pd.read_csv(ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(p.index, method="ffill").shift().bfill() / 100 / 252
    h, D = p.pct_change().fillna(0), {}
    for n, k in (("原做法：同一个收盘价成交（做不到）", 1), ("严格滞后：下一个收盘才成交", 2)):
        w = v.shift(k).fillna(0)
        D[n] = w * h + (1 - w).clip(lower=0) * y - (w - 1).clip(lower=0) * (y + .025 / 252) - w.diff().abs().fillna(0) * 1e-4
    D["一直拿纳指100（不含分红）"] = h
    D = pd.DataFrame(D)["1987":]
    rows = []
    for n, a, b in (("1987–1999", "1987", "1999"), ("2000–2009", "2000", "2009"), ("2000–2002", "2000", "2002"), ("2008", "2008", "2008"), ("2010–2015", "2010", "2015"), ("2016–2026", "2016", "2026"), ("1987–2026", "1987", "2026")):
        for k in D:
            r = D[k][a:b]
            e = (1 + r).cumprod()
            x = r - y.reindex(r.index)
            rows.append({"时段": n, "做法": k, "年化": e.iloc[-1] ** (252 / len(r)) - 1, "最大回撤": (1 - e / e.cummax().clip(lower=1)).max(), "夏普": x.mean() / x.std() * 252 ** .5, "标签": "模型（指数替代，不是 ETF 实绩）"})
    return save(pd.DataFrame(rows), "s2_长历史波段")


def knowable():
    """正式回测里波段信号用的是 15:51 看得到的价，下一分钟才成交。和“等收盘再算”差几天？"""
    s = M.signals("QQQ")
    live = s["rules"].mean(1)[K]
    p = pd.Series(px("QQQ")["close"], days)
    hist = M.V1.index_history()
    old = hist[:str(days[0] - pd.Timedelta(days=1))] * p.iloc[0] / hist.reindex([days[0]], method="ffill").iloc[0]
    w = M.V1.Swing.__new__(M.V1.Swing)
    w.c = w.live = pd.concat([old, p])
    w.days, w.k, w.memo = days, len(old), {}
    end = np.mean([np.nan_to_num(x) for x in (w.oversold(), w.drops(), w.macd(), w.above())], axis=0)[len(old):][K]
    d = live != end
    return save(pd.DataFrame([{"交易日": int(K.sum()), "15:51 的信号和收盘后才知道的信号不同的天数": int(d.sum()), "比例": d.mean(), "说明": "正式回测用 15:51 的，单子 15:52 起成交，没有用收盘价"}]), "s2_信号何时可知")


def fill_points():
    """有分钟行情的 2016–2026：同一套 15:51 信号，只改在哪个时点成交，看晚一点差多少。只有波段腿，每边 1bp。"""
    s = M.signals("QQQ")
    v = np.where(s["stale380"], np.nan, s["rules"].mean(1)) * 1.5
    v = pd.Series(v).ffill().fillna(0).to_numpy()
    p, one = px("QQQ"), lambda x: pd.DataFrame(x).bfill(axis=1).to_numpy()
    o, c = one(p["o"])[:, 0], p["close"]
    at = p["o"][:, 381].copy()
    at[np.isnan(at)] = c[np.isnan(at)]  # 半日市没有 15:52，用收盘
    P = {"15:52 成交（正式回测的做法）": (at, 1), "同一天收盘价": (c, 1), "第二天开盘": (o, 2), "第二天收盘": (c, 2)}
    f = rf.to_numpy()
    rows = []
    for n, (x, lag) in P.items():
        r = np.r_[0, (x[1:] + p["div"][1:]) / x[:-1] - 1]
        w = np.r_[np.zeros(lag), v[:-lag]]
        y = w * r + np.maximum(1 - w, 0) * f - np.maximum(w - 1, 0) * (f + .025 / 252) - np.abs(np.diff(w, prepend=0)) * 1e-4
        q = E.stats(pd.Series(y, days)[FULL:END])
        rows.append({"在哪儿成交": n, "年化": q["年化"], "最大回撤": q["回撤"], "夏普": q["夏普"], "标签": "模型（真 QQQ 价格、含分红，只有波段腿）"})
    return save(pd.DataFrame(rows), "s2_波段成交时点")


if __name__ == "__main__":
    pd.options.display.float_format = "{:.5f}".format
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    a, b = baseline()
    print(a.round(5).T.to_string(), "\n", b.round(4).to_string())
    a, b = trace()
    print(a.to_string(), "\n", b.T.to_string())
    print(replay().round(4).T.to_string())
    print(long_swing().round(4).to_string())
    print(knowable().T.to_string())
    print(fill_points().to_string())
