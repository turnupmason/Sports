"""测试01：滚动样本外。每个窗口只用训练期数据，重新执行当年的挑选流程，再在下一年用真实成交口径跑。
注意：116 条日内规则、23 条日线规则、67 组参数这些“候选清单”本身是研究者在见过全部年份后写进代码的，所以这里只是回溯式样本外，不是没碰过的数据。"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import engine as E
from common import cagr, drawdown, quick

sys.path.insert(0, str(E.ROOT))
import chart  # noqa
import day  # noqa
from options import stats  # noqa

EMBARGO = 5  # 训练期末尾空出 5 个交易日，避免跨界持仓


def fake_day(mk):
    d = object.__new__(day.Day)
    f = mk.full
    d.o, d.h, d.l, d.c, d.v, d.vwap = (x[f] for x in (mk.o, mk.h, mk.l, mk.c, mk.v, mk.vwap))
    d.days, d.before, d.vol = mk.days[f], np.r_[np.nan, d.c[:-1, -1]], mk.vol(14)[f]
    return d


def one_symbol(s):
    mk = E.market(s)
    d, out = fake_day(mk), {}
    for k, want in day.rules(d).items():
        w = np.nan_to_num(want)
        out[f"{s} {k}"] = E.legpnl(w[:, :389].copy(), d.o[:, 1:390].copy(), d.c[:, -1].copy(), d.o[:, 0].copy())
    return d.days, d.vol, out


def hedges():
    a, b = fake_day(E.market("QQQ")), fake_day(E.market("SPY"))
    keep = {}
    class Spy:
        pass
    rows = day.hedge(b, a)  # 和 day.run 一样的次序：SPY 在前
    return {k: v for k, (v, _) in rows.items()}, {k: t for k, (_, t) in rows.items()}


def live_votes(args):
    lo, hi, c, live = args
    out = []
    for i in range(lo, hi):
        x = pd.Series(np.r_[c[max(i - 1100, 0):i], live[i]])
        out.append({k: float(v.iloc[-1]) for k, v in chart.signals(x).items()})
    return out


def candidates():
    f = E.CKPT / "wf_candidates.pkl"
    if f.exists():
        return pd.read_pickle(f)
    b = E.Book()
    mk = b.mk
    with Pool(4) as p:
        got = p.map_async(one_symbol, ["QQQ", "SPY"], chunksize=1)
        n0, n1 = b.sw.k, len(b.sw.c)
        cuts = np.linspace(n0, n1, 13).astype(int)
        c, live = b.sw.c.to_numpy(), b.sw.live.to_numpy()
        votes = sum(p.map(live_votes, [(x, y, c, live) for x, y in zip(cuts, cuts[1:])], chunksize=1), [])
        got = got.get()
    legs, net = {}, {}
    for days, vol, rules in got:
        at = mk.days.get_indexer(days)
        for k, (g, t, s) in rules.items():
            z = [np.zeros(mk.n) for _ in range(3)]
            size = np.nan_to_num(np.minimum(.02 / vol, 2))
            for a, x in zip(z, (g, t, s)):
                a[at] = np.nan_to_num(x)
            sz = np.zeros(mk.n)
            sz[at] = size
            legs[k] = (*z, sz)
            net[k] = pd.Series(z[0] - z[1] * .5e-4, mk.days)
    h, trips = hedges()
    for k, x in h.items():
        r = x.reindex(mk.days).fillna(0)
        net[k] = r
        size = np.nan_to_num(np.minimum(.02 / mk.vol(14), 2))
        legs[k] = (r.to_numpy() + trips[k] * 2 * .5e-4, np.full(mk.n, trips[k] * 2), np.full(mk.n, trips[k]), size)
    out = {"legs": legs, "net": pd.DataFrame(net), "votes": pd.DataFrame(votes, mk.days)}
    pd.to_pickle(out, f)
    return out


def tstat(x):
    return x.mean() / x.std() * len(x) ** .5 if x.std() > 0 else 0


def pick_intraday(net):
    n = len(net) // 2
    t = net.apply(tstat)
    good = t.index[(t > 2) & (net[:n].mean() > 0) & (net[n:].mean() > 0)]
    return (t[good].idxmax(), float(t[good].max())) if len(good) else (None, float(t.max()))


def pick_swing(sig, ret):
    """sig：收盘信号；ret：超额日收益。返回 α 的 t 超过 1.9 的规则。"""
    out = []
    for k in sig:
        x = (sig[k].shift() * ret - sig[k].diff().abs().shift().fillna(0) * 1e-4).fillna(0)
        if x.std() == 0:
            continue
        a = stats(x, ret, 0, 252).get("αt", 0)
        if a > 1.9:
            out.append(k)
    return out


if __name__ == "__main__":
    b = E.Book()
    V, legs30 = E.versions(b)
    C = candidates()
    days, mk = b.mk.days, b.mk
    size0 = np.nan_to_num(np.minimum(.02 / mk.vol(14), 2))
    px = b.sw.c
    rf_long = pd.to_numeric(pd.read_csv(E.ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(px.index, method="ffill").fillna(5) / 100 / 252
    ex = px.pct_change() - rf_long
    sig_close = pd.DataFrame(chart.signals(px))
    unit30 = pd.DataFrame({p: x[0] - x[1] * 1e-4 for p, x in legs30.items()}, days)
    conf = b.sw.configs()
    conf_ret = {}
    q = pd.Series(mk.close, days).pct_change().fillna(0) - b.rf.to_numpy()
    for k, (g, w) in conf.items():
        s = pd.Series(w, days)
        conf_ret[k] = s.shift().fillna(0) * q - s.diff().abs().shift().fillna(0) * 1e-4

    fixed = {k: b.run(leg, w, **o) for k, (leg, w, o) in V.items()}

    def windows(length=4, expanding=False):
        for *_, a, z in E.CFG["wf_windows"]:
            y = int(a[:4])
            s = pd.Timestamp("2016-02-01") if expanding else pd.Timestamp(f"{max(y - length, 2016)}-01-01")
            yield y, max(s, pd.Timestamp("2016-02-01")), pd.Timestamp(f"{y - 1}-12-31"), pd.Timestamp(a), pd.Timestamp(z)

    def walk(kind, length=4, expanding=False, long_daily=False, quarterly=False):
        """kind：rules＝重挑规则；params＝在噪音区规则里重挑最好的时刻、每组波段参数各挑一个。"""
        g, t, s, w, size = (np.zeros(mk.n) for _ in range(5))
        rows, train_r = [], []
        spans = []
        for y, tr0, tr1, te0, te1 in windows(length, expanding):
            if quarterly:
                for m in range(1, 13, 3):
                    q0 = pd.Timestamp(y, m, 1)
                    if q0 > te1:
                        break
                    spans.append((f"{y}Q{(m + 2) // 3}", tr0 if expanding else q0 - pd.DateOffset(years=length), q0 - pd.Timedelta(days=1), q0, min(q0 + pd.DateOffset(months=3) - pd.Timedelta(days=1), te1)))
            else:
                spans.append((y, tr0, tr1, te0, te1))
        for y, tr0, tr1, te0, te1 in spans:
            train = np.flatnonzero((days >= tr0) & (days <= tr1))[:-EMBARGO]
            test = (days >= te0) & (days <= te1)
            if kind == "rules":
                best, tt = pick_intraday(C["net"].iloc[train])
                lo = pd.Timestamp("1987-01-01") if long_daily else days[train[0]]
                m = (px.index >= lo) & (px.index <= days[train[-1]])
                sw = pick_swing(sig_close[m], ex[m])
                if best:
                    x = C["legs"][best]
                    for a, v in zip((g, t, s, size), x):
                        a[test] = v[test]
                vote = C["votes"][sw].mean(axis=1).to_numpy() if sw else np.zeros(mk.n)
                note = {"日内选中": best or "没有过关的，空仓", "训练期 t": round(tt, 2), "波段选中": "、".join(sw) or "没有过关的，空仓"}
                tl = tuple(C["legs"][best][:3]) if best else (np.zeros(mk.n),) * 3
                ts = C["legs"][best][3] if best else np.zeros(mk.n)
            else:
                u = unit30.iloc[train]
                p = int((u.mean() / u.std()).idxmax())
                names = []
                for grp in ("超跌", "连跌", "MACD", "均线"):
                    ks = [k for k in conf if conf[k][0] == grp]
                    names.append(max(ks, key=lambda k: conf_ret[k].iloc[train].mean() / conf_ret[k].iloc[train].std()))
                vote = np.mean([conf[k][1] for k in names], axis=0)
                for a, v in zip((g, t, s, size), (*legs30[p], size0)):
                    a[test] = v[test]
                note = {"日内选中": f"第 {p} 分份", "训练期 t": np.nan, "波段选中": "、".join(names)}
                tl, ts = legs30[p], size0
            w[test] = vote[test]
            r_in = b.run(tl, vote, size=ts)
            r_in = r_in[(r_in.index >= days[train[0]]) & (r_in.index <= days[train[-1]])]
            rows.append({"测试期": y, "训练": f"{days[train[0]].date()}–{days[train[-1]].date()}", **note, "_te": (te0, te1), **{f"训练·{k}": v for k, v in quick(r_in, b.rf).items()}})
        r = b.run((g, t, s), w, size=size)
        r = r[r.index >= "2020-01-01"]
        for x in rows:
            z = r[(r.index >= x["_te"][0]) & (r.index <= x["_te"][1])]
            x.update({f"测试·{k}": v for k, v in quick(z, b.rf).items()} | {"测试·收益": float((1 + z).prod() - 1)})
            del x["_te"]
        return r, pd.DataFrame(rows)

    runs = {"按当年流程重挑（训练 4 年）": walk("rules"), "按当年流程重挑（日线从 1987 年起）": walk("rules", long_daily=True), "重挑（扩展窗口）": walk("rules", expanding=True), "重挑（扩展窗口，日线从 1987 年起）": walk("rules", expanding=True, long_daily=True),
            "重挑（训练 3 年）": walk("rules", 3), "重挑（训练 5 年）": walk("rules", 5), "重挑（4 年，每季重挑）": walk("rules", quarterly=True, long_daily=True), "只重挑时刻和参数（4 年）": walk("params"), "只重挑时刻和参数（扩展）": walk("params", expanding=True)}
    curves, summ = {}, {}
    def summary(r, table=None):
        y = (1 + r).groupby(r.index.year).prod() - 1
        fy = y[y.index < 2026]
        s = quick(r, b.rf) | {"盈利完整年份": f"{(fy > 0).sum()}/{len(fy)}", "盈利完整年份比例": (fy > 0).mean(), "最差窗口": f"{y.idxmin()}：{y.min():.1%}"}
        if table is not None:
            s |= {"训练期平均年化": table["训练·年化"].mean(), "滚动效率（样本外/样本内年化）": s["年化"] / table["训练·年化"].mean() if table["训练·年化"].mean() > 0 else np.nan, "日内换规则次数": int((table.日内选中 != table.日内选中.shift()).sum() - 1), "日内空仓窗口": int(table.日内选中.str.startswith("没有").sum())}
        return s
    for k, (r, t) in runs.items():
        curves[k], summ[k] = r, summary(r, t)
        E.save(t, "walk_forward", "windows_" + k.replace("（", "_").replace("）", "").replace("，", "_").replace(" ", ""))
    for k, r in fixed.items():
        r = r["2020":]
        curves[f"固定参数 {k}"], summ[f"固定参数 {k}"] = r, summary(r)
        summ[f"固定参数 {k}"] |= {"训练期平均年化": np.mean([cagr(fixed[k][a:z]) for a, z, *_ in E.CFG["wf_windows"]])}
        summ[f"固定参数 {k}"]["滚动效率（样本外/样本内年化）"] = summ[f"固定参数 {k}"]["年化"] / summ[f"固定参数 {k}"]["训练期平均年化"]
    # 真正封存过的两段：波段 2011 年起（规则 2010 年以前挑），日内 2022 年起（规则 2016–2021 挑）
    seal = {}
    w_long = pd.Series(sum(sig_close[k] for k in chart.CHOSEN) / 4)
    late = (w_long.shift(1) * ex - w_long.diff().abs().shift().fillna(0) * 1e-4)["2011":str(days[-1].date())]
    nextday = (w_long.shift(2) * ex - w_long.diff().abs().shift(2).fillna(0) * 1e-4)["2011":str(days[-1].date())]
    seal["波段四条 1 倍，2011 年起（同收盘成交，超额）"] = {"天数": len(late), "年化超额": late.mean() * 252, "夏普": late.mean() / late.std() * 252 ** .5, "t": tstat(late), "αt": stats(late, ex.reindex(late.index), 0, 252)["αt"]}
    seal["波段四条 1 倍，2011 年起（晚一天成交）"] = {"天数": len(nextday), "年化超额": nextday.mean() * 252, "夏普": nextday.mean() / nextday.std() * 252 ** .5, "t": tstat(nextday), "αt": stats(nextday, ex.reindex(nextday.index), 0, 252)["αt"]}
    for nm, p in (("半点整", [0]), ("六份", list(E.SIX)), ("30 份", list(range(30)))):
        x = (unit30[p].mean(axis=1) * size0)["2022":str(days[-1].date())]
        x = x[mk.full[(days >= "2022-01-01")]]
        seal[f"日内 {nm}，2022 年起"] = {"天数": len(x), "年化超额": x.mean() * 252, "夏普": x.mean() / x.std() * 252 ** .5, "t": tstat(x), "αt": stats(x, ex.reindex(x.index), 0, 252)["αt"]}
        x = (unit30[p].mean(axis=1) * size0)["2024-06":str(days[-1].date())]
        seal[f"日内 {nm}，论文发表后（2024-06 起）"] = {"天数": len(x), "年化超额": x.mean() * 252, "夏普": x.mean() / x.std() * 252 ** .5, "t": tstat(x), "αt": stats(x, ex.reindex(x.index), 0, 252)["αt"]}
    E.save(pd.DataFrame(seal).T, "walk_forward", "sealed_samples")
    E.save(pd.DataFrame(summ).T, "walk_forward", "summary")
    E.save(pd.DataFrame(curves), "walk_forward", "oos_curves")
    print(pd.DataFrame(summ).T.to_string())
    print(pd.DataFrame(seal).T.round(4).to_string())
    for k in list(runs)[:2] + ["只重挑时刻和参数（4 年）"]:
        print(k, "\n", runs[k][1][["测试期", "日内选中", "训练期 t", "波段选中", "训练·年化", "测试·收益", "测试·最大回撤"]].round(3).to_string())
