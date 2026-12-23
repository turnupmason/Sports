"""测试07：盈利集中度。日内那条腿按“每份每次进出”、波段按“每条规则每次买卖”算一笔；去掉一笔就是当天净值少赚那一笔，其余照旧复利。"""
import numpy as np
import pandas as pd

import engine as E
from common import cagr, drawdown

rng = np.random.default_rng(E.SEED + 7)


def stats(r, base, t=None):
    r = np.asarray(r, float)
    q = {"年化": cagr(r), "最大回撤": drawdown(r).max(), "夏普（毛）": r.mean() / r.std() * 252 ** .5, "利润保留": (np.prod(1 + r) - 1) / (np.prod(1 + base) - 1)}
    if t is not None:
        q["盈亏比"] = t[t > 0].sum() / -t[t < 0].sum()
    return q


if __name__ == "__main__":
    D = pd.read_csv(E.RES / "baseline/daily_returns.csv", index_col=0, parse_dates=True)
    out, share, rand, seg = [], [], [], []
    m = E.market()
    px = pd.Series(m.close, m.days)
    for v in ("A", "B", "C"):
        f = E.RES / f"baseline/trades_{v}"
        t = pd.read_parquet(f"{f}.parquet") if v == "C" else pd.read_csv(f"{f}.csv", index_col=0, parse_dates=["归属日", "进场日", "出场日"])
        r = D[v].dropna()
        # 日内的当天扣；波段的按持有期间每天的涨跌分摊扣（一次扣掉会凭空造出大回撤）
        day = t.归属日
        w = t.占净值.to_numpy()
        order = np.argsort(-w)
        pos = r.index.get_indexer(day, method="ffill")
        move = (px.pct_change().fillna(0)).reindex(r.index).fillna(0).to_numpy()
        end = r.index.get_indexer(t.出场日, method="ffill")
        long = (t.类别 == "波段").to_numpy()
        def without(ix):
            x = r.to_numpy().copy()
            a = ix[~long[ix]]
            np.subtract.at(x, pos[a], w[a])
            for i in ix[long[ix]]:
                days = np.arange(pos[i], end[i] + 1)
                m_ = move[days]
                x[days] -= m_ * w[i] / m_.sum() if m_.sum() * w[i] > 0 and abs(m_.sum()) > 1e-4 else w[i] * np.abs(m_) / np.abs(m_).sum()
            keep = np.ones(len(w), bool)
            keep[ix] = False
            return stats(x, r, w[keep])
        rows = {"原样": stats(r, r, w)}
        for n in (1, 3, 5, 10, 20):
            rows[f"去掉最赚的 {n} 笔"] = without(order[:n])
        for q in (.001, .005, .01, .02, .05):
            rows[f"去掉最赚的 {q:.1%}（{int(np.ceil(len(w) * q))} 笔）"] = without(order[:int(np.ceil(len(w) * q))])
        for n in (5, 10, 20):
            rows[f"去掉最赚和最亏各 {n} 笔"] = without(np.r_[order[:n], order[-n:]])
        for lab, freq, n in (("最好的 1 天", "D", 1), ("最好的 10 天", "D", 10), ("最好的 1 周", "W", 1), ("最好的 1 个月", "M", 1), ("最好的 1 个季度", "Q", 1), ("最好的 1 年", "Y", 1), ("最好的 2 年", "Y", 2)):
            g = r.index.to_period(freq)
            best = (1 + r).groupby(g).prod().nlargest(n).index
            rows[f"去掉{lab}（{'、'.join(map(str, best[:2]))}{'…' if n > 2 else ''}）"] = stats(r[~g.isin(best)], r)
        out.append(pd.DataFrame(rows).T.assign(版本=v))
        win = np.sort(w)[::-1]
        for q in (.01, .05, .1, .2):
            n = int(np.ceil(len(w) * q))
            share.append({"版本": v, "最赚的": q, "笔数": n, "占全部净利": win[:n].sum() / w.sum(), "占全部盈利单": win[:n].sum() / w[w > 0].sum()})
        for q in (.001, .005, .01, .05, .1, .2):
            n = int(np.ceil(len(w) * q))
            z = [without(rng.choice(len(w), n, False))["年化"] for _ in range(1000)]
            rand.append({"版本": v, "随机少做": q, "笔数": n, "年化P5": np.quantile(z, .05), "年化中位": np.median(z), "年化P95": np.quantile(z, .95)})
        for lab, g in (("类别", t.类别), ("来源", t.来源), ("方向", t.类别 + t.方向.map({1: "做多", -1: "做空"})), ("年", t.归属日.dt.year), ("月", t.归属日.dt.month), ("星期几", t.归属日.dt.dayofweek + 1), ("进场钟点", (t.进场分钟 + 570) // 60)):
            z = t.groupby(g).占净值.agg(["count", "sum", lambda x: (x > 0).mean(), lambda x: x[x > 0].sum() / -x[x < 0].sum()])
            z.columns = ["笔数", "净利（占净值累加）", "胜率", "盈亏比"]
            seg.append(z.assign(版本=v, 维度=lab, 占比=z["净利（占净值累加）"] / w.sum()).reset_index(names="组"))
    O, S, R, G = pd.concat(out).reset_index(names="情形"), pd.DataFrame(share), pd.DataFrame(rand), pd.concat(seg)
    for x, n in ((O, "removal"), (S, "share"), (R, "random_missing"), (G, "segments")):
        E.save(x, "profit_concentration", n)
    print(O[O.版本 == "B"].round(3).to_string(), "\n", S.round(3).to_string(), "\n", R[R.版本 == "B"].round(4).to_string(), "\n", G[G.版本 == "B"].round(3).to_string())
