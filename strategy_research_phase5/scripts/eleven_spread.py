"""十一丁：申（QQQ 比 SPY 强得反常就多 QQQ 空 SPY）在 2010-11 至 2015 年的新行情上重考。规则用 spread.py 原函数。
那时 QQQ 五十到一百多美元、SPY 一百多到两百美元，最小价位一分钱，半个价位约 0.9、0.4 个基点，就按这个扣。python3 eleven_spread.py → results/十一丁.csv"""
from types import SimpleNamespace as NS

from eleven import *
from spread import CB, D, SPAN, pnl, want


def leg(q, s, cq, cs):
    """→ 每天净（两边各 0.5 倍，占净值）"""
    a, b = pd.DatetimeIndex(q.days), pd.DatetimeIndex(s.days); dd = a.intersection(b); i, j = a.get_indexer(dd), b.get_indexer(dd)
    w = want((q.c[i] / q.o[i][:, :1] - 1) - (s.c[j] / s.o[j][:, :1] - 1)) * .5
    g1, t1, _ = pnl(q, i, w, cq); g2, t2, _ = pnl(s, j, -w, cs)
    return pd.DataFrame({"毛": g1 + g2, "净": g1 + g2 - t1 * cq - t2 * cs}, dd)


def cfd(sym):
    r = load(sym); k = ~r["half"] & (r["bars"] > 380)
    return NS(o=r["o"][k], c=r["c"][k], days=r["days"][k])


if __name__ == "__main__":
    y = leg(cfd("NSXUSD"), cfd("SPXUSD"), .9e-4, .4e-4); real = leg(D.Day("QQQ", *SPAN), D.Day("SPY", *SPAN), CB["QQQ"], CB["SPY"])
    j = y.index.intersection(real.index); print("差价合约和真基金 每日相关", {int(a): round(np.corrcoef(y.毛[j][j.year == a], real.毛[j][j.year == a])[0, 1], 3) for a in sorted(set(j.year))})
    new = y.净["2010-12":"2015"]; print("新年份逐年", new.groupby(new.index.year).sum().round(4).to_dict()); print("留得住（新年份接 2016–2026 真基金）", keeps(pd.concat([new, real.净])))
    # 放进账户：能放几成照原公式，波段和闲钱合起来占满
    raw = load(); s = day_(raw, "x", raw["raw_o"]).份.reindex(new.index).fillna(0); h = (1.5 * VOTE).shift().reindex(new.index).fillna(0)
    room = ((.92 - .3 * np.maximum(h, 1.0) - s / 3) / .30).clip(0, 1); add0 = new * room
    G = run(bond="IEF", late=True); f = pd.read_csv(RES / "申.csv", index_col=0)
    ks = np.asarray((days >= G.index[0]) & (days <= G.index[-1])); s1 = pd.Series(np.minimum(M.signals("QQQ")["size"], 2.0)[ks], G.index).fillna(0); h1 = (1.5 * VOTE).reindex(G.index).shift().fillna(0)
    r1 = ((.92 - .3 * np.maximum(h1, 1.0) - s1 / 3) / .30).clip(0, 1); add1 = real.净.reindex(G.index).fillna(0) * r1
    print("能放几成：新年份", round(room.mean(), 3), "2016–2026", round(r1.mean(), 3), "（原来按引擎算是", round(f.loc["实测成本", "平均能放几成"], 3), "）")
    rows = []
    for n, x in (("新年份", add0), ("2016–2026", add1), ("接起来", pd.concat([add0, add1]))):
        m, lo, hi, p = boot(x, q=.95); rows.append({"段": n, "放进账户每年多": m, "95%低": lo, "95%高": hi, "p": p})
    t = pd.DataFrame(rows); t["单独做（两边各半倍）每年"] = [new.mean() * 252, real.净.mean() * 252, pd.concat([new, real.净]).mean() * 252]; t["单独夏普"] = [sh(new), sh(real.净), sh(pd.concat([new, real.净]))]; t["不算成本夏普"] = [sh(y.毛["2010-12":"2015"]), sh(real.毛), np.nan]
    t.to_csv(RES / "十一丁.csv", index=False, encoding="utf-8-sig"); print(t.round(4).to_string())
