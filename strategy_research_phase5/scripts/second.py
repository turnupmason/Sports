"""戊（整体放大）、己（月末国债借钱补满）。python3 second.py"""
from acct import *
from acct import line as L_
from first import boot, cagr
import s5_risk as S5  # noqa
from tax_fix import Person, after, ledger

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
f0 = rf.reindex(run().index).to_numpy()


def taxed(T, L):
    b = ledger(T, L.assign(状态=0, 滑点=L.成本, 规费=0.0))
    return {f"税后 {x:.0%}": after(b, Person(fed=x, niit=False), len(T))[1] for x in (.12, .24, .32)}


def five(T, cut=0.0):
    """以后五年盘中跌过几成的机会；cut：先扣掉几成超额。"""
    n0 = T.nav.shift().fillna(MONEY)
    d = np.c_[np.minimum(1, T.最低 / n0), np.maximum(1, T.最高 / n0), T.当天跌幅, T.nav / n0]
    d = d - np.array([1, 1, 0, 1]) * cut * (d[:, 3] - 1 - f0).mean()
    o = S5.five(d, 1260, 21, 50_000, 20261225)
    return {f"跌过{x:.0%}": (o[:, 2] > x).mean() for x in (.15, .20, .25, .30)} | {"五年后不到本金": (o[:, 0] < 1).mean()}


def wu():
    rows = []
    for s in (1, 1.2, 4 / 3, 1.5, 1.75, 2):
        for bond in ("IEF", None):
            T, L = run(s=s, bond=bond, log=True)
            n = {k: v for k, v in L_(T).items() if k not in ("砍单", "过夜的日内仓", "最大等效倍")}
            y = {str(a): (1 + T.r[str(a)]).prod() - 1 for a in (2020,)}
            rows.append({"s": round(s, 2), "月末国债": bool(bond), **n, **y, **taxed(T, L), **{"照历史·" + k: v for k, v in five(T).items()}, **{"好处减半·" + k: v for k, v in five(T, .5).items()}, "借不到券年化": cagr(run(s=s, bond=bond, inv=True).r), "利息年": -(T.利息 / T.nav.shift().fillna(MONEY)).mean() * 252})
    z = pd.DataFrame(rows)
    b = z[z.s == 1].set_index("月末国债").夏普
    z["①保证金"], z["②减半跌过30%"], z["③夏普"] = z.维持保证金最高 <= .9, z["好处减半·跌过30%"] <= .10, z.夏普 >= z.月末国债.map(b) - .10
    z["三条都满足"] = z[["①保证金", "②减半跌过30%", "③夏普"]].all(axis=1)
    return z


def ji():
    rows = []
    x15 = {k: (tuple(np.array(v) * 1.5) if k == "IEF" else v) for k, v in BP.items()}
    for v, kw in {"A2": {}, "七成A2": {"f": .7}, "A2×1.33": {"s": 4 / 3}}.items():
        a = run(**kw, bond="IEF")
        for n, o in (("补满", {}), ("补满，成本利息加一半", dict(bp=x15, loan=.0675 * 1.5))):
            c = a if not o else run(**kw, bond="IEF", **o)
            t = run(**kw, bond="IEF", topup=True, **o)
            m, lo, hi, p = boot(np.log1p(t.r) - np.log1p(c.r))
            h = [cagr(t.r[x]) - cagr(c.r[x]) for x in (slice("2016", "2020"), slice("2021", "2026"))]
            x, y = L_(t), L_(c)
            rows.append({"版本": v, "情形": n, "年化": x["年化"], "夏普": x["夏普"], "盘中回撤": x["盘中回撤"], "比乙多赚": m, "90%低": lo, "90%高": hi, "p": p, "前段": h[0], "后段": h[1], "夏普差": x["夏普"] - y["夏普"], "回撤差": x["盘中回撤"] - y["盘中回撤"], "开仓保证金最高": x["开仓保证金最高"], "过": lo > 0 and min(h) > 0 and x["夏普"] > y["夏普"] and x["盘中回撤"] <= y["盘中回撤"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b = after(ledger(*(lambda T, L: (T, L.assign(状态=0, 滑点=L.成本, 规费=0.0)))(*run(log=True))), Person(fed=.24, niit=False), len(f0))[1]
    print("A2 税后 24%（应和 19.20% 一样）", round(b, 4))
    for n, f in (("戊", wu), ("己", ji)):
        z = f()
        z.to_csv(RES / f"{n}.csv", index=False, encoding="utf-8-sig")
        print("\n", n, "\n", z.round(4).T.to_string())
