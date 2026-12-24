"""子：波段或日内改用迷你纳指期货，税和成本合起来值不值（估算）。python3 qndx.py"""
from acct import *

FED, LT, ST = .24, .15, .0575
SHORT, MIX, BILL = FED + ST, .6 * LT + .4 * FED + ST, FED  # 短期、六四、短债利息（弗州免税）
RICH, LEV = .004, 3

T, L = run(bond="IEF", late=True, log=True)
n0 = T.nav.shift().fillna(MONEY)
IDX = T.index
flow = lambda x: x.groupby("日期").apply(lambda g: (g.股数 * g.价).sum() + g.成本.sum(), include_groups=False).reindex(IDX).fillna(0)
swap = lambda x: x.groupby("日期").apply(lambda g: (g.股数 * g.价).abs().sum(), include_groups=False).reindex(IDX).fillna(0)
day, sw = L[L.格子 < 2], L[L.格子 == 2]
cl = pd.Series(E.px("QQQM")["close"], days).reindex(IDX)
q = sw.groupby("日期").股数.sum().reindex(IDX).fillna(0).cumsum()
P = E.block(("QQQM",))
assert (pd.Series(P[5][0], days).reindex(IDX).fillna(1) == 1).all()  # 没拆过股
dv = pd.Series(P[4][0], days).reindex(IDX).fillna(0)
hold = q * cl
g_sw = (hold - hold.shift().fillna(0) - flow(sw) + q.shift().fillna(0) * dv) / n0  # 波段每天赚亏占净值
g_day = -flow(day) / n0
g_rest = T.r - g_sw - g_day  # 短债、国债、利息
w = (hold / T.nav).shift().fillna(0)
cost = {k: x.成本.groupby(x.日期).sum().reindex(IDX).fillna(0) / n0 for k, x in (("日内", day), ("波段", sw))}
turn = {"日内": swap(day) / n0 * LEV, "波段": swap(sw) / n0}  # 换成 QQQ 名义额
loan = -T.利息 / n0
print({"波段平均占净值": round(w.mean(), 3), "波段每年赚": round(g_sw.mean() * 252, 4), "日内每年赚": round(g_day.mean() * 252, 4), "其余": round(g_rest.mean() * 252, 4), "融资利息每年": round(loan.mean() * 252, 4), **{f"{k}每年换手（QQQ 名义倍）": round(v.mean() * 252, 1) for k, v in turn.items()}, **{f"{k}现在每年成本": round(v.mean() * 252, 4) for k, v in cost.items()}})


def net(fut, bp):
    """每年税前、税后。亏损往后抵，盈亏同一篮子里先抵。"""
    a, b, c = g_day.copy(), g_sw.copy(), g_rest.copy()
    if "日内" in fut:
        a += cost["日内"] - turn["日内"] * bp * 1e-4
    if "波段" in fut:
        b += cost["波段"] - turn["波段"] * bp * 1e-4 - w * (rf.reindex(IDX).fillna(0) + RICH / 252)
        c += np.minimum(w, 1) * rf.reindex(IDX).fillna(0) + loan  # 腾出来的本金放短债，不再付融资利息
    r = a + b + c
    v, lost = 1.0, 0.0
    for y, x in r.groupby(IDX.year):
        k = (1 + x).prod() - 1
        z = np.array([a[x.index].sum(), b[x.index].sum(), c[x.index].sum()])
        z = z * k / z.sum()
        rates = np.array([MIX if "日内" in fut else SHORT, MIX if "波段" in fut else SHORT, BILL])
        gain = max(z.sum(), 0)
        used = min(gain, lost / v)
        tax = (z @ rates) / z.sum() * (gain - used) if gain else 0
        lost += max(-z.sum(), 0) * v - used * v
        v *= 1 + k - tax
    n = len(r)
    return (1 + r).prod() ** (252 / n) - 1, v ** (252 / n) - 1


rows = []
for n, fut in {"现在": (), "只换波段": ("波段",), "只换日内": ("日内",), "全换": ("日内", "波段")}.items():
    for bp in ((0,) if not fut else (.15, 1.9, 2.5)):
        a, b = net(fut, bp)
        rows.append({"用法": n, "每边 bp": bp or "照旧", "税前": a, "税后": b})
t = pd.DataFrame(rows)
t["税后多"] = t.税后 - t.税后[0]
t.to_csv(RES / "子.csv", index=False, encoding="utf-8-sig")
print(t.round(4).to_string(index=False))
one = .28  # 一张占 1 万美元的几成
z = (q * cl / T.nav)
e = (np.round(z / one) * one - z)
ret = pd.Series(E.px("QQQ")["close"], days).pct_change().reindex(IDX)
print("1 万美元时取整：波段平均偏", round(e.abs().mean(), 3), "倍，每天多出的波动", round((e.shift() * ret).std() * 252 ** .5, 4), "一年")
