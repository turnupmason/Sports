"""打对折是什么意思、和直接拿 QQQ 差在哪；以及只用当时能看到的数据每年选一次版本会怎样。python3 half.py"""
import itertools

from acct import *
from acct import line as L_
from second import five, taxed

q = pd.Series(E.px("QQQ")["close"], days)
q = ((q + E.px("QQQ")["div"]) / q.shift() - 1)[FULL:END]
G, lg = run(bond="IEF", late=True, log=True)
f0 = rf.reindex(G.index)
rows = []
def one(n, r):
    e = (1 + r).cumprod(); x = r - f0
    g = np.random.default_rng(20261225); a = r.to_numpy(); s = g.integers(0, len(a) - 21, (20000, 60)); c = np.r_[0, np.cumsum(np.log1p(a))]
    five_ = np.exp((c[s + 21] - c[s]).cumsum(1)); path = np.c_[np.ones(len(five_)), five_]
    rows.append({"": n, "每年": e.iloc[-1] ** (252 / len(r)) - 1, "波动": r.std() * 252 ** .5, "夏普": x.mean() / x.std() * 252 ** .5, "收盘最深跌": (1 - e / e.cummax()).max(), "五年后亏本的机会": (path[:, -1] < 1).mean(), "五年里跌过30%的机会": ((1 - path / np.maximum.accumulate(path, 1)).max(1) > .3).mean()})
half = lambda r: f0 + (r - f0) - (r - f0).mean() / 2  # 超额收益每天扣掉平均的一半，波动照旧
one("新组合，历史", G.r); one("新组合，打对折", half(G.r)); one("QQQ，历史", q); one("QQQ，也打对折", half(q))
t = pd.DataFrame(rows).set_index("")
t.to_csv(RES / "对折.csv", encoding="utf-8-sig"); print(t.round(3).to_string())
print("相关", round(G.r.corr(q), 2), "QQQ 跌超 1.5% 的那些天：QQQ 平均", round(q[q < -.015].mean() * 100, 2), "新组合平均", round(G.r[q < -.015].mean() * 100, 2))
b = np.polyfit(q - f0, G.r - f0, 1); print("对 QQQ 的贝塔", b[0].round(2), "每年多出来的", (b[1] * 252).round(3))
n = pd.read_csv(ROOT / "cache/long/NASDAQ100.csv", index_col=0, parse_dates=True).iloc[:, 0].pipe(pd.to_numeric, errors="coerce").dropna()
for a, z in (("1986", "2015"), ("2000", "2015"), ("2000", "2026"), ("1986", "2026"), ("2016", "2026")):
    x = n[a:z]; print("纳指100（不含息）", a, z, round((x.iloc[-1] / x.iloc[0]) ** (365.25 / (x.index[-1] - x.index[0]).days) - 1, 3), "最深跌", round((1 - x / x.cummax()).max(), 2))
print("税后 24%：新组合", taxed(G, lg)["税后 24%"].round(4))
V = {k: run(thr=k[0], bond=k[1], late=k[2]).r for k in itertools.product((0, .2, .4, .6), (None, "IEF", "TLT"), (False, True))}
R = pd.DataFrame(V); ex = R.sub(f0, axis=0); pick = []
for y in range(2018, 2027):
    old = ex[:str(y - 1)]; k = (old.mean() / old.std()).idxmax(); pick.append((y, k)); 
wf = pd.concat([R[k][str(y)] for y, k in pick])
ann = lambda r: round((1 + r).prod() ** (252 / len(r)) - 1, 4)
c = R["2018":]
print("每年只用以前的数据挑：", pick); print("2018 起每年：现挑现用", ann(wf), "一直用新组合", ann(c[(.4, "IEF", True)]), "一直用 B+", ann(c[(0, None, False)]), "24 种里最好", ann(c[c.apply(ann).idxmax()]), "最差", ann(c[c.apply(ann).idxmin()]))
