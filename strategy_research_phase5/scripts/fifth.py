"""卯、辰按预注册判分。python3 fifth.py → results/卯.csv、辰.csv"""
from acct import *
from first import boot
sys.path.insert(0, str(ROOT))
import chart
from options import series

sh = lambda x: x.mean() / x.std() * 252 ** .5
dd = lambda r: (1 - (1 + r).cumprod() / (1 + r).cumprod().cummax()).max()

c = series("NASDAQ100"); cash = series("DGS3MO").reindex(c.index, method="ffill").fillna(5) / 100 / 252
m, s = c.pct_change(), chart.signals(c)
w = sum(s[k] for k in chart.CHOSEN) / 4 * 1.5
v = m.rolling(20).std(); hot = (v > v.rolling(252).quantile(.8)).shift(fill_value=False)
def play(w):
    h = w.shift().fillna(0)
    return h * m + (1 - h) * cash - (h - 1).clip(lower=0) * .025 / 252 - h.diff().abs().fillna(0) * 1e-4
a, b = play(w), play(w * np.where(hot, .5, 1))
rows = []
for n, x in {"主检验 1987–2015": slice("1987", "2015"), "1987–1995": slice("1987", "1995"), "1996–2005": slice("1996", "2005"), "2006–2015": slice("2006", "2015"), "（见过的）2016–2026": slice("2016", "2026")}.items():
    f = cash[x]; A, B = a[x], b[x]
    k = np.random.default_rng(20261225); ea, eb = (A - f).to_numpy(), (B - f).to_numpy(); L = len(ea); st = k.integers(0, L - 21, (4000, L // 21))
    ix = (st[..., None] + np.arange(21)).reshape(4000, -1); d = (eb[ix].mean(1) / eb[ix].std(1) - ea[ix].mean(1) / ea[ix].std(1)) * 252 ** .5
    cg = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
    rows.append({"段": n, "原样每年": cg(A), "减半每年": cg(B), "原样夏普": sh(A - f), "减半夏普": sh(B - f), "差": sh(B - f) - sh(A - f), "90%低": np.quantile(d, .05), "90%高": np.quantile(d, .95), "p": (d <= 0).mean(), "原样最深跌": dd(A), "减半最深跌": dd(B)})
t = pd.DataFrame(rows); t.to_csv(RES / "卯.csv", index=False, encoding="utf-8-sig"); print(t.round(3).to_string())

g = M.signals("QQQ"); W = M.way(g["base"]); last = pd.Series(W[:, -1], days)
q = E.px("QQQ"); o = pd.DataFrame(q["o"]).bfill(axis=1)
night = pd.Series((o[1].shift(-1).to_numpy() + np.r_[q["div"][1:], 0]) / q["c"][:, 388] - 1, days)  # 15:59 开头的价到第二天 9:31
ok = ~half & ~np.isnan(last) & night.notna(); rows = []
for n, x in {"2016–2021": slice("2016", "2021"), "2022–2026": slice("2022", "2026")}.items():
    N, l = night[ok][x], last[ok][x]
    for side, k in (("做多的夜里（主规则）", l >= .4), ("做空的夜里（旁证）", l <= -.4)):
        u, z = N[k], N[~k]; diff = u.mean() - z.mean()
        rows.append({"段": n, "哪些夜": side, "夜数": len(u), "平均涨（基点）": u.mean() * 1e4, "其余夜（基点）": z.mean() * 1e4, "差": diff * 1e4, "t": diff / (u.var() / len(u) + z.var() / len(z)) ** .5, "扣成本后（基点）": (u.mean() * (1 if k is not None and side[1] == "多" else -1) - 2e-4) * 1e4})
t = pd.DataFrame(rows); t.to_csv(RES / "辰.csv", index=False, encoding="utf-8-sig"); print(t.round(2).to_string())
