"""丑：月末国债加码（微型国债期货、TMF）。python3 bondx.py"""
import warnings

from acct import *
from first import boot, cagr
from second import five
warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "strategy_research_phase4/scripts"))
import prem as P4  # noqa

p = pd.read_parquet(ROOT / "cache/us/p4/etf_all.parquet")
p["d"] = pd.to_datetime(p.t.dt.date)
p = p.pivot(index="d", columns="s", values="c")[["IEF", "TMF"]].reindex(days).pct_change(fill_method=None)
free = rf.reindex(days).fillna(0)
on = pd.Series(window(), days).astype(float)  # 这天收盘后拿着
A0, L0 = run(late=True, log=True)  # 只拿短债的底子
A1 = run(late=True, bond="IEF")    # 现在的做法
IDX = A0.index


def add(w, x, bp):
    """w：每天收盘定的份量（占净值），第二天起生效；x：超额涨跌。"""
    w = w.reindex(days).fillna(0)
    g = (w.shift() * x).fillna(0) - w.diff().abs().fillna(0) * bp * 1e-4
    r = A0.r + g.reindex(IDX)
    T = A0.copy()
    k = (1 + r).cumprod() * MONEY / A0.nav  # 盘中高低跟着净值按比例挪；国债当天的盘中起伏没算
    prev = k.shift().fillna(1)
    T["最低"], T["最高"], T["nav"], T["r"] = np.minimum(T.最低 * prev, T.nav * k), np.maximum(T.最高 * prev, T.nav * k), T.nav * k, r
    return T


fut = p.IEF - free - .002 / 252
q = L0[L0.格子 == 3].groupby("日期").股数.sum().reindex(IDX).fillna(0).cumsum() * pd.Series(E.px("SGOV")["close"], days).reindex(IDX) / A0.nav  # 收盘时闲钱占几成
beta = (p.TMF.rolling(252).cov(p.IEF) / p.IEF.rolling(252).var()).bfill()
entry = on.eq(1) & on.shift().fillna(0).eq(0)
hold = lambda w: w.where(entry).ffill().fillna(0) * on  # 进场那天定份量，拿到月末不动
tm = hold(np.minimum(1 / beta, q.reindex(days).fillna(0)))
T = {"闲钱换 IEF（现在的做法）": A1, "国债期货 1 倍（主规则）": add(on * 1.0, fut, 2), "国债期货 2 倍": add(on * 2.0, fut, 2), "TMF 折 1 倍，只用闲钱": add(tm, p.TMF - free, 3), "TMF 折 2 倍，只用闲钱": add(hold(np.minimum(2 / beta, q.reindex(days).fillna(0))), p.TMF - free, 3), "只拿短债": A0}
print("TMF 对 IEF 贝塔", beta.iloc[-1].round(1), "TMF 平均份量", tm[on == 1].mean().round(3), "闲钱平均", q.mean().round(3))
rows = []
for n, t in T.items():
    d = np.log1p(t.r) - np.log1p(A1.r)
    m, lo, hi, pv = boot(d, q=.95) if n != "闲钱换 IEF（现在的做法）" else (0, 0, 0, 1)
    x = line(t)
    rows.append({"做法": n, **{k: x[k] for k in ("年化", "夏普", "盘中回撤", "2018", "2022")}, "多赚": m, "95%低": lo, "95%高": hi, "p": pv, **{f"{a}–{b} 多": cagr(t.r[a:b]) - cagr(A1.r[a:b]) for a, b in (("2016", "2020"), ("2021", "2026"))}, **{"照历史·" + k: v for k, v in five(t).items() if k in ("跌过20%", "跌过25%")}, **{"减半·" + k: v for k, v in five(t, .5).items() if k in ("跌过25%", "跌过30%")}})
z = pd.DataFrame(rows)
z.to_csv(RES / "丑.csv", index=False, encoding="utf-8-sig")
print(z.round(4).T.to_string())
b, m = z.iloc[0], z.iloc[1]
print("过" if m["95%低"] > 0 and min(m["2016–2020 多"], m["2021–2026 多"]) > 0 and m.盘中回撤 - b.盘中回撤 <= .01 and m["照历史·跌过25%"] <= b["照历史·跌过25%"] else "没过")
d = P4.base()
w = (P4.left(d.index) <= 5) * 1.0
e = (w * (d.bond - .002 / 252) - w.diff().abs().fillna(0) * 2e-4)["1962":]
print("1 倍 10 年债、只拿月末 5 天，每年超额（分年代）", (e.groupby(e.index.year // 10 * 10).mean() * 252).round(4).to_dict())
