"""庚：昨天的 GEX 低于过去 252 天中位数，今天日内仓乘 1.25，否则乘 0.75。python3 gex.py
数据：SqueezeMetrics 每日 GEX，取自公开仓库 SheryarTahir/LCTL-SP500-Dataset（只读，原文件不进本仓库）。"""
import sys

from acct import *
from acct import line as L_
from base import play
from first import boot

FILE = Path("/home/user/sheryartahir/lctl-sp500-dataset/merged_data_with_vix_2026.csv")
STOP = "2026-11-06"  # 数据到这天


def low():
    """→ 全日历每天：昨天的值在过去 252 天里算不算低（1、0，不知道是空）。"""
    g = pd.read_csv(FILE, parse_dates=["date"]).set_index("date")
    m = g.GEX.rolling(252).median()
    x = (g.GEX < m).astype(float).where(m.notna())
    assert g.index.is_unique and g.index.is_monotonic_increasing
    return x.reindex(days).shift(), g


def t2(a, b):
    return (a.mean() - b.mean()) / (a.var() / len(a) + b.var() / len(b)) ** .5


if __name__ == "__main__":
    x, g = low()
    spy = pd.Series(E.px("SPY")["close"], days).pct_change()
    p = g.PRICE.reindex(days).pct_change()
    print("和 SPY 同一天涨跌的相关", {k: round(p.shift(k)[FULL:STOP].corr(spy[FULL:STOP]), 3) for k in (-1, 0, 1)}, "缺的交易日", int(g.GEX.reindex(days)[FULL:STOP].isna().sum()))
    T, pnl = play("A2", end=STOP)[:2]
    size = pd.Series(M.signals("QQQ")["size"], days).reindex(T.index)
    u = (pd.Series(pnl[:, 0, 0] - pnl[:, 0, 2], T.index) / T.nav.shift().fillna(MONEY) / size).where(size > 0).dropna()
    z = x.reindex(u.index)
    rows = []
    for n, s in {"2016–2021": slice("2016", "2021"), "2022–2026": slice("2022", "2026"), "全程": slice(None)}.items():
        a, b = u[s][z[s] == 1], u[s][z[s] == 0]
        rows.append({"段": n, "低的天": len(a), "高的天": len(b), "低：每单位每天 bp": a.mean() * 1e4, "高：每单位每天 bp": b.mean() * 1e4, "低：夏普": a.mean() / a.std() * 252 ** .5, "高：夏普": b.mean() / b.std() * 252 ** .5, "差的 t": t2(a, b)})
    r1 = pd.DataFrame(rows)
    tilt = np.where(x == 1, 1.25, np.where(x == 0, .75, 1.0))
    rows = []
    for n, kw in {"A2": {}, "A2＋月末国债＋15:59": dict(bond="IEF", late=True)}.items():
        a, b = run(**kw, end=STOP), run(**kw, end=STOP, tilt=tilt)
        for s, c in {"全程": slice(None), "2016–2021": slice("2016", "2021"), "2022–2026": slice("2022", "2026")}.items():
            k = lambda T: {i: L_(T.loc[c].assign(最低现金=0), T.r[c])[i] for i in ("年化", "夏普", "盘中回撤")} if s == "全程" else {"年化": (1 + T.r[c]).prod() ** (252 / len(T.r[c])) - 1, "夏普": (T.r[c] - rf.reindex(T.r[c].index)).mean() / T.r[c].std() * 252 ** .5, "盘中回撤": (1 - T.最低[c] / T.最高[c].cummax()).max()}
            m, lo, hi, p_ = boot(np.log1p(b.r[c]) - np.log1p(a.r[c]))
            rows.append({"账户": n, "段": s, **{"原来·" + i: v for i, v in k(a).items()}, **{"调过·" + i: v for i, v in k(b).items()}, "多赚": m, "90%低": lo, "90%高": hi, "p": p_})
    r2 = pd.DataFrame(rows)
    q = r2[r2.账户 == "A2"]
    ok = bool((r1["低：每单位每天 bp"] > r1["高：每单位每天 bp"]).all() and r1["差的 t"].iloc[-1] >= 2 and (q["调过·夏普"] > q["原来·夏普"]).all() and (q["调过·盘中回撤"] <= q["原来·盘中回撤"]).all())
    r1.to_csv(RES / "庚_分组.csv", index=False, encoding="utf-8-sig"); r2.to_csv(RES / "庚_装回.csv", index=False, encoding="utf-8-sig")
    print(r1.round(3).to_string(index=False)); print(r2.round(4).T.to_string()); print("过" if ok else "没过")
