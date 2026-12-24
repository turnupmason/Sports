"""十乙：闲钱从 SGOV 换成利息高一点的超短债基金。行情 cache/us/idle_daily.pkl（券商免费日线，含息）。python3 idle.py → results/十乙.csv"""
from acct import *

HALF = {"SGOV": .50, "JPST": .99, "MINT": .50, "JAAA": .99, "ICSH": 1.0, "FLOT": 1.0}  # 收盘前半个价差（基点），前四只是抽 16 天量的，后两只没量、按 1 算
FED, VA = .24, .0575


def held(T, L):
    """昨晚短债占净值几成；当天短债买卖额占净值几成。"""
    k = np.asarray((days >= T.index[0]) & (days <= T.index[-1])); CL, RT = (E.block(NAMES)[a][NAMES.index("SGOV"), k] for a in (3, 5))
    q, w, by = 0.0, np.zeros(len(T)), L[L.格子 == 3].groupby("天").股数.sum().to_dict()
    for i in range(len(T)):
        w[i] = q * CL[i - 1] / T.nav.iloc[i - 1] if i else 0
        q = q * RT[i] + by.get(i, 0)
    turn = (L[L.格子 == 3].assign(a=lambda x: x.股数.abs() * x.价).groupby("天").a.sum().reindex(range(len(T))).fillna(0).to_numpy()) / T.nav.to_numpy()
    return pd.Series(w, T.index), pd.Series(turn, T.index)


if __name__ == "__main__":
    T, L = run(bond="IEF", late=True, log=True); w, turn = held(T, L)
    c = pd.read_pickle(ROOT / "cache/us/idle_daily.pkl").c; c.index = pd.to_datetime(c.index); r = c.pct_change().reindex(T.index)
    base = r.SGOV.fillna(r.BIL); print("短债平均占净值", round(w.mean(), 3), "一年买卖几倍净值", round(turn.sum() / len(T) * 252, 1))
    dd = lambda x: (1 - (e := (1 + x.dropna()).cumprod()) / e.cummax()).max()
    rows = []
    for s in ("JPST", "MINT", "JAAA", "ICSH", "FLOT"):
        x = r[s].dropna(); b = base.reindex(x.index); ww, tt = w.reindex(x.index), turn.reindex(x.index)
        cost = tt * (HALF[s] - HALF["SGOV"]) * 1e-4
        pre, post = ww * (x - b) - cost, ww * (x * (1 - FED - VA) - b * (1 - FED)) - cost * (1 - FED - VA)
        rows.append({"基金": s, "从": str(x.index[0].date()), "基金自己每年多": (x - b).mean() * 252, "装进账户税前每年多": pre.mean() * 252, "税后每年多": post.mean() * 252, "基金最深跌": dd(x), "SGOV 最深跌": dd(b)} | {f"{lab} 比 SGOV 多跌": dd(x[a:z]) - dd(b[a:z]) if len(x[a:z]) > 10 else np.nan for lab, a, z in (("2020-03", "2020-02-15", "2020-04-15"), ("2022", "2022-01-01", "2022-12-31"), ("2025-04", "2025-03-25", "2025-04-30"))})
    t = pd.DataFrame(rows).set_index("基金"); t.to_csv(RES / "十乙.csv", encoding="utf-8-sig"); print(t.T.to_string(float_format=lambda v: f"{v:.4f}"))
