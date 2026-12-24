"""癸：昨天 DIX 高于过去 252 天中位数时，QQQ 下一个收盘到收盘是不是涨得更多。python3 dix.py"""
from acct import *
from gex import FILE, STOP

g = pd.read_csv(FILE, parse_dates=["date"]).set_index("date")
m = g.DIX.rolling(252).median()
hi = (g.DIX > m).astype(float).where(m.notna()).shift(2)  # 今天的收盘到收盘：前天的 DIX，昨天 15:51 定仓
D = pd.DataFrame({"QQQ": pd.Series(E.px("QQQ")["close"], days).pct_change().reindex(g.index), "标普": g.PRICE.pct_change(), "高": hi})[:STOP]


def one(c, a, b):
    x = D.loc[a:b, [c, "高"]].dropna()
    u, v = x[c][x.高 == 1], x[c][x.高 == 0]
    return {"看": c, "段": f"{a}–{b}", "高的天": len(u), "低的天": len(v), "高 bp/天": u.mean() * 1e4, "低 bp/天": v.mean() * 1e4, "高 夏普": u.mean() / u.std() * 252 ** .5, "低 夏普": v.mean() / v.std() * 252 ** .5, "差的 t": (u.mean() - v.mean()) / (u.var() / len(u) + v.var() / len(v)) ** .5}


t = pd.DataFrame([one("QQQ", "2016", "2021"), one("QQQ", "2022", "2026"), one("QQQ", "2016", "2026"), one("标普", "2012", "2015")])
t.to_csv(RES / "癸_分组.csv", index=False, encoding="utf-8-sig")
print(t.round(2).to_string(index=False))
print("过，去装回账户" if (t["高 bp/天"] > t["低 bp/天"])[:2].all() and t["差的 t"][2] >= 2 else "没过，不装回")
