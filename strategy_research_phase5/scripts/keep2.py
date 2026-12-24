"""新组合的钱从哪来，按量出来的折扣（寅）分腿打折。python3 keep2.py"""
from acct import *

G = run(bond="IEF", late=True)
q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(G.index)
f = rf.reindex(G.index)
g = M.signals("QQQ"); old = M.signals
M.signals = lambda s: g | {"rules": g["rules"] * 0}  # 波段四条全当没信号，只留日内和闲钱
no = run(bond="IEF", late=True).r; M.signals = old
leg = pd.DataFrame({"日内": no - f, "波段": G.r - no})
print("一年赚（单利）：日内", round(leg.日内.mean() * 252, 4), "波段（已减去挤掉的闲钱利息）", round(leg.波段.mean() * 252, 4), "短债利率", round(f.mean() * 252, 4), "合计", round(G.r.mean() * 252, 4))
w = np.polyfit(q - f, leg.波段, 1); own = w[1] * 252
print("波段：对大盘贝塔", w[0].round(2), "随大盘涨跌赚的", round(leg.波段.mean() * 252 - own, 4), "自己多赚的", round(own, 4))
cagr = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
for n, k1, k2 in (("照历史", 1, 1), ("日内留 65%（区间低端），波段自己那部分留 26%", .65, .26), ("日内留一半，波段自己那部分全没", .5, 0), ("日内全没了", 0, 1)):
    r = G.r - leg.日内.mean() * (1 - k1) - own / 252 * (1 - k2)
    e = (1 + r).cumprod(); print(n, "每年", round(cagr(r), 4), "最深跌（收盘）", round((1 - e / e.cummax()).max(), 3), "夏普", round((r - f).mean() / r.std() * 252 ** .5, 2))
print("QQQ 同期", round(cagr(q), 4))
