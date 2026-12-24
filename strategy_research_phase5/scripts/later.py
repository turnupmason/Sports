"""旁证，不判过不过：①15:51 换仓保证金不够的三种走法 ②账户大了改用微型纳指期货，成本和税大约省多少（估算）。"""
from acct import *
from acct import line as L_
from base import INIT, gap, line as B_, play
from tax_fix import Person, after, ledger

rows = []
for n, o in {"照旧：15:51 加波段，15:59 平日内": {}, "波段等到 15:59 一起调": dict(mode=1), "日内 15:51 先平": dict(mode=2)}.items():
    for v in ("B+", "A2"):
        T, _, mv = play(v, keep=True, **o)
        b = B_(T)
        rows.append({"走法": n, "版本": v, **{k: b[k] for k in ("年化", "夏普", "盘中回撤", "2022")}, **gap(v, T, mv)})
t = pd.DataFrame(rows)
t.to_csv(RES / "旁证_换仓保证金.csv", index=False, encoding="utf-8-sig")
print(t.round(4).to_string(index=False))


def tax6040(T, fed=.24, lt=.15, st=.0575):
    """第 1256 条合约：盈亏六成按长期、四成按短期；亏损往后抵。每年末一次交清。"""
    rate, v, bank = .6 * lt + .4 * fed + st, MONEY, 0.0
    for _, r in T.r.groupby(T.index.year):
        g = v * ((1 + r).prod() - 1)
        used = min(max(g, 0), bank)
        bank += max(-g, 0) - used
        v += g - rate * max(g - used, 0)
    return (v / MONEY) ** (252 / len(T)) - 1


a, _, L = play("A2", log=True)
fut = {k: v for k, v in BP.items()} | {"QQQ": (.15,) * 3, "QQQM": (.15,) * 3}  # 微型纳指：一跳 0.5 美元、手续费约 0.5 美元，名义约 5 万美元，每边约 0.15bp
b = play("A2用QQQ", bp=fut, fee=0.0)[0]
print("现在的 A2：税前", round(B_(a)["年化"], 4), "税后", round(after(ledger(a, L), Person(fed=.24, niit=False), len(a))[1], 4))
print("换成微型期货（估算）：税前", round(B_(b)["年化"], 4), "税后", round(tax6040(b), 4), "盘中最深跌", round(B_(b)["盘中回撤"], 4))
n = px("QQQ")["close"][days.get_loc(END)] if (px := E.px) else 0
print("一张微型纳指名义约", round(n * 41 * 2), "美元（按 QQQ 的 41 倍估指数）")

from second import five, taxed  # noqa
rows = []
for n, kw in {"A2 原样": {}, "A2＋月末国债＋15:59 一起调": dict(bond="IEF", late=True), "同上，借不到券改买 SQQQ": dict(bond="IEF", late=True, inv=True), "同上，成本加倍": dict(bond="IEF", late=True, bp={k: tuple(np.array(v) * 2) for k, v in BP.items()}), "B+ 原样": dict(thr=0), "B+＋月末国债＋15:59 一起调": dict(thr=0, bond="IEF", late=True), "七成 A2 原样": dict(f=.7), "七成 A2＋月末国债＋15:59 一起调": dict(f=.7, bond="IEF", late=True), "放大 1.2 倍": dict(s=1.2, bond="IEF", late=True), "放大 1.33 倍": dict(s=4 / 3, bond="IEF", late=True), "放大 1.5 倍": dict(s=1.5, bond="IEF", late=True)}.items():
    T, L = run(**kw, log=True)
    x = L_(T)
    rows.append({"组合": n, **{k: x[k] for k in ("年化", "夏普", "盘中回撤", "2018", "2022", "开仓保证金最高", "维持保证金最高")}, "2016–2020": (1 + T.r[:"2020"]).prod() ** (252 / len(T.r[:"2020"])) - 1, "2021–2026": (1 + T.r["2021":]).prod() ** (252 / len(T.r["2021":])) - 1, "税后 24%": taxed(T, L)["税后 24%"], **{"照历史·" + k: v for k, v in five(T).items()}, **{"好处减半·" + k: v for k, v in five(T, .5).items()}})
z = pd.DataFrame(rows)
z.to_csv(RES / "合并2.csv", index=False, encoding="utf-8-sig")
print(z.round(4).T.to_string())
