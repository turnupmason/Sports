"""十二乙：日内直接买卖 QQQ，和用 TQQQ 比。python3 qqq12.py → results/十二乙.csv"""
from first import boot
from grid12 import *

DAY = dict(bond="IEF", late=True)
G = {"现在的额度（1.9 倍）": (dict(lim=(1.9, 2.0)), dict(lim=(1.9, 1.0), fund="QQQ")), "同上，QQQ 那版按白天保证金算额度": (dict(lim=(1.9, 2.0)), dict(lim=(3.0, 1.0), fund="QQQ"))}
G |= {f"底仓 {c:.0%}，按保证金算额度": (dict(share=c + (1 - c) * ALL, day=9.0, lim=KEEP), dict(share=c + (1 - c) * ALL, day=9.0, lim=(3.0, 1.0), fund="QQQ")) for c in CS}

if __name__ == "__main__":
    rows = []
    for n, (a, b) in G.items():
        A, B = run(**DAY, **a), run(**DAY, **b); x, y = L_(A), L_(B); d = B.r - A.r; _, lo, hi, p = boot(d, q=.95)
        rows.append({"配置": n, "用 TQQQ 每年": x["年化"], "用 QQQ 每年": y["年化"], "差（单利）": d.mean() * 252, "95%低": lo, "95%高": hi, "TQQQ 最深跌": x["盘中回撤"], "QQQ 最深跌": y["盘中回撤"], "TQQQ 维持保证金": x["维持保证金最高"], "QQQ 维持保证金": y["维持保证金最高"], "TQQQ 开仓保证金": x["开仓保证金最高"], "QQQ 过夜日内": y["过夜的日内仓"], "最大等效倍": y["最大等效倍"]})
    t = pd.DataFrame(rows); t.to_csv(RES / "十二乙.csv", index=False, encoding="utf-8-sig"); print(t.round(4).T.to_string())
