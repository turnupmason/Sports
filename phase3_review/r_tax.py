"""第 11 项：所有版本用同一份成本（cost_model.json）和修正引擎重算税；联邦税率和 3.8% 投资税分开；对比两张旧表；滚动起点。
python3 r_tax.py full  约 40 秒；python3 r_tax.py roll  约 3 分钟（3 核）
税率、收入、身份都是假设，用户没告诉过。弗吉尼亚州 5.75%。"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import boot
from boot import E, FULL, M, P3, RAW3, save
import tax_run as R
from r_main import RUN, mix
from tax_fix import LINE, Person, after, ledger, pay

BPS = json.loads((P3 / "configs/cost_model.json").read_text())["bp"]
R.BP = {s: BPS[s]["normal"] for s in ("QQQ", "SPY", "SGOV", "IEF") if s in BPS}  # 一直拿的也读同一份成本
days = M.cal()[0]
HOLD = {"一直拿 QQQ": {"QQQ": 1.0}, "一直拿 SPY": {"SPY": 1.0}, "三分之二 QQQ＋短债": {"QQQ": 2 / 3, "SGOV": 1 / 3}}
ACT = ("B+", "A2", "七成A2", "A2用QQQ")


def books(k, a=FULL, z=M.END):
    if k in HOLD:
        b = R.hold(HOLD[k], 10_000, pd.Timestamp(a), pd.Timestamp(z))
        return b, int(((R.DAYS >= pd.Timestamp(a)) & (R.DAYS <= pd.Timestamp(z))).sum())
    T, _, L = E.run(["QQQ"], bp=E.measured(), log=True, start=str(pd.Timestamp(a).date()), end=str(pd.Timestamp(z).date()), **RUN[k])
    return ledger(T, L), len(T)


CASE = {f"联邦 {f:.0%}，{'加' if n else '不加'} 3.8%": Person(fed=f, niit=n) for f in (.12, .22, .24, .32, .35, .37) for n in (False, True) if not (f < .22 and n)}
WHO = {"单身，工资 9 万（联邦 22%）": Person(fed=.22, status="单身", wage=90_000), "单身，工资 15 万（联邦 24%）": Person(fed=.24, status="单身", wage=150_000), "单身，工资 21 万（联邦 24%，已过 20 万线）": Person(fed=.24, status="单身", wage=210_000), "单身，工资 24 万（联邦 32%）": Person(fed=.32, status="单身", wage=240_000),
       "夫妻合报，共 18 万（联邦 22%）": Person(fed=.22, status="夫妻合报", wage=180_000), "夫妻合报，共 24.5 万（联邦 24%，离 25 万线差 5 千）": Person(fed=.24, status="夫妻合报", wage=245_000), "夫妻合报，共 30 万（联邦 24%，已过 25 万线）": Person(fed=.24, status="夫妻合报", wage=300_000), "夫妻合报，共 45 万（联邦 32%）": Person(fed=.32, status="夫妻合报", wage=450_000)}


def full_one(k):
    b, n = books(k)
    pre = (b["nav"] / b["money"]) ** (252 / n) - 1
    rows = [{"策略": k, "情景": c, "类": t, "税前终值": b["nav"], "税前年化": pre, **dict(zip(("税后终值", "税后年化", "累计交税"), after(b, r, n)))} for t, S in (("只按税率", CASE), ("按人", WHO)) for c, r in S.items()]
    y = b["table"].assign(**{"税单（联邦24%，不加3.8%）": pay(b, Person())["税单"]}).rename_axis("年").reset_index()
    return rows, y.assign(策略=k)


def full():
    with ProcessPoolExecutor(3) as p:
        got = list(p.map(full_one, [*ACT, "B（QQQ成交、无短债）", *HOLD]))
    t = save(pd.DataFrame([r for g in got for r in g[0]]), "tax_full")
    save(pd.concat([g[1] for g in got]), "tax_yearly")
    o1 = pd.read_csv(RAW3 / "tax_full_period.csv").query("本金 == 10000")
    o2 = pd.read_csv(RAW3 / "tax_portfolios.csv", encoding="utf-8-sig")
    n1, n2 = {"B+": "B+", "A2": "A2", "一直拿 QQQ": "QQQ一直拿", "一直拿 SPY": "SPY一直拿", "三分之二 QQQ＋短债": "QQQ三分之二加短债"}, {"B+": "B+（TQQQ＋短债）", "A2": "A2（TQQQ＋短债）", "A2用QQQ": "A2 配 QQQ（＋短债）", "B（QQQ成交、无短债）": "B（QQQ 成交）"} | {k: k for k in HOLD}
    rows = []
    for k in [*ACT, "B（QQQ成交、无短债）", *HOLD]:
        for f in (.24, .32):
            g = lambda o, n, c: o[(o.策略 == n.get(k)) & (np.isclose(o.联邦税率, f))][c].squeeze() if k in n and len(o[(o.策略 == n[k])]) else np.nan
            x = t[(t.策略 == k)].set_index("情景")
            rows.append({"策略": k, "联邦税率": f, "旧表1 tax_full_period（第二阶段成本、旧引擎）": g(o1, n1, "税后年化"), "旧表1税前": g(o1, n1, "税前年化"), "旧表2 tax_portfolios（第三阶段成本、旧引擎）": g(o2, n2, "税后年化"), "旧表2税前": g(o2, n2, "税前年化"), "这次税前": x.税前年化.iloc[0], "这次：不加3.8%": x.税后年化[f"联邦 {f:.0%}，不加 3.8%"], "这次：加3.8%": x.税后年化[f"联邦 {f:.0%}，加 3.8%"]})
    c = save(pd.DataFrame(rows), "tax_compare")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(c.round(4).T.to_string())
    print(t.pivot_table(index="情景", columns="策略", values="税后年化", sort=False)[[*ACT, *HOLD]].round(4).to_string())


SHOW = {"联邦 24%，不加 3.8%": Person(), "联邦 24%，加 3.8%": Person(niit=True), "联邦 32%，加 3.8%": Person(fed=.32, niit=True)}


def roll_one(j):
    k, y, a, z = j
    b, n = books(k, a, z)
    return [(k, y, a, z, c, b["nav"], after(b, r, n)[0]) for c, r in SHOW.items()]


def roll():
    J = [(k, y, a, z) for y in (1, 3, 5, 10) for a, z in R.windows(y) for k in ("B+", "A2", "七成A2", "一直拿 QQQ", "一直拿 SPY")]
    with ProcessPoolExecutor(3) as p:
        got = [r for g in p.map(roll_one, J, chunksize=20) for r in g]
    T = pd.DataFrame(got, columns=["策略", "持有年", "开始", "结束", "情景", "税前终值", "税后终值"])
    save(T, "tax_rolling_all")
    W = T.pivot(index=["持有年", "情景", "开始"], columns="策略", values="税后终值")
    rows = []
    for (k, y, c), g in T.groupby(["策略", "持有年", "情景"], sort=False):
        e = g.set_index("开始").税后终值
        w = W.loc[y, c].reindex(e.index)
        an = (e / 1e4) ** (1 / y) - 1
        rows.append({"策略": k, "持有年": y, "情景": c, "起点数": len(e), "不重叠的段数": len(M.days if hasattr(M, "days") else days[(days >= FULL)]) // (252 * y), "税后年化P10": an.quantile(.1), "税后年化中位": an.median(), "税后年化P90": an.quantile(.9), "税后年化最差": an.min(), "税后亏钱的起点": (e < 1e4).mean(), "税后比拿QQQ多的起点": (e > w["一直拿 QQQ"]).mean(), "税后比拿SPY多的起点": (e > w["一直拿 SPY"]).mean()})
    print(save(pd.DataFrame(rows), "tax_rolling").query("情景 == '联邦 24%，不加 3.8%'").round(4).to_string())


if __name__ == "__main__":
    {"full": full, "roll": roll}[sys.argv[1]]()
