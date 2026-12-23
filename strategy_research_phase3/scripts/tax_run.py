"""阶段十：把五种拿法放进税务账本，写 Raw_Results/tax_*.csv。python3 scripts/tax_run.py（单核约 23 分钟，加 full 只算全程）"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "scripts"), str(ROOT / "strategy_research_phase2/scripts")]
import ev  # noqa
from tax import B, Rate, book, pay  # noqa

RAW = HERE / "Raw_Results"
BP = json.loads((ROOT / "strategy_research_phase2/Raw_Results/s1_quotes_bp.json").read_text()) | {"SPY": .35}  # SPY 没单独量，按 QQQ
D, DESK = ev.data(), ev.Desk()
DAYS = DESK.days[(DESK.days >= ev.START) & (DESK.days <= ev.END)]
col = lambda s, k: pd.Series(D[s][k], DESK.days)
CLOSE = {s: col(s, "close") for s in ("QQQ", "QQQM", "SGOV", "TQQQ")} | {"SPY": ev.daily("SPY").reindex(DESK.days)}
DIV = {s: col(s, "div") for s in ("QQQ", "QQQM", "SGOV")} | {"SPY": pd.Series(ev.paid("SPY", DESK.days), DESK.days)}
OPEN = {s: pd.read_pickle(ev.US / f"rawday_{s}.pkl")["o"].reindex(DESK.days) for s in ("QQQ", "SPY")} | {"SGOV": pd.Series(D["SGOV"]["o"][:, 0], DESK.days)}


def strategy(thr, money, a, z):
    """B+（thr=0）、A2（thr=.4）：从 a 日起重新开账，整股，报价估算成本。"""
    T, L = DESK.run(thr=thr, bp=BP, money=money, start=a, end=z, log=True)
    t = pd.DataFrame({"日期": L.日期, "代码": L.代码, "股数": L.股数, "价": L.价, "费用": L.滑点 + L.规费})
    return book(t, T.nav, CLOSE, DIV, T.利息, money)  # TQQQ 当天平掉，拆股不影响；洗售配股跨拆股日的误差可忽略


def hold(mix, money, a, z):
    """开盘按比例买进，碎股；分红当天按收盘价再投；多于一只就每月第一个交易日收盘调回比例。"""
    days = DAYS[(DAYS >= a) & (DAYS <= z)]
    q, rows, nav, cash = dict.fromkeys(mix, 0.0), [], [], float(money)

    def go(d, s, dollars, px):
        nonlocal cash
        c = abs(dollars) * BP[s] * 1e-4
        n = (dollars - c if dollars > 0 else dollars) / px
        cash -= n * px + c
        q[s] += n
        rows.append((d, s, n, px, c))
    for i, d in enumerate(days):
        px = {s: CLOSE[s][d] for s in mix}
        if i == 0:
            for s, w in mix.items():
                go(d, s, money * w, OPEN[s][d])
        else:
            for s in mix:
                cash += (x := q[s] * DIV[s][d])
                if x:
                    go(d, s, x, px[s])
            if len(mix) > 1 and d.month != days[i - 1].month:
                E = cash + sum(q[s] * px[s] for s in mix)
                for s in sorted(mix, key=lambda s: E * mix[s] - q[s] * px[s]):
                    go(d, s, min(E * mix[s] - q[s] * px[s], cash) if E * mix[s] > q[s] * px[s] else E * mix[s] - q[s] * px[s], px[s])
        nav.append(cash + sum(q[s] * px[s] for s in mix))
    return book(pd.DataFrame(rows, columns=["日期", "代码", "股数", "价", "费用"]), pd.Series(nav, days), CLOSE, DIV, None, money)


WAYS = {"QQQ一直拿": lambda *a: hold({"QQQ": 1.0}, *a), "SPY一直拿": lambda *a: hold({"SPY": 1.0}, *a), "QQQ三分之二加短债": lambda *a: hold({"QQQ": 2 / 3, "SGOV": 1 / 3}, *a),
        "B+": lambda *a: strategy(0.0, *a), "A2": lambda *a: strategy(.4, *a)}
FEDS, CASH, YEARS = (.12, .22, .24, .32, .35, .37), (10_000, 50_000, 100_000), (1, 3, 5, 10)


def windows(y):
    """每月第一个交易日开始，拿到满 y 年后的第一个交易日（这样一直拿的一定算长期）。"""
    for a in pd.Series(DAYS, DAYS).groupby(DAYS.to_period("M")).first():
        z = DAYS[DAYS > a + pd.DateOffset(years=y)]
        if len(z):
            yield a, z[0]


def mark(b, kind):
    """对照：同样的税前净值，假装每年把当年涨跌全部实现（kind：短期或长期）。只用一直拿的账。"""
    G, last = {}, b["money"]
    for y in b["table"].index:
        for h, v in ((0, b["U"][y][1] if y in b["U"] else None), (1, YEAREND[y] if y < b["last"].year else b["nav"])):
            if v is not None:
                G[y, h] = dict.fromkeys(B, 0.0) | {kind: v - last}
                last = v
    return b | {"G": G, "U": {y: ((0.0, 0.0), n) for y, (_, n) in b["U"].items()}, "end": [0.0, 0.0]}


YEAREND = {}


def no_wash(b):
    """对照：把每年被洗售推到下一年的亏损挪回当年。近似：都从年底那格挪到次年付税日以前那格。"""
    G, late, prev = {c: dict(g) for c, g in b["G"].items()}, b["table"]["其中推到下一年"], 0.0
    for y in late.index:
        if prev:
            G[y, 0 if (y, 0) in G else 1]["短期"] += prev
        prev = late[y] if y < late.index[-1] else 0.0
        G[y, 1 if (y, 1) in G else 0]["短期"] -= prev
    return b | {"G": G}


def full_period():
    a, z = DAYS[0], DAYS[-1]
    n = len(DAYS) / 252
    yearly, full, wait, sens = [], [], [], []
    for k, f in WAYS.items():
        for m in CASH:
            b = f(m, a, z)
            assert abs(b["对不上"]) < m * 1e-6, (k, b["对不上"])
            for fed in FEDS:
                p = pay(b, Rate(fed))
                full.append({"策略": k, "本金": m, "联邦税率": fed, "税前终值": b["nav"], "税后终值": p["税后终值"], "税前年化": (b["nav"] / m) ** (1 / n) - 1, "税后年化": (p["税后终值"] / m) ** (1 / n) - 1, "累计交税": p["累计交税"], "没用完的亏损": p["没用完的亏损"]})
            if m == 10_000:
                p = pay(b, Rate())
                yearly += [{"策略": k, "年": y} | r.to_dict() | {"税单（联邦24%）": p["税单"][y]} for y, r in b["table"].iterrows()]
                for name, r in {"基准：24%＋5.75%": Rate(), "加 3.8% 投资税": Rate(niit=True), "融资利息能抵": Rate(deduct_interest=True), "长期按 20%＋3.8%（卖的那年收入冲高）": Rate(long=.2 + .038), "没有州税": Rate(state=0), "12% 档、长期 0%": Rate(.12), "12% 档但长期按 15%（卖的那年涨出档）": Rate(.12, long=.15), "全免税（像 Roth IRA，不算能不能这样做）": Rate(0, 0, 0, False)}.items():
                    e = pay(b, r)["税后终值"]
                    sens.append({"策略": k, "情景": name, "税后终值": e, "税后年化": (e / m) ** (1 / n) - 1})
                e = pay(no_wash(b), Rate())["税后终值"]
                sens.append({"策略": k, "情景": "假如没有洗售规则", "税后终值": e, "税后年化": (e / m) ** (1 / n) - 1})
                if k in ("QQQ一直拿", "SPY一直拿"):
                    # 假装每年年底都卖光再买回，看少交的税里多少来自税率低、多少来自拖着不交
                    s = {"QQQ一直拿": "QQQ", "SPY一直拿": "SPY"}[k]
                    grow = (1 + (CLOSE[s] + DIV[s]).div(CLOSE[s].shift()).sub(1)[DAYS]).cumprod()
                    YEAREND.clear()
                    YEAREND.update((grow / grow.iloc[-1] * b["nav"]).groupby(DAYS.year).last())
                    for name, e in {"不交税": b["nav"], "实际：期末卖，长期税率": pay(b, Rate())["税后终值"], "每年都按长期税率交": pay(mark(b, "长期"), Rate())["税后终值"], "每年都按短期税率交": pay(mark(b, "短期"), Rate())["税后终值"], "期末才交，但按短期税率": pay(b, Rate(long=.24))["税后终值"]}.items():
                        wait.append({"策略": k, "情景": name, "期末": e, "年化": (e / m) ** (1 / n) - 1})
                else:
                    flat = b | {"G": {(b["last"].year, 1): {c: sum(g[c] for g in b["G"].values()) for c in B}}, "U": {}}
                    for name, e in {"不交税": b["nav"], "实际：每年 4 月交": pay(b, Rate())["税后终值"], "假如全拖到期末一次交（税率不变）": pay(flat, Rate())["税后终值"]}.items():
                        wait.append({"策略": k, "情景": name, "期末": e, "年化": (e / m) ** (1 / n) - 1})
        print(k, "全程算完", flush=True)
    w = lambda x, name: pd.DataFrame(x).round(6).to_csv(RAW / name, index=False)
    w(yearly, "tax_yearly_1万.csv"), w(full, "tax_full_period.csv"), w(sens, "tax_switches.csv"), w(wait, "tax_deferral.csv")


def rolling():
    roll = []
    for y in YEARS:
        for a, z in windows(y):
            for k, f in WAYS.items():
                for m in CASH if k in ("B+", "A2") else CASH[:1]:  # 一直拿用碎股，只有 3,000 美元抵扣上限不随本金放大，下面照各本金重算
                    b = f(m, a, z)
                    assert abs(b["对不上"]) < m * 1e-6, (k, a, b["对不上"])
                    for mm in (m,) if k in ("B+", "A2") else CASH:
                        c = b if mm == m else scale(b, mm / m)
                        for fed in FEDS:
                            roll.append((k, mm, y, fed, a, z, c["nav"], pay(c, Rate(fed))["税后终值"]))
        print(y, "年窗口算完", flush=True)
    R = pd.DataFrame(roll, columns=["策略", "本金", "持有年", "联邦税率", "开始", "结束", "税前终值", "税后终值"])
    R.to_parquet(RAW / "tax_rolling_all.parquet")
    summary(R)


def scale(b, x):
    mul = lambda g: {k: v * x for k, v in g.items()}
    return b | {"G": {c: mul(g) for c, g in b["G"].items()}, "U": {y: ([u * x for u in us], n * x) for y, (us, n) in b["U"].items()}, "end": [u * x for u in b["end"]], "nav": b["nav"] * x, "money": b["money"] * x}


def summary(R):
    q = R.pivot(index=["本金", "持有年", "联邦税率", "开始"], columns="策略", values="税后终值")["QQQ一直拿"].rename("qqq")
    R = R.join(q, on=["本金", "持有年", "联邦税率", "开始"])
    out = []
    for key, g in R.groupby(["策略", "本金", "持有年", "联邦税率"], sort=False):
        y, e = key[2], g.税后终值
        out.append(dict(zip(["策略", "本金", "持有年", "联邦税率"], key)) | {"起点数": len(g), "税前终值中位": g.税前终值.median(), "税后终值P10": e.quantile(.1), "税后终值中位": e.median(), "税后终值P90": e.quantile(.9),
                   "税后年化P10": (e.quantile(.1) / key[1]) ** (1 / y) - 1, "税后年化中位": (e.median() / key[1]) ** (1 / y) - 1, "税后年化P90": (e.quantile(.9) / key[1]) ** (1 / y) - 1, "税后亏钱的起点占比": (e < key[1]).mean(), "税后胜过QQQ一直拿的起点占比": (e > g.qqq).mean()})
    pd.DataFrame(out).round(6).to_csv(RAW / "tax_rolling.csv", index=False)


if __name__ == "__main__":
    full_period()
    if "full" not in sys.argv:  # 加 full 只算全程，十几秒；滚动起点约 20 分钟
        rolling()
