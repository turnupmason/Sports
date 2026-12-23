"""税务账本的手算例子。python3 -m pytest Tests/test_tax.py"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tax import Rate, book, pay, year_tax

near = lambda x: pytest.approx(x, abs=1e-6)


def run(rows, px, start, end, divs=None, money=10_000, interest=None, **o):
    """rows：(日期, 股数, 价[, 费用])，都是 X；px：每日收盘价（常数或 {日期: 价}，往后沿用）。"""
    days = pd.bdate_range(start, end)
    c = pd.Series(px, days) if not isinstance(px, dict) else pd.Series({pd.Timestamp(k): v for k, v in px.items()}).reindex(days, method="ffill")
    t = pd.DataFrame([(pd.Timestamp(r[0]), "X", r[1], r[2], r[3] if len(r) > 3 else 0.0) for r in rows], columns=["日期", "代码", "股数", "价", "费用"])
    dv = {"X": pd.Series({pd.Timestamp(k): v for k, v in (divs or {}).items()}, dtype=float).reindex(days).fillna(0)}
    it = interest if interest is not None else pd.Series(0.0, days)
    cash, q, nav = float(money), 0.0, []
    for d in days:  # 独立算一遍净值，用来对账
        cash += q * dv["X"][d] + it[d]
        for _, r in t[t.日期 == d].iterrows():
            cash -= r.股数 * r.价 + r.费用
            q += r.股数
        nav.append(cash + q * c[d])
    b = book(t, pd.Series(nav, days), {"X": c}, dv, it, money, **o)
    assert abs(b["对不上"]) < 1e-6
    return b


def test_fifo_and_long():
    b = run([("2020-01-02", 10, 100), ("2020-06-01", 10, 120), ("2021-01-04", -15, 150)], 150, "2020-01-02", "2021-01-05")
    t = b["table"]
    assert t.loc[2021, "长期"] == near(10 * 50) and t.loc[2021, "短期"] == near(5 * 30)  # 先买的 10 股满一年，后买的 5 股没满
    assert b["end"] == [near(5 * 30), 0]
    b = run([("2020-01-02", 10, 100), ("2021-01-01", -10, 150)], 150, "2020-01-02", "2021-01-05")
    assert b["table"].loc[2021, "短期"] == near(500)  # 差一天满一年，还是短期


def test_wash_after_and_partial():
    b = run([("2020-03-02", 100, 10), ("2020-04-01", -100, 8), ("2020-04-20", 60, 9), ("2020-08-03", -60, 12)], 12, "2020-03-02", "2020-12-31")
    t = b["table"].loc[2020]
    assert t.洗售不让抵 == near(120) and t.短期 == near(-200 + 180) and t.其中推到下一年 == near(0)  # 亏 200 里 60 股的 120 滚进新仓，8 月卖掉时还回来


def test_wash_window_edges():
    far = run([("2020-03-02", 10, 10), ("2020-04-01", -10, 8), ("2020-05-04", 10, 8)], 8, "2020-03-02", "2020-12-31")
    assert far["table"].loc[2020, "洗售不让抵"] == 0  # 隔 33 天
    edge = run([("2020-03-02", 10, 10), ("2020-04-01", -10, 8), ("2020-05-01", 10, 8)], 8, "2020-03-02", "2020-12-31")
    assert edge["table"].loc[2020, "洗售不让抵"] == near(20)  # 第 30 天还算
    before = run([("2020-01-02", 10, 10), ("2020-03-20", 10, 9), ("2020-04-01", -10, 8)], 8, "2020-01-02", "2020-12-31")
    assert before["table"].loc[2020, "洗售不让抵"] == near(20) and before["end"] == [0, near(10 * (8 - 9) - 20)]  # 先补后卖也算；旧仓 90 天并过来，年底已满一年
    same = run([("2020-03-20", 20, 10), ("2020-04-01", -10, 8)], 8, "2020-01-02", "2020-12-31")
    assert same["table"].loc[2020, "洗售不让抵"] == 0  # 同一笔买的只卖一半，不算


def test_wash_across_year_and_holding():
    b = run([("2020-12-01", 10, 100), ("2020-12-28", -10, 80), ("2021-01-05", 10, 80), ("2021-12-13", -10, 90)], 90, "2020-12-01", "2021-12-31")
    t = b["table"]
    assert t.loc[2020, "短期"] == near(0) and t.loc[2020, "其中推到下一年"] == near(200)
    assert t.loc[2021, "长期"] == near(100 - 200)  # 新仓只拿了 342 天，并上旧仓 27 天＝369 天，算长期
    b2 = run([("2020-12-01", 10, 100), ("2020-12-28", -10, 80), ("2021-01-05", 10, 80), ("2021-12-01", -10, 90)], 90, "2020-12-01", "2021-12-31")
    assert b2["table"].loc[2021, "短期"] == near(-100)  # 330＋27＝357 天，还是短期


def test_intraday_loops_and_shorts():
    # 一天来回三次：-10、-10、+30；前两次亏损滚进下一次，全年合计仍是 +10
    b = run([("2020-03-02", 10, 10), ("2020-03-02", -10, 9), ("2020-03-02", 10, 10), ("2020-03-02", -10, 9), ("2020-03-02", 10, 10), ("2020-03-02", -10, 13)], 13, "2020-03-02", "2020-12-31")
    assert b["table"].loc[2020, "短期"] == near(10) and b["table"].loc[2020, "洗售不让抵"] == near(10 + 20)
    # 一笔从 +10 翻到 -10：先平多再开空；空头亏损 12 月底平掉，1 月再开空，推到下一年
    b = run([("2020-12-29", 10, 10), ("2020-12-29", -20, 11), ("2020-12-30", 10, 13), ("2021-01-04", -10, 12), ("2021-01-04", 10, 12)], 12, "2020-12-01", "2021-12-31")
    assert b["table"].loc[2020, "短期"] == near(10) and b["table"].loc[2021, "短期"] == near(-20)
    # 空头亏损之后开多，不算洗售（本账本只看同方向）
    b = run([("2020-03-02", -10, 10), ("2020-03-03", 10, 12), ("2020-03-04", 10, 12)], 12, "2020-03-02", "2020-12-31")
    assert b["table"].loc[2020, "洗售不让抵"] == 0


def test_split_and_cost():
    b = run([("2020-03-02", 10, 100, 5)], {"2020-03-02": 100, "2020-06-01": 100}, "2020-03-02", "2020-05-29")
    assert b["end"][0] == near(-5)
    t = pd.DataFrame([(pd.Timestamp("2020-03-02"), "X", 10, 100, 0.0), (pd.Timestamp("2020-07-01"), "X", -20, 60, 0.0)], columns=["日期", "代码", "股数", "价", "费用"])
    days = pd.bdate_range("2020-03-02", "2020-07-01")
    c = pd.Series(100.0, days).where(days < pd.Timestamp("2020-06-01"), 60.0)
    b = book(t, pd.Series([1000.0] * (len(days) - 1) + [1200.0], days), {"X": c}, money=1000, splits=[("2020-06-01", "X", 2)])
    assert b["table"].loc[2020, "短期"] == near(200) and abs(b["对不上"]) < 1e-6


def test_dividends():
    dv = {"2020-06-01": 1.0}
    hold = run([("2020-04-01", 10, 100)], 100, "2020-04-01", "2020-12-31", dv, qualified={"X": 1.0})
    assert hold["table"].loc[2020, "合格分红"] == near(10) and hold["table"].loc[2020, "普通分红"] == near(0)
    short = run([("2020-05-20", 10, 100), ("2020-07-10", -10, 100)], 100, "2020-04-01", "2020-12-31", dv, qualified={"X": 1.0})
    assert short["table"].loc[2020, "普通分红"] == near(10)  # 只拿 51 天
    bill = run([("2020-04-01", 10, 100)], 100, "2020-04-01", "2020-12-31", dv, state_free={"X": .9})
    assert pay(bill, Rate(.24))["累计交税"] == near(10 * .24 + (10 - 9) * .0575)


def test_year_tax():
    z = {"短期": 0, "长期": 0, "合格分红": 0, "普通分红": 0, "免州税分红": 0, "利息": 0}
    t, c = year_tax(z | {"短期": -8000}, [0, 0, 0], Rate(.24))
    assert t == near(-3000 * .2975) and c[:2] == [5000, 0]
    t, c = year_tax(z | {"短期": 4000}, c, Rate(.24))
    assert t == near(-1000 * .2975) and c[:2] == [0, 0]
    t, c = year_tax(z | {"短期": -1000, "长期": 5000}, [0, 0, 0], Rate(.24))
    assert t == near(4000 * (.15 + .0575))
    t, c = year_tax(z | {"短期": 1000, "利息": -1500}, [0, 0, 0], Rate(.24, deduct_interest=True))
    assert t == near(0) and c[2] == near(500)
    assert year_tax(z | {"短期": 1000}, [0, 0, 0], Rate(.35))[0] == near(1000 * (.35 + .0575 + .038))


def test_pay_compounds():
    # 2020 年短期赚 1,000；2021-04-15 付 297.5；付税那天空仓。之后 2021-06 再赚 1,100（10%），本金已按比例变小
    b = run([("2020-03-02", 100, 10), ("2020-03-03", -100, 20), ("2021-06-01", 100, 20), ("2021-06-02", -100, 31)], 31, "2020-03-02", "2021-12-31")
    p = pay(b, Rate(.24))
    k = 1 - 297.5 / 11_000
    assert p["税单"][2020] == near(297.5) and p["税后终值"] == near(k * 12_100 - k * 1100 * .2975)
    # 一直拿着：付税日前后都没有税，期末按长期卖
    b = run([("2020-03-02", 100, 100)], {"2020-03-02": 100, "2023-03-03": 200}, "2020-03-02", "2023-03-03")
    assert pay(b, Rate(.24))["税后终值"] == near(20_000 - 10_000 * .2075)


def test_real_books_reconcile():
    """B+ 和 A2 的真实流水：账本合计要和引擎净值对上。"""
    import tax_run as R
    for thr in (0, .4):
        b = R.strategy(thr, 10_000, "2021-11-01", "2022-06-30")
        assert abs(b["对不上"]) < .01
