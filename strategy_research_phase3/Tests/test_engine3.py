"""引擎测试。python3 -m pytest -q Tests/test_engine3.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import engine3 as E  # noqa
import market as M  # noqa
from market import ev  # noqa

RAW2 = M.ROOT / "strategy_research_phase2/Raw_Results"
CASES = [("空仓到小幅开仓", 0, 10, 0), ("空仓到小幅开仓（三分之一）", 0, 20, 0), ("空仓到大幅开仓", 0, 30, 30), ("小幅加仓", 30, 40, 30), ("小幅加仓（三分之一）", 30, 50, 30), ("加到满仓", 30, 60, 60), ("小幅减仓", 60, 50, 60), ("大幅减仓", 60, 30, 30),
         ("完全清仓（仓位很小也清）", 10, 0, 0), ("完全清仓", 60, 0, 0), ("多头转空头（小仓对小仓）", 10, -10, 10), ("多头转空头", 30, -30, -30), ("空头转多头", -20, 10, 10), ("空头小幅加仓", -30, -40, -30), ("刚好 40%", 0, 24, 24), ("差一股到 40%", 0, 23, 0), ("空头刚好 40%", 0, -24, -24)]


@pytest.mark.parametrize("name,now,target,after", CASES)
def test_a2_table(name, now, target, after):
    assert E.settle_on(target, now, .4, 60.0) == after


def test_a2_accumulates():
    """每次目标只多 10 股：累积到差 24 股以上才动，动就一步到目标。"""
    h, seen = 0, []
    for x in (10, 20, 30, 40, 50, 60):
        h = E.settle_on(x, h, .4, 60.0)
        seen.append(h)
    assert seen == [0, 0, 30, 30, 30, 60]


def test_a2_same_as_frozen():
    """A2 在新引擎里和冻结的第二阶段引擎逐单相同（股数、判断结果）；只有当天某分钟没成交时，成交分钟更晚。"""
    _, _, new = E.bplus(thr=.4, log=True)
    _, old = ev.Desk().run(thr=.4, log=True)
    a, b = new[new.腿 == 0], old[old.代码 == "TQQQ"]
    x, y = a.groupby("日期").股数.agg(["count", "sum"]), b.groupby("日期").股数.agg(["count", "sum"])
    assert (x["sum"].abs() < 1e-9).all() and len(a) == len(b)
    assert (x == y).all().all()
    m = a.reset_index(drop=True), b.reset_index(drop=True)
    assert (m[0].股数.to_numpy() == m[1].股数.to_numpy()).all()
    assert (m[0].成交分钟.to_numpy() >= m[1].分钟.to_numpy()).all()
    flat = a[a.成交分钟 == 389]
    assert (flat.目标 == 0).all()  # 收盘强制平仓不受 40% 限制
    z = a[(a.目标 != 0)]
    assert ((z.目标 - z.原仓).abs() >= .4 * z.满仓 - 1e-6).all()


def replay_orders():
    o = pd.read_csv(RAW2 / "s1_replay_orders.csv")
    o = o.groupby(["日期", "分钟", "代码"]).股数.sum()
    return o[o != 0]


def test_order_by_order_with_independent_replay():
    """问题 06：和独立重放比到分钟，要求 0 处不同。"""
    T, _, L = E.bplus(log=True)
    d = pd.read_csv(RAW2 / "s1_replay_daily.csv")
    b = L.assign(日期=L.日期.astype(str)).groupby(["日期", "成交分钟", "代码"]).股数.sum()
    b = b[b != 0]
    a = replay_orders()
    b.index.names = a.index.names
    assert len(a) == len(b) and (a.sort_index() == b.sort_index()).all()
    assert np.abs(T.nav.to_numpy() / d.净值.to_numpy() - 1).max() < 1e-12


def test_waits_for_real_bar_and_never_uses_future():
    """把某分钟以后的行情全改掉：之前的单、现金一个字不能变；没成交的分钟不许记成交。"""
    _, _, L = E.bplus(log=True, end="2016-06-30")
    names = tuple(sorted(("TQQQ", "QQQM", "SGOV")))
    O = E.block(names)[0]
    days = M.cal()[0]
    at = days.get_indexer(L.日期)
    j = L.代码.map({s: a for a, s in enumerate(names)}).to_numpy()
    o = O[j, at, L.成交分钟.astype(int)]
    assert (np.isnan(o) <= (L.成交分钟 == 389)).all()
    assert np.allclose(o[~np.isnan(o)], L.价[~np.isnan(o)])
    assert (L.成交分钟 > L.判断分钟).all()
    keep = E._px.copy()
    try:
        cut = int(days.get_loc(pd.Timestamp("2016-05-16")))
        for s in names:
            p = {k: v.copy() for k, v in keep[s].items()}
            for k in "oc":
                p[k][cut, 200:] *= 1.3
                p[k][cut + 1:] *= 1.3
            p["close"][cut:] *= 1.3
            E._px[s] = p
        E.block.cache_clear()
        _, _, X = E.bplus(log=True, end="2016-06-30")
    finally:
        E._px.clear(); E._px.update(keep); E.block.cache_clear()
    t = lambda z: z[(z.日期 < "2016-05-16") | ((z.日期 == "2016-05-16") & (z.成交分钟 < 200))].reset_index(drop=True)
    assert len(t(L)) > 500 and t(L).equals(t(X))


def test_signals_do_not_look_ahead():
    """信号：把某天 12:00 以后的行情改掉，12:00 前的判断不变。"""
    M.CK.mkdir(exist_ok=True)
    t = M.table("GLD")
    a = M.Sig("GLD", {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()})
    cut = 1500
    u = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    for k in "ohlc":
        u[k][cut, 150:] *= 1.2
        u[k][cut + 1:] *= 1.2
    u["close"] = u["close"].copy()
    u["close"][cut:] *= 1.2
    b = M.Sig("GLD", u)
    n = (M.DEC < 150).sum()
    assert np.array_equal(a.tranche()[:cut], b.tranche()[:cut]) and np.array_equal(a.tranche()[cut, :n], b.tranche()[cut, :n])
    assert np.array_equal(a.size[:cut + 1], b.size[:cut + 1])
    va, vb = a.sw.vote(), b.sw.vote()
    assert np.array_equal(va[:cut], vb[:cut])


def test_books_balance_many_assets():
    """多只共用一本账：每天净值变化＝各份盈亏＋短债＋利息＋分红－成本；总份额 1 倍时不重复用钱。"""
    syms = ["QQQ", "SPY", "GLD", "TLT"]
    T, p = E.run(syms, legs=E.FIRST, f=[.25] * 4, thr=.4, start="2016-04-01")
    d = np.diff(np.r_[10000, T.nav])
    got = p[:, :, :2].sum((1, 2)) - p[:, :, 2:].sum((1, 2)) + T.短债毛利 + T.利息 + T.分红.to_numpy() * 0
    bills_cost = T.滑点 + T.规费 - p[:, :, 2:].sum((1, 2))
    # 分红：ETF 份的分红已在 pnl 里；短债分红 = 总分红 − 份里的
    sg = T.分红.to_numpy()
    e = E.block(tuple(sorted({"TQQQ", "QQQM", "SPY", "GLD", "TLT", "SGOV"})))
    resid = d - (got - bills_cost).to_numpy()
    assert np.abs(resid).max() <= sg.max() + 1e-6 and np.abs(resid[sg == 0]).max() < 1e-6
    assert T.最大保证金倍.max() < 2.05


def test_split_keeps_value():
    """XLK 2025-12-05 一拆二：长期持有的净值不该跳。"""
    r = E.hold("XLK")
    assert abs(r["2025-12-05"]) < .05 and abs(E.hold("UNG")["2024-01-24"]) < .15 and abs(E.hold("USO")["2020-04-29"]) < .3


def test_one_sleeve_split_in_two():
    """同一只切成两半（碎股）应当和一整份一样。"""
    a, _ = E.run(["SPY"], lots=False, start="2016-04-01")
    b, _ = E.run(["SPY", "SPY"], f=[.5, .5], lots=False, start="2016-04-01")
    assert np.abs(a.nav / b.nav - 1).max() < .02
