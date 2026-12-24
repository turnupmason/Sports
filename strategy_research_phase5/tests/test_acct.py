"""小账户引擎的核对。python3 tests/test_acct.py 或 pytest。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import acct as A  # noqa
from base import play  # noqa


def test_same_as_engine():
    for v, kw in {"A2": {}, "B+": {"thr": 0}, "七成A2": {"f": .7}}.items():
        a, b = play(v)[0].nav, A.run(**kw).nav
        assert np.abs(a / b - 1).max() < 1e-9, (v, np.abs(a / b - 1).max(), (np.abs(a / b - 1) > 1e-9).idxmax())


def test_late_same_as_engine_and_no_margin_gap():
    T = A.run(late=True)
    assert np.abs(play("A2", mode=1)[0].nav / T.nav - 1).max() < 1e-9
    assert T.开仓保证金最高.max() < 1 < A.run().开仓保证金最高.max()


def test_sqqq_mirrors_tqqq():
    """反向基金的行情（含并股换算）确实是 TQQQ 反过来。"""
    a, b = A.E.px("TQQQ"), A.E.px("SQQQ")
    k = np.asarray(A.days >= A.FULL)
    r = [(p["close"] * p["ratio"] + p["div"])[1:] / p["close"][:-1] - 1 for p in (a, b)]
    assert np.abs(r[0] + r[1])[k[1:]].max() < .03
    assert np.corrcoef(r[0][k[1:]], r[1][k[1:]])[0, 1] < -.995


def test_roth_never_borrows_or_shorts():
    for bond in (None, "IEF"):
        T, L = A.run(roth=True, bond=bond, log=True)
        assert T.最低现金.min() >= -1e-6 and T.利息.sum() == 0 and T.过夜的日内仓.sum() == 0
        q = L.assign(股=L.股数).groupby(["格子", "品种"]).股.cumsum()
        ok = L[L.格子.isin((0, 1))]
        assert ok.groupby(["日期", "格子"]).股数.sum().abs().max() < 1e-9 and ok.assign(c=ok.groupby(["日期", "格子"]).股数.cumsum()).c.min() > -1e-9
        assert set(L.代码) <= {"TQQQ", "SQQQ", "SGOV", "IEF"} and q.notna().all()


def test_bond_window():
    """只在月末那 5 天的涨跌里拿国债；不知道月末在哪天的最后一段不做。"""
    T = A.run(bond="IEF")
    n = (T.国债市值 > 0).groupby([T.index.year, T.index.month]).sum()
    end = T.index.to_series().groupby([T.index.year, T.index.month]).max()
    half = end.isin(A.days[A.half])  # 月末那天是半日市（感恩节后），机器人不动手，晚一天才换回来
    assert (n[~half] <= 5).all() and (n[half] <= 6).all() and (n.iloc[:-1] >= 1).mean() > .9 and n.iloc[-1] == 0


def test_no_look_ahead():
    """把某天以后的行情全改掉，那天以前的账一分不变。"""
    a = A.run(roth=True, bond="IEF", end="2023-06-30").nav
    b = A.run(roth=True, bond="IEF").nav[:"2023-06-30"]
    assert np.abs(a / b - 1).max() < 1e-12


def test_passive_saving():
    """挂单省多少，手算四种情形：买单穿价成交、刚碰到不算、卖单成交、买单没成交价还跑了。"""
    import pandas as pd
    import passive as P
    x = pd.DataFrame({"side": [1, 1, -1, 1], "b0": 100.0, "a0": 100.02, "b1": [100, 100, 100, 100.10], "a1": [100.02, 100.02, 100.02, 100.12], "lo": [99.99, 100.0, 100, 100.01], "hi": [100.02, 100.02, 100.03, 100.12]})
    z = P.saved(x)
    assert list(z.挂到了) == [True, False, True, False]
    assert np.allclose(z.省 * 100.01 / 1e4, [.02, 0, .02, -.10])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "过")
