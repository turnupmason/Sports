"""第 5 项：四种成本口径里该是零的真的是零；夏普只有一个算法。python3 -m pytest tests/test_costs.py"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boot import E, M  # noqa

BP = E.measured()
ZERO = {k: (0., 0., 0.) for k in BP}
CASE = {"报价＋规费": (BP, None), "零滑点＋规费": (ZERO, None), "零滑点＋零规费": (ZERO, 0.0), "只有滑点": (BP, 0.0)}


@pytest.fixture(scope="module", params=["QQQ", "SPY"])
def runs(request):
    legs = E.FIRST if request.param == "QQQ" else None
    return {k: E.run([request.param], legs=legs, bp=b, fee=f, thr=.4, start="2016-04-01")[0] for k, (b, f) in CASE.items()}


def test_zero_is_zero(runs):
    s, f = {k: T.滑点.abs().sum() for k, T in runs.items()}, {k: T.规费.abs().sum() for k, T in runs.items()}
    assert s["零滑点＋规费"] == s["零滑点＋零规费"] == 0 and f["零滑点＋零规费"] == f["只有滑点"] == 0
    assert min(s["报价＋规费"], s["只有滑点"], f["报价＋规费"], f["零滑点＋规费"]) > 0


def test_loan_and_cash_stay(runs):
    """“零费用”不等于不收融资利息：四种都照收利息、照拿短债收益和分红。"""
    for T in runs.values():
        assert T.利息.abs().sum() > 0 and T.短债毛利.abs().sum() > 0


def test_cheaper_is_richer(runs):
    e = {k: T.nav.iloc[-1] for k, T in runs.items()}
    assert e["零滑点＋零规费"] > e["零滑点＋规费"] > e["报价＋规费"] and e["零滑点＋零规费"] > e["只有滑点"] > e["报价＋规费"]


def test_one_sharpe(runs):
    T = runs["报价＋规费"]
    x = T.r - M.riskfree().reindex(T.index)
    assert np.isclose(E.stats(T.r, T)["夏普"], x.mean() / x.std(ddof=1) * 252 ** .5)
