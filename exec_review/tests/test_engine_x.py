"""可执行性引擎：默认参数逐单等于上一版；账对得平；限空、故障、延迟、对账都按规矩来。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from base import BP, E, F0, K, RUN, VS, days, play  # noqa

n = len(days)
ALL = {}


@pytest.fixture(scope="module", params=VS)
def v(request):
    return request.param


def test_same_as_before(v):
    a, b = F0.run(["QQQ"], bp=F0.measured(), log=True, **RUN[v]), play(v, log=True)
    assert (a[0] == b[0][a[0].columns]).all().all()
    assert a[2].fillna(-1).equals(b[2].fillna(-1))


def test_ledger(v):
    """净值恒等式：多、空、波段、短债、利息、成本加起来等于净值变化；各种场景都成立；日内仓位正常都收平。"""
    for o in ({}, dict(ban=np.zeros(n)), dict(real="国债"), dict(real="BIL"), dict(dend=1, borrow=.1), dict(part=.01), dict(locate=1e-4), dict(delay=1)):
        T = play(v, **o)[0]
        assert E.balance(T) < 1e-9, o
    T = play(v)[0]
    assert (T.收盘残留日内倍 > 0).sum() == 0


def test_no_short(v):
    """不许开空：一股空仓都没有；不影响做多；最后都平。"""
    T, _, L = play(v, ban=np.zeros(n), log=True)
    d = L[(L.腿 == 0) & (L.状态 != 3)]
    assert ((d.原仓 + d.股数) >= -1e-9).all() and (T.有空仓的分钟 == 0).all() and (T.空头毛利 == 0).all()
    assert (T.收盘残留日内倍 == 0).all()
    assert (d.股数 < 0).any()  # 平多的卖单照常


def test_ban_midday(v):
    """第 120 分钟起没券：之后空仓只减不增；15:59 照常买回。"""
    T, _, L = play(v, ban=np.full(n, 120), log=True)
    d = L[(L.腿 == 0) & (L.成交分钟 >= 120) & (L.状态 != 3)]
    after = d.原仓 + d.股数
    assert (after >= np.minimum(d.原仓, 0) - 1e-9).all()
    assert (T.有空仓的分钟 > 0).any() and (T.收盘残留日内倍 == 0).all()


def test_partial_then_ban():
    T, _, L = play("A2", part=1e-5, ban=np.full(n, 60), log=True)
    d = L[(L.腿 == 0) & (L.成交分钟 >= 60) & (L.成交分钟 < 390)]
    assert (L.状态 == 1).any() and ((d.原仓 + d.股数) >= np.minimum(d.原仓, 0) - 1e-9).all()


def test_buyin_and_reject():
    b = np.full(n, -1)
    b[::7] = 200
    T, _, L = play("B+", buyin=b, log=True)
    d = L[(L.腿 == 0) & L.日期.isin(days[::7]) & (L.成交分钟 > 201) & (L.状态 != 3)]
    assert ((d.原仓 + d.股数) >= -1e-9).all()  # 买回以后当天不再有空仓
    for z in (1, 2):
        T = play("B+", rej=np.full((n, 71), z))[0]
        assert (T.收盘残留日内倍 == 0).all()
    assert (play("B+", rej=np.full((n, 71), 1))[0].空头毛利 == 0).all()  # 开空全被拒＝没有空仓


def test_delay_only_last(v):
    """只让 15:59 的单晚到：当天 15:59 以前的单和原版逐单相同，直到第一次过夜为止。"""
    a, b = play(v, log=True)[2], play(v, dend=1, log=True)
    T, b = b[0], b[2]
    first = T.index[T.收盘残留日内倍 > 0][0]
    f = lambda L: L[(L.日期 <= first) & (L.判断分钟 < 388)].reset_index(drop=True)
    assert f(a).equals(f(b)) and len(f(a)) > 0
    assert (T.收盘残留日内倍 > 0).sum() > 100
    assert not ((b.日期.isin(T.index)) & (b.判断分钟 == 388) & (b.成交分钟 < 390)).any()


def test_unknown_cancel_blocks_next_day():
    """收盘时撤单没有回报：第二天对账（第 60 分钟）以前一单都不下。"""
    o = dict(part=1e-5, cxl=30, log=True)
    T, _, L = play("B+", recon=60, **o)
    bad = T.index[T.终态不明 > 0]
    assert len(bad) > 5
    nxt = days[np.minimum(days.get_indexer(bad) + 1, n - 1)]
    x = L[(L.腿 == 0) & L.日期.isin(nxt) & (L.状态 != 3)]
    assert (x.成交分钟 >= 60).all()
    y = play("B+", recon=0, **o)[2]
    y = y[(y.腿 == 0) & y.日期.isin(nxt) & (y.状态 != 3)]
    assert (y.成交分钟 < 60).any()  # 一开盘就对完账的话，当天可以早点动


def test_locate_and_costs():
    T = play("A2", locate=1e-4)[0]
    assert (T.预约费[T.有空仓的分钟 > 0] > 0).all() and T.nav.iloc[-1] < play("A2")[0].nav.iloc[-1]
    c = (np.full((n, 390), 5e-4), np.full((n, 390), 5e-4))
    a, b = play("A2", cost=c)[0], play("A2", bp=BP | {"TQQQ": 5.0})[0]
    assert np.allclose(a.nav, b.nav)
    d = (np.full((n, 390), 1.0), np.full((n, 390), 1.0))
    assert (play("A2", depth=d, log=True)[2].query("腿==0 and 状态!=3").股数.abs() <= 1).all()


def test_real_instruments(v):
    """真能买的那一列：成立前没有 QQQM、SGOV 的单；换基金只有一次，净值不跳。"""
    T, _, L = play(v, real="国债", log=True)
    x = L[L.状态 != 3]
    assert not ((x.代码 == "QQQM") & (x.日期 < "2020-10-14")).any() and not ((x.代码 == "SGOV") & (x.日期 < "2020-05-29")).any()
    assert (T.换基金成本 > 0).sum() <= 1
    d = play(v, real="BIL", log=True)
    assert (d[0].换基金成本 > 0).sum() <= 2


def test_causal(v):
    """改掉某天 11:00 以后的价格，当天 11:00 以前的单不变。"""
    i = int(np.flatnonzero(days == "2020-03-12")[0])
    a = play(v, log=True)[2]
    s = RUN[v]["legs"]["QQQ"][0]
    old, E._px[s] = E._px[s], {k: x.copy() for k, x in E.px(s).items()}
    E.block.cache_clear()
    try:
        for k in "oc":
            E._px[s][k][i, 91:] *= 1.05
        b = play(v, log=True)[2]
    finally:
        E._px[s] = old
        E.block.cache_clear()
    f = lambda L: L[(L.日期 < "2020-03-12") | ((L.日期 == "2020-03-12") & (L.成交分钟 <= 90))].reset_index(drop=True)
    assert f(a).equals(f(b))
