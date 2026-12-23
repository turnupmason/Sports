"""引擎测试：篡改未来、逐单对账、手算成本、合并订单、守住 1.9 倍。python3 -m pytest -q Tests/test_engine.py"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ev  # noqa


@pytest.fixture(scope="module")
def base():
    d = ev.Desk()
    return d, *d.run(log=True)


def scramble(d, i, m, rng):
    """把第 i 天第 m 分钟起、以及以后所有天的行情全部乱改（四只基金的开、收、量、官方收盘、分红，和 QQQ 的高低）。"""
    k = lambda shape: np.exp(rng.normal(0, .04, shape))
    D = {a: ({f: (x.copy() if isinstance(x, np.ndarray) else x) for f, x in v.items()} if isinstance(v, dict) else v) for a, v in d.D.items()}
    for s in ("QQQ", "TQQQ", "QQQM", "SGOV"):
        for f in "ocv":
            D[s][f][i, m:] *= k(390 - m)
            D[s][f][i + 1:] *= k(D[s][f][i + 1:].shape)
        D[s]["close"][i:] *= k(len(D[s]["close"]) - i)
        D[s]["div"][i + 1:] *= 3
    raw = {a: x.copy() for a, x in pickle.loads((ev.V1.CKPT / "market_QQQ.pkl").read_bytes()).items()}
    for f in "ohlcv":
        raw[f][i, m:] *= k(390 - m)
        raw[f][i + 1:] *= k(raw[f][i + 1:].shape)
    close = d.s.mk.close.copy()
    old = ev.V1.Market(raw, "QQQ").close
    old[i:] *= k(len(close) - i)
    return ev.Desk(ev.Sig(raw, old), D)


COLS = ["分钟", "代码", "股数", "价", "滑点", "规费", "现金后", "持股后", "下单时净值"]


@pytest.mark.parametrize("case", range(16))
def test_未来怎么改_过去的订单和钱都不变(base, case):
    d, T, L = base
    rng = np.random.default_rng(case)
    i = int(rng.integers(400, d.s.n - 5))
    while not d.s.full[i]:
        i += 1
    m = 382 if case < 8 else int(rng.integers(40, 389))  # 前 8 组就是“改 15:52 以后”，其余随机时刻
    T2, L2 = scramble(d, i, m, rng).run(log=True)
    day = d.days[i]
    cut = lambda x: x[(x.日期 < day) | ((x.日期 == day) & (x.分钟 < m))][["日期", *COLS]].reset_index(drop=True)
    a, b = cut(L), cut(L2)
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    pd.testing.assert_frame_equal(T[:day].iloc[:-1], T2[:day].iloc[:-1], check_exact=True)  # 前一天为止整张账都一样


def test_篡改确实会改到后面(base):
    d, T, L = base
    T2, _ = scramble(d, 1500, 382, np.random.default_rng(1)).run(log=True)
    assert abs(T2.nav.iloc[-1] / T.nav.iloc[-1] - 1) > .01


def test_订单流水能还原现金持仓和每日净值(base):
    d, T, L = base
    cash, have = 1e4, dict(TQQQ=0.0, QQQM=0.0, SGOV=0.0)
    by = dict(list(L.groupby("日期")))
    ix = {x: i for i, x in enumerate(d.days)}
    prev = None
    for day, nav in T.nav.items():
        i = ix[day]
        if prev is not None:
            cash += min(cash, 0) * .0675 / 360 * (day - prev).days + sum(have[s] * d.D[s]["div"][i] for s in ("QQQM", "SGOV"))
        prev = day
        for r in by.get(day, L[:0]).itertuples():
            cash -= r.股数 * r.价 + abs(r.股数) * r.价 * 1e-4 + max(-r.股数, 0) * r.价 * 3e-5
            have[r.代码] += r.股数
            assert abs(cash - r.现金后) < 1e-6 and have[r.代码] == r.持股后
            assert r.价 == d.D[r.代码]["o"][i, int(r.分钟)]  # 每单都是这只基金自己的真实价
        assert have["TQQQ"] == 0  # 日内从不过夜
        assert abs(cash + sum(have[s] * d.D[s]["close"][i] for s in ("QQQM", "SGOV")) - nav) < 1e-6
    assert (L.股数 == L.股数.round()).all()


def flat_world(way, n=40, price=100.0):
    """价格不动的假行情，专门数成本。"""
    d = ev.Desk()
    D = {"days": d.days}
    for s, p in (("QQQ", 300.0), ("TQQQ", price), ("QQQM", 100.0), ("SGOV", 100.0)):
        D[s] = {"o": np.full((d.s.n, 390), p), "c": np.full((d.s.n, 390), p), "v": np.full((d.s.n, 390), 1e6), "close": np.full(d.s.n, p), "div": np.zeros(d.s.n)}
    k = ev.Desk(d.s, D)
    w = np.zeros((d.s.n, len(ev.DEC)))
    i = int(np.flatnonzero((d.days >= "2024-03-04"))[0])
    w[i, 3:9] = way
    day = str(d.days[i].date())
    return k.run(way=w, w=np.zeros(d.s.n), bills=False, size=np.full(d.s.n, .3), start=day, end=day, log=True)


def test_手算_3000美元敞口只按1000美元收滑点():
    T, L = flat_world(1.0)  # 1 万美元 × 0.3 倍 = 3,000 美元 QQQ 等效 → 1,000 美元 TQQQ = 10 股
    assert L.股数.tolist() == [10, -10] and L.价.tolist() == [100, 100]
    assert np.allclose(L.滑点, [.10, .10])  # 1,000 × 1bp
    assert np.allclose(L.规费, [0, .03])  # 只有卖出收，1,000 × 0.3bp
    assert T.nav.iloc[0] == pytest.approx(1e4 - .23)
    assert T.日内满仓等效倍.iloc[0] == pytest.approx(.3) and T.日内成交额.iloc[0] == pytest.approx(2000)
    assert T.最大保证金占用倍.iloc[0] == pytest.approx(1000 * 2 / 1e4, rel=1e-3)


def test_手算_做空先收规费():
    T, L = flat_world(-1.0)
    assert L.股数.tolist() == [-10, 10] and np.allclose(L.规费, [.03, 0]) and T.nav.iloc[0] == pytest.approx(1e4 - .23)


def test_合计不超过1点9倍额度(base):
    d, T, L = base
    # 下单那一刻守 1.9 倍；之后只会因价格走动略超
    assert T.最大保证金占用倍.max() < 2.15 and T.最大等效倍.max() < 2.5


def test_六份同一刻只动一份_合并已做足(base):
    d, _, _ = base
    s = d.s.tranche()
    k = d.s.full
    step = np.abs(np.diff(np.c_[np.zeros(len(s)), d.way], axis=1))[k]
    assert step.max() <= 2 / 6 + 1e-9
