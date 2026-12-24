"""报价成本、逐笔、限空日期、重抽、五年抽样、登记指纹。"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s3_short as S3  # noqa
import s4_exec as S4  # noqa
import s5_risk as S5  # noqa
from base import E, HERE, K, M, ROOT, VS, days, play, px, quotes  # noqa


def test_seal_and_originals():
    for a in (["python3", str(HERE / "scripts/seal.py"), "verify"], ["python3", str(ROOT / "phase3_review/originals.py"), "verify"]):
        r = subprocess.run(a, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_registration_committed_before_results():
    g = lambda p: subprocess.run(["git", "log", "--format=%ct", "--diff-filter=A", "--", p], cwd=ROOT, capture_output=True, text=True).stdout.split()
    reg = g("exec_review/config/登记.json")
    res = g("exec_review/results/s1_基线.csv")
    assert reg and (not res or int(reg[-1]) < int(res[-1]))


def test_cost_matrix_by_hand():
    q = quotes().query("代码 == 'TQQQ'").iloc[7]
    i, m = days.get_loc(pd.Timestamp(q.日期)), int(q.分钟)
    b, s, kb, ks = S4.matrix("TQQQ", "到达后")
    o = px("TQQQ")["o"][i, m]
    assert abs(b[i, m] - (q.到达后_卖一 / o - 1)) < 1e-12 and abs(s[i, m] - (1 - q.到达后_买一 / o)) < 1e-12
    assert kb[i, m] == q.到达后_卖量 * (1 if q.日期 >= "2025-11-03" else 100)


def test_quotes_never_look_ahead():
    q = quotes()
    a, t, b = (pd.to_timedelta(q[c]) for c in ("看得到_时刻", "目标时刻", "到达后_时刻"))
    assert (a.dropna() <= t[a.notna()]).all() and (b.dropna() >= t[b.notna()]).all()  # 存档只到微秒，刚过目标时刻不到 1 微秒的会显示成相等


def test_tick_fill():
    d = days[-1]
    L = pd.DataFrame({"腿": [0, 0], "状态": [0, 0], "日期": [d, d], "成交分钟": [40, 50], "股数": [30.0, -500.0], "价": [100.0, 100.0]})
    T = {("TQQQ", str(d.date()), 40): np.array([[100.0, 10], [101.0, 100]]), ("TQQQ", str(d.date()), 50): np.array([[99.0, 100]])}
    b, s, miss = S4.tick_matrix(L, "TQQQ", T)
    i = days.get_loc(d)
    assert abs(b[i, 40] - (10 * 100 + 20 * 101) / 30 / 100 + 1) < 1e-12 and miss == 1 and np.isnan(s[i, 50])  # 吃不够的不算成交价


def test_ssr_dates():
    b, on = S3.ssr("TQQQ")
    i = days.get_loc(pd.Timestamp("2020-03-12"))
    t = M.table("TQQQ")
    pre = px("TQQQ")["close"][i - 1]
    m = int(np.flatnonzero(t["l"][i] * t["f"][i] <= .9 * pre)[0])
    assert on[i] and b[i + 1] == 0 and (b[i] == 0 if on[i - 1] else b[i] == m + 1)
    split = np.flatnonzero(px("TQQQ")["ratio"] != 1)
    assert len(split) and not on[split].all()  # 拆股日不会被当成大跌


def test_random_bans():
    a, b = S3.ban_days(.1, 3), S3.ban_days(.1, 3)
    off = (a[K] == 0).mean()
    assert (a == b).all() and .1 <= off < .11 and (a[~K] == 390).all() and not (a == S3.ban_days(.1, 4)).all()


def test_high_vol_uses_past_only(monkeypatch):
    a = S3.high_vol()
    s = dict(M.signals("QQQ"))
    s["size"] = s["size"].copy()
    s["size"][2000:] *= .3
    monkeypatch.setattr(S3.M, "signals", lambda x: s)
    assert (S3.high_vol()[:2000] == a[:2000]).all()


def test_paired_blocks():
    g = np.random.default_rng(1)
    r = g.normal(5e-4, .01, 2000)
    z = np.zeros(2000)
    assert np.abs(S4.blocks(r, r, z, 21, 500, 1)).max() < 1e-12
    o = S4.blocks(r + 1e-4, r, z, 21, 4000, 1)
    want = (1 + r + 1e-4).prod() ** (252 / 2000) - (1 + r).prod() ** (252 / 2000)
    assert abs(o[:, 0].mean() - want) < .001 and (o[:, 0] > 0).all()


@pytest.mark.parametrize("v", VS)
def test_minute_drawdown(v):
    """每天四个数合成的盘中回撤＝把 107 万个分钟净值连起来直接算；也等于引擎自己记的。"""
    T, _, mv = play(v, keep=True)
    d = S5.day4(T, mv)
    path = np.r_[1e4, S5.wide(T, mv).ravel()]
    want = (1 - path / np.maximum.accumulate(path)).max()
    v_, p, g = 1.0, 1.0, 0.0
    for lo, hi, dd, c in d:
        g, p, v_ = max(g, 1 - v_ * lo / p, dd), max(p, v_ * hi), v_ * c
    assert abs(g - want) < 1e-12 and abs(want - (1 - T.盘中最低 / T.盘中最高.cummax()).max()) < 5e-3
    o = S5.five(d, 1260, 21, 200, 1)
    assert (o[:, 2] >= o[:, 1] - 1e-12).all() and (o == S5.five(d, 1260, 21, 200, 1)).all()
