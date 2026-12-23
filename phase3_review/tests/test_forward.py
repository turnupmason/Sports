"""第 9 项：缺日志、重复启动、没报价、对账失败，哪一种都不能自动算通过，也不能拿重放顶。python3 -m pytest tests/test_forward.py"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forward_status as S  # noqa

DAY, V = "2026-12-28", ("B", "C", "D", "F")
Q = {"买一": 1.0, "卖一": 1.01, "时刻": "x"}


def row(v="B", t="10:00", late=4, **k):
    at = S.pd.Timestamp(f"{DAY} {t}", tz="America/New_York")
    return dict(版本=v, 规则版本="abc", 日期=DAY, 目标时刻=t, 记录时间=str(at + S.pd.Timedelta(seconds=late)), 数据来源="sip+iex", 行情时间戳="x", 输入={}, 判断=0, 判断前持仓=0, 目标持仓=0, 净值=1e4, 看得到的报价=Q, 到达后首个报价=Q) | k


def full(**k):
    return [row(v, t, **k) | {"来源": "当场"} for v in V for t in S.TIMES]


GOOD = dict(orders=[{"状态": "全部成交"}], broker={"QQQM": 13}, book={"QQQM": 13}, money=dict.fromkeys(V, 1e4))


def test_good_day():
    d = S.judge(DAY, full(), **GOOD)
    assert d["当场判断完整"] and d["各版本可配对"] and d["模拟成交可核对"] and not d["故障或缺数据"]


def test_74_moments():
    assert len(S.TIMES) == 74 and S.TIMES[0] == "10:00" and S.TIMES[71] == "15:55"


def test_missing_log_never_passes_and_replay_does_not_help():
    d = S.judge(DAY, [], **GOOD, replay=True)
    assert d["故障或缺数据"] and not d["当场判断完整"] and not d["各版本可配对"] and d["只有事后重算"]
    one_short = full()[:-1]
    assert not S.judge(DAY, one_short, **GOOD, replay=True)["当场判断完整"]
    fake = [r | {"来源": "收盘后重放"} for r in full()]
    assert not S.judge(DAY, fake, **GOOD, replay=True)["当场判断完整"]


def test_double_start_refused(tmp_path):
    f = tmp_path / "a.jsonl"
    S.record(f, row())
    with pytest.raises(S.Refuse, match="已经记过"):
        S.record(f, row())
    assert len(S.read(f)) == 1


def test_late_or_incomplete_record_refused(tmp_path):
    f = tmp_path / "a.jsonl"
    with pytest.raises(S.Refuse, match="不算当场"):
        S.record(f, row(late=3600))
    with pytest.raises(S.Refuse, match="不算当场"):
        S.record(f, row(late=-5))
    x = row()
    del x["输入"]
    with pytest.raises(S.Refuse, match="缺字段"):
        S.record(f, x)
    assert not S.read(f)


def test_no_quote_is_a_fault():
    d = S.judge(DAY, full(看得到的报价=None), **GOOD)
    assert d["故障或缺数据"] and "没存到报价" in d["原因"]


@pytest.mark.parametrize("k", [dict(orders=None), dict(orders=[{"状态": "不明"}]), dict(broker=None), dict(broker={"QQQM": 12})])
def test_unreconciled(k):
    d = S.judge(DAY, full(), **GOOD | k)
    assert d["故障或缺数据"] and not d["模拟成交可核对"]


def test_different_money_not_comparable():
    d = S.judge(DAY, full(), **GOOD | dict(money={"B": 1e4, "C": 1e4, "D": 9999, "F": 1e4}))
    assert not d["各版本可配对"]
    assert not S.judge(DAY, full(), **GOOD | dict(money=None))["各版本可配对"]


def test_fault_days_stay_in_nav_and_denominator():
    a, b = S.judge(DAY, full(), **GOOD), S.judge("2026-12-29", [], **GOOD, replay=True)
    c = S.count([a, b])
    assert c["故障率"] == .5 and c["故障率分母"] == 2 and c["市场交易日"] == 2
    n = S.nav([a, b], {DAY: 10000.0, "2026-12-29": 9900.0})
    assert list(n.净值) == [10000.0, 9900.0]
    n = S.nav([a, b], {DAY: 10000.0})
    assert len(n) == 2 and "待补" in n.备注[1]
