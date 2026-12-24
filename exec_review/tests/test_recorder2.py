"""第二版记录程序：全部离线（假时钟、历史行情、假接口），不连券商，不动现在挂着的那一份。"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from base import E, ROOT, play  # noqa

HERE = Path(__file__).resolve().parents[1]
# 现有的七条测试原样拿来跑第二版：把它 import 的 recorder 换成第二版
spec = importlib.util.spec_from_file_location("recorder", HERE / "forward/recorder.py")
R = sys.modules["recorder"] = importlib.util.module_from_spec(spec)
src = (HERE / "forward/recorder.py").read_text().replace("ROOT = HERE.parent\n", f"ROOT = Path({str(ROOT)!r})\n")  # 启用后它在 forward_live 里，上一层就是项目；这里多一层
exec(compile(src, str(HERE / "forward/recorder.py"), "exec"), R.__dict__)
spec = importlib.util.spec_from_file_location("old_tests", ROOT / "forward_live/test_recorder.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)
assert O.R is R
sys.path.insert(0, str(ROOT / "strategy_research_phase5/scripts"))
import acct  # noqa
O.A5 = acct
o_, c_, _, cl_, dv_, _ = (x[0] for x in E.block(("IEF",)))
O.DESK.D["IEF"] = {"o": o_, "c": c_, "close": cl_, "div": dv_}
SAID = {s: {"id": s, "shortable": True, "easy_to_borrow": True, "borrow_status": "easy_to_borrow", "tradable": True, "margin_requirement_long": "75" if s == "TQQQ" else "30", "margin_requirement_short": "100" if s == "TQQQ" else "30"} for s in R.SYM}


@pytest.fixture(autouse=True)
def fake_broker(monkeypatch):
    monkeypatch.setattr(R, "broker_says", lambda: {"可借": SAID, "机器人账户": {"buying_power": "16398.1"}, "查询时间": "x"})


test_BCD_same_as_engine = O.test_same_orders_and_money_as_engine
test_restart = O.test_restart_continues
test_F_monthly = O.test_monthly_two_to_one_without_borrowing


def test_never_places_orders():
    assert not any(x in src for x in ('"POST"', '"DELETE"', '"PATCH"', '"PUT"', "bot.order", "bot.move", "bot.flat"))


def test_E_same_as_engine():
    """七成 A2 自己一本账，和引擎的七成 A2 逐单相同；而且不等于 A2 的股数乘 0.7。"""
    T, _, L = play("七成A2", bp=dict.fromkeys(("TQQQ", "QQQ", "QQQM", "SGOV"), O.BP), start=O.A, end=O.Z, part=0.0, fix=False, log=True)
    want = [(O.DESK.days.get_loc(d), int(m), s, int(q)) for d, m, s, q in zip(L.日期, L.成交分钟, L.代码, L.股数)]
    got, navs = O.replay("E")
    assert len(got) > 500 and got == want
    assert np.abs(np.array(navs) / T.nav.to_numpy() - 1).max() < 1e-5
    c, _ = O.replay("C")
    a = {(i, m, s): q for i, m, s, q in c}
    assert sum(round(a[i, m, s] * .7) != q for i, m, s, q in got if (i, m, s) in a) > 100


def test_G_same_as_engine():
    """A2＋月末国债＋15:59 一起调：和第五阶段的账户引擎逐单相同；哪几晚放国债也和引擎一致。"""
    A, D, s = O.A5, O.DESK.D, O.DESK.s
    T, L = A.run(bond="IEF", late=True, bp={x: (O.BP,) * 3 for x in A.NAMES}, start=O.A, end=O.Z, log=True)
    want = sorted((A.days.get_loc(d), int(m), x, int(q)) for d, m, x, q in zip(L.日期, L.分钟, L.代码, L.股数))
    txt, b, got, navs = [str(d.date()) for d in A.days], R.Book("G"), [], []
    bond = [R.bond_night(d, txt[max(i - 30, 0):i + 31]) for i, d in enumerate(txt)]
    bond[-6:] = [False] * 6  # 样本停在 12-22，这个月没走完，数不出还剩几天
    assert bond == A.window().tolist() and sum(bond) > 500
    for n, i in enumerate(np.flatnonzero((A.days >= O.A) & (A.days <= O.Z))):
        if n:
            b.night(int(O.DESK.gap[i]), {x: D[x]["div"][i] for x in ("QQQM", "SGOV", "IEF")})
        for m in sorted([*O.ev.DEC, 388]) if s.full[i] else ():
            px = {x: D[x]["c"][i, m] for x in R.SYM}
            ask = lambda x, side: D[x]["o"][i, m + 1] * (1 + side * O.BP * 1e-4)
            if m == 388:
                done = b.fill("TQQQ", -b.have["TQQQ"], ask) + b.rebalance(s.w[i] * R.SWING, s.nxt[i], px, ask, bond[i])
            else:
                if b.full is None:
                    b.size(px, D["TQQQ"]["o"][i, 0], s.size[i])
                if O.DESK.stale[i, m]:
                    continue
                done = b.fill("TQQQ", b.intraday(O.DESK.way[i, (m - 29) // 5]), ask)
            got += [(i, m + 1, x, q) for x, q, _ in done]
        navs.append(b.nav({x: D[x]["close"][i] for x in R.SYM}))
    assert len([x for x in got if x[2] == "IEF"]) > 50 and sorted(got) == want
    assert np.abs(np.array(navs) / T.nav.to_numpy() - 1).max() < 1e-5


def test_day_crash_restart(tmp_path, monkeypatch):
    """整天跑、中途断电、重启接着记：六本账 74 个时刻都在，没单子的时刻也有一行；指纹一环扣一环；改一个字就查得出来。"""
    O.fake_day(monkeypatch, tmp_path, "2026-12-15", "09:24")
    O.fake_day(monkeypatch, tmp_path, "2026-12-16", "09:24", crash="13:07")
    rows = O.fake_day(monkeypatch, tmp_path, "2026-12-16", "13:08")
    assert len(rows) == 6 * 74 and all(len([r for r in rows if r["版本"] == v]) == 74 for v in R.RULES)
    f = tmp_path / "2026-12-16.jsonl"
    R.chain(f)
    j = R.S.judge("2026-12-16", rows, [], "空", "空", versions=tuple(R.RULES), money=dict.fromkeys(R.RULES, 1e4))
    assert j["当场判断完整"] and j["各版本可配对"] and not j["故障或缺数据"], j["原因"]
    need = {"配置指纹", "借券和购买力", "影子初始保证金占净值", "报价年龄秒", "报价来源", "影子单", "上一行指纹", "记录时间", "判断", "目标持仓", "判断前持仓", "净值"}
    assert all(need <= set(r) for r in rows)
    assert any(r["影子单"] == "这次不用动" for r in rows)
    x = f.read_text()
    f.write_text(x.replace('"净值": ', '"净值": 1', 1))
    with pytest.raises(R.S.Refuse):
        R.chain(f)


def test_late_start_is_missing_not_backfilled(tmp_path, monkeypatch):
    rows = O.fake_day(monkeypatch, tmp_path, "2026-12-15", "12:00")
    ev = R.S.read(tmp_path / "2026-12-15.events.jsonl")
    assert min(r["目标时刻"] for r in rows) >= "12:00" and len([e for e in ev if e["类"] == "漏记"]) == 24
    assert not R.S.judge("2026-12-15", rows, [], "空", "空", versions=tuple(R.RULES), money=dict.fromkeys(R.RULES, 1e4))["当场判断完整"]
    with pytest.raises(R.S.Refuse):  # 事后补一行，拒收
        R.S.record(tmp_path / "2026-12-15.jsonl", {**rows[0], "目标时刻": "10:00", "记录时间": "2026-12-15T16:30:00-05:00"})
    replay = [{**r, "来源": "重放"} for r in rows]
    assert R.S.judge("2026-12-15", replay, [], "空", "空", replay=True, versions=tuple(R.RULES))["只有事后重算"]


def test_no_borrow_no_new_short():
    b = R.Book("C")
    b.full = 100.0
    assert b.intraday(-1.0) == -100 and b.intraday(-1.0, False) == 0
    b.have["TQQQ"] = 60
    assert b.intraday(-1.0, False) == -60  # 多仓照平，不反手
    b.have["TQQQ"] = -100
    assert b.intraday(0.0, False) == 100 and b.intraday(-1.0, False) == 0  # 空仓能买回，不加
    assert not R.lendable({"没拿到": "断网"}, "TQQQ") and R.lendable({"可借": SAID}, "TQQQ")


def test_double_start_and_half_day(tmp_path, monkeypatch):
    old = R.fcntl.flock

    def busy(*a):
        raise BlockingIOError
    monkeypatch.setattr(R.fcntl, "flock", busy)
    with pytest.raises(SystemExit):
        O.fake_day(monkeypatch, tmp_path, "2026-12-15", "09:24")
    monkeypatch.setattr(R.fcntl, "flock", old)
    today = str(R.datetime.now(R.bot.NY).date())  # 假时钟还停在 12-15 这天，把它说成 13:00 收市
    monkeypatch.setattr(R.bot, "call", lambda m, u: [{"date": today, "close": "13:00"}])
    with pytest.raises(SystemExit):
        R.main()
    assert [e["类"] for e in R.S.read(tmp_path / f"{today}.events.jsonl")] == ["重复启动", "半日市"]


def test_network_down_is_logged(tmp_path, monkeypatch):
    """四个时刻断网：记成断线，那几个时刻就是缺，后面接着记。"""
    f = R.bot.target

    def target(today, past, m):
        if 99 <= m <= 114:
            raise ConnectionError("断网")
        return f(today, past, m)
    monkeypatch.setattr(R.bot, "target", target)
    rows = O.fake_day(monkeypatch, tmp_path, "2026-12-15", "09:24")
    ev = R.S.read(tmp_path / "2026-12-15.events.jsonl")
    assert [e["类"] for e in ev] == ["断线"] * 4 and len(rows) == 6 * 70 and rows[-1]["目标时刻"] == "15:59"


def test_b_shadow_against_paper():
    import pandas as pd
    rows = [{"版本": "B", "目标时刻": "10:30", "成交": [{"代码": "TQQQ", "股数": 5, "价": 80.0}]}, {"版本": "B", "目标时刻": "15:59", "成交": [{"代码": "TQQQ", "股数": -5, "价": 81.0}]}]
    o = pd.DataFrame([{"信号产生时间": "10:30", "代码": "TQQQ", "买卖": "buy", "模拟_成交量": 5, "模拟_成交价": 80.04}, {"信号产生时间": "15:59", "代码": "TQQQ", "买卖": "sell", "模拟_成交量": 4, "模拟_成交价": 81.0}])
    p = R.match_b(rows, o)
    assert [x["结论"] for x in p] == ["一致", "股数不同"] and abs(p[0]["差bp（正＝模拟盘更差）"] - 5) < 1e-6
    day = {"当场判断完整": True, "各版本可配对": True, "模拟成交可核对": True}
    assert R.accept([day] * 19, p[:1])["结论"] == "还不能判"
    assert R.accept([day] * 20, p[:1])["结论"].startswith("执行合格") and R.accept([day] * 20, p)["结论"] == "没过"


def test_enable_disable_rollback(tmp_path):
    """在临时副本里启用、停用：第一版一个字节不差地回来；机器人和记录不动；已有正式记录时不许换。"""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "exec_review/forward").mkdir(parents=True)
    for f in ("recorder.py", "enable.sh", "disable.sh"):
        shutil.copy(HERE / "forward" / f, tmp_path / "exec_review/forward")
    shutil.copytree(ROOT / "forward_live", tmp_path / "forward_live", ignore=shutil.ignore_patterns("__pycache__"))
    if (v1 := tmp_path / "forward_live/v1/recorder.py").exists():  # 现场已经启用，副本先退回第一版再试
        shutil.move(v1, tmp_path / "forward_live/recorder.py")
        v1.parent.rmdir()
    shutil.rmtree(tmp_path / "forward_live/records", ignore_errors=True)
    shutil.copy(ROOT / "daybot.py", tmp_path)
    L, bot = tmp_path / "forward_live/recorder.py", tmp_path / "daybot.py"
    a, b = sha(L), sha(bot)
    go = lambda f: subprocess.run(["sh", str(tmp_path / "exec_review/forward" / f)], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "LIVE"})
    x = go("enable.sh")
    assert x.returncode == 0 and "2026-12-28" in x.stdout and sha(L) == sha(HERE / "forward/recorder.py") and go("enable.sh").returncode == 1
    assert go("disable.sh").returncode == 0 and sha(L) == a and sha(bot) == b and not (tmp_path / "forward_live/v1").exists() and go("disable.sh").returncode == 1
    (tmp_path / "forward_live/records").mkdir(exist_ok=True)
    (tmp_path / "forward_live/records/2026-12-28.jsonl").write_text(json.dumps({}) + "\n")
    assert go("enable.sh").returncode == 1 and sha(L) == a
