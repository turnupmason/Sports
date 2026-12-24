"""第三阶段前向层的测试，不联网：假服务器借第二阶段 test_forward.py 的。
python3 -m pytest -q test_forward3.py
python3 test_forward3.py 2026-10-01 2026-12-22 输出目录      历史回放：逐日跑、整段跑、引擎直接跑，三样逐格比（可中断续跑）"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Forward_Testing"), str(HERE.parent / "strategy_research_phase2/Tests")]
import forward3 as M  # noqa
import test_forward as T  # noqa
from test_forward import DAYS, world  # noqa  四天随机行情：12-23、12-24 半天、12-28、12-29

F, G, CAND = M.F, M.G, M.F.CAND
BP = {"TQQQ": {"normal": 1.8, "swing_1551": 2.0, "flat_1559": 3.0}, "QQQM": {"normal": .8}, "SGOV": {"normal": .5}, "IEF": {"normal": .6}}


def point(mp, tmp, first, pair):
    """T.setup 之后再把第三阶段这层指到临时目录。first：B、C、D、F 的冻结日；pair：配对起点。"""
    mp.setattr(F, "CAND", CAND)
    F.CFG["C"]["冻结日"] = first
    for k, v in {"OUT": tmp / "records3", "STORE": tmp / "store3"}.items():
        mp.setattr(G, k, v)
    mp.setattr(M, "REPORTS", tmp / "reports")
    mp.setattr(M, "COST", tmp / "cost_model.json")
    cfg = json.loads(json.dumps(M.CFG))
    cfg["D"]["冻结日"] = cfg["F"]["冻结日"] = first
    cfg["配对"] = {"配对1": {"起点": pair, "账户": ["B", "C", "D", "F"]}}
    cfg["机器人日志"] = [str(tmp / "live/*.log")]
    mp.setattr(M, "CFG", cfg)
    (tmp / "live").mkdir(exist_ok=True)


def go(fake, day, at="16:30"):
    now = pd.Timestamp(f"{day} {at}", tz=T.NY)
    fake.now = now

    class Clock(T.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.to_pydatetime()
    F.datetime = Clock
    M.main(now.to_pydatetime())


@pytest.fixture
def w3(world, monkeypatch, tmp_path):  # noqa
    point(monkeypatch, tmp_path, DAYS[0], DAYS[2])
    (tmp_path / "cost_model.json").write_text(json.dumps({"bp": BP}))
    return world


def daily(**k):
    t = M.num(G.read("daily"), "净值", "日收益", "净收益", "滑点", "分红", "利息", "规费", "毛收益", "成交笔数", "缺报价笔数", "成交金额")
    for c, v in k.items():
        t = t[t[c] == v]
    return t


def write_log(tmp, d, lines, name=None):
    f = tmp / "live" / (name or f"{d}.log")
    f.write_text(f"{d[5:]} 09:25 今天仓位 0.98 倍\n" + "".join(x + "\n" for x in lines))
    return f


def same(a, b):
    """两份记录逐格比，存档时间这类不算。"""
    for f in sorted(Path(a).glob("*.csv")):
        x, y = (pd.read_csv(Path(q) / f.name, dtype=str, keep_default_na=False, encoding="utf-8-sig") for q in (a, b))
        if f.stem == "anomalies":
            continue
        drop = [c for c in x if c == "存档时间" or f.stem == "checkpoints" and c == "数字"]  # 实际持仓只有当天能查，补跑的会少几项对账，这是本来就知道的差别
        pd.testing.assert_frame_equal(x.drop(columns=drop), y.drop(columns=drop), obj=f.stem)


# ---------- 四口径、配对账 ----------
def test_four_bases_and_pairs(w3):
    go(w3, DAYS[-1])
    t = daily()
    assert set(t[t.组 == "原账"].账户) == set("ABCDF") and set(t[t.组 == "配对1"].账户) == set("BCDF")  # E 没有标的，跳过
    assert set(t[t.账户 != "A"].口径) == set(M.BASES)
    pair = t[t.组 == "配对1"]
    assert pair.日期.min() == DAYS[2] and np.allclose((pair.净值 - pair.净收益)[pair.日期 == DAYS[2]], 10000)
    old = F.read("daily_B").净值.astype(float).to_numpy()
    assert np.allclose(daily(组="原账", 账户="B", 口径=M.ONE).净值, old, atol=1e-9)  # 1bp 那本就是旧账 B
    x = t[t.账户 != "A"]
    assert np.abs(x.毛收益 + x.利息 + x.分红 - x.滑点 - x.规费 - x.净收益).max() < 1e-6
    assert (daily(口径=M.ZERO).滑点 == 0).all()
    # 历史口径：逐笔按时段收钱
    tr = M.num(G.read("trades"), "成交价_零滑点", "成交价_历史报价估算", "股数", "历史估算bp", "真实成本bp", "半价差bp", "延迟漂移bp", "分钟")
    want = [BP.get(s, {}).get(M.slot(m), BP.get(s, {}).get("normal", .35)) for s, m in zip(tr.代码, tr.分钟)]
    assert np.allclose(tr.历史估算bp, want) and {380 + 1, 389} & set(tr.分钟)
    assert np.allclose((tr.成交价_历史报价估算 / tr.成交价_零滑点 - 1) * 1e4 * np.sign(tr.股数), want)
    # 假报价是开盘价上下各 1bp：真实口径该和固定 1bp 几乎一样；半价差加漂移等于总成本
    assert np.allclose(tr.真实成本bp, 1) and np.allclose(tr.半价差bp + tr.延迟漂移bp, tr.真实成本bp, atol=1e-3)
    a, b = daily(组="配对1", 口径=M.REAL), daily(组="配对1", 口径=M.ONE)
    assert np.abs(a.净值.to_numpy() - b.净值.to_numpy()).max() < .01
    assert set(G.read("cost_used").来源) == {"cost_model.json " + M.hashlib.sha256(M.COST.read_bytes()).hexdigest()[:10], "第二阶段 s1_quotes_bp.json"}  # QQQ 文件里没有，退回第二阶段


def test_f_is_two_thirds_monthly(w3):
    go(w3, DAYS[-1])
    f, t = daily(组="配对1", 账户="F", 口径=M.ZERO), G.read("trades")
    t = t[(t.组 == "配对1") & (t.账户 == "F")]
    assert set(t.日期) == {DAYS[2]} and set(t.代码) == {"QQQ", "SGOV"} and set(t.分钟) == {"381"}
    i = F.World({d: F.load(d) for d in DAYS}).D["QQQ"]["close"][-2]
    q = float(t[t.代码 == "QQQ"].股数.iloc[0])
    assert abs(q * i / f.净值.iloc[0] - 2 / 3) < .06 and float(f.成交笔数.iloc[1]) == 0


def test_d_trades_qqq(w3):
    go(w3, DAYS[-1])
    t = G.read("trades")
    assert "TQQQ" not in set(t[t.账户 == "D"].代码) and "TQQQ" in set(t[t.账户 == "C"].代码)


def test_a_restated(w3):
    w3.orders = [T.order(DAYS[0], 30, "TQQQ", 30, 50.0), T.order(DAYS[0], 60, "TQQQ", -30, 51.0), T.order(DAYS[2], 381, "QQQM", 5, 270.0)]
    go(w3, DAYS[-1])
    assert np.allclose(daily(账户="A", 口径="券商模拟成交").净值, F.read("daily_A").净值.astype(float), atol=1e-9)
    z, o, h = (daily(账户="A", 口径=b).set_index("日期") for b in (M.ZERO, M.ONE, M.HIST))
    assert np.isclose((z.净值 - o.净值)[DAYS[0]], o.成交金额[DAYS[0]] * 1e-4, atol=.001) and h.滑点[DAYS[0]] == pytest.approx(1.8e-4 * h.成交金额[DAYS[0]])


def test_cost_file_change_only_moves_later_days(w3):
    go(w3, DAYS[0])
    before = (G.OUT / "daily.csv").read_text()
    M.COST.write_text(json.dumps({"bp": {"TQQQ": {"normal": 9}}}))
    go(w3, DAYS[-1])
    t = G.read("cost_used").set_index(["日期", "代码", "时段"]).bp.astype(float)
    assert (t[DAYS[0], "TQQQ", "normal"], t[DAYS[2], "TQQQ", "normal"]) == (1.8, 9)
    assert set(before.splitlines()) <= set((G.OUT / "daily.csv").read_text().splitlines()) and "重算和旧记录不同" not in set(G.read("anomalies").类别)


# ---------- 报价 ----------
def test_bad_or_missing_quotes(w3, monkeypatch):
    real = T.Fake.__call__
    bad = {"quotes": []}
    monkeypatch.setattr(T.Fake, "__call__", lambda self, url, tries=3: bad if "/quotes" in url else real(self, url))
    go(w3, DAYS[0])
    x, h = daily(口径=M.REAL, 账户="B", 组="原账"), daily(口径=M.HIST, 账户="B", 组="原账")
    assert x.缺报价笔数.iloc[0] == x.成交笔数.iloc[0] > 0 and np.isclose(x.净值, h.净值).all()
    for q in ({"bp": 0, "ap": 5}, {"bp": 5.1, "ap": 5}, {"bp": 5, "ap": 6}):
        M.BOOK[DAYS[0]] = {"TQQQ-30": q | {"t": f"{DAYS[0]}T15:00:05Z"}}
        assert M.quote(DAYS[0], "TQQQ", 30) is None
    M.BOOK[DAYS[0]] = {"TQQQ-30": {"bp": 5, "ap": 5.001, "t": f"{DAYS[0]}T15:00:05Z"}, "TQQQ-31": {"bp": 5, "ap": 5.001, "t": f"{DAYS[0]}T15:09:05Z"}}
    assert M.quote(DAYS[0], "TQQQ", 30) and M.quote(DAYS[0], "TQQQ", 31) is None  # 晚了 8 分钟的不算


def test_quote_outage_waits_then_fills(w3, tmp_path):
    w3.down = "/quotes"
    go(w3, DAYS[0])
    assert not len(daily(口径=M.REAL, 组="原账").query("账户 in ['B','C','D']")) and len(daily(口径=M.HIST, 账户="B")) == 1
    assert "报价待补" in set(G.read("anomalies").类别)
    w3.down = ""
    go(w3, DAYS[0])
    assert len(daily(口径=M.REAL, 账户="B")) == 1 and len(G.read("trades"))


# ---------- 异常日子 ----------
def test_halt_day(w3):
    T.cut(w3, DAYS[0], 60, 75)
    go(w3, DAYS[0])
    s = G.read("signals_replay").astype({"分钟": int}).set_index("分钟")
    assert s.重放_目标[69] == "" and s.重放_目标[89] != ""  # 停了 5 分钟以上那几次不动
    assert len(daily(账户="B", 口径=M.REAL)) == 1 and "熔断或停牌" in (M.REPORTS / f"日报_{DAYS[0]}.md").read_text()


def test_missed_days_equal_daily(w3, tmp_path, monkeypatch):
    for d in DAYS:
        go(w3, d)
    one = tmp_path / "records3"
    for k, v in ((F, "OUT"), (F, "STORE"), (G, "OUT"), (G, "STORE")):
        monkeypatch.setattr(k, v, tmp_path / "again" / f"{id(k)}{v}")
    go(w3, DAYS[-1])  # 漏跑三天，最后一天一次补齐
    same(one, G.OUT)
    n = len(w3.asked)
    before = {f.name: f.read_bytes() for f in G.OUT.glob("*.csv")}
    go(w3, DAYS[-1])
    assert {f.name: f.read_bytes() for f in G.OUT.glob("*.csv")} == before and sum("/quotes" in u for u in w3.asked[n:]) == 0  # 再跑一次什么都不变，也不重复问报价


def test_interrupted_then_rerun(w3, tmp_path, monkeypatch):
    real, n = G.save, []
    def cut_off(name, df):
        n.append(name)
        if len(n) == 4:
            raise KeyboardInterrupt
        real(name, df)
    monkeypatch.setattr(G, "save", cut_off)
    with pytest.raises(KeyboardInterrupt):
        go(w3, DAYS[0])
    monkeypatch.setattr(G, "save", real)
    (G.STORE / f"quotes_{DAYS[0]}.json").write_text('{"TQQQ-3')
    go(w3, DAYS[0])
    one = shutil.copytree(G.OUT, tmp_path / "one")
    for f in G.OUT.glob("*.csv"):
        f.unlink()
    go(w3, DAYS[0])
    same(one, G.OUT)


@pytest.mark.parametrize("how", [None, b"", b"\n", b"\0" * 40, "半"])
def test_empty_or_broken_records(w3, tmp_path, how):
    write_log(tmp_path, DAYS[0], ["10:00 价 670.1 判断 0.00"])
    go(w3, DAYS[0])
    good = shutil.copytree(G.OUT, tmp_path / "good")
    for f in G.OUT.glob("*.csv"):
        raw = f.read_bytes()
        f.unlink() if how is None else f.write_bytes(raw[:len(raw) * 2 // 3] if how == "半" else how)
    go(w3, DAYS[0])
    same(good, G.OUT)


def test_before_1620_and_no_days(w3):
    go(w3, DAYS[0], "16:10")
    assert not w3.asked and not G.OUT.exists()


# ---------- E ----------
def test_e_empty_bad_and_plugged(w3, tmp_path):
    go(w3, DAYS[0])
    assert "E" not in set(daily().账户) and "账户出错" not in set(G.read("anomalies").类别)
    M.CFG["E"] |= {"冻结日": DAYS[0], "标的": ["QQQ", "GLD"], "权重": [.7, .6]}
    go(w3, DAYS[0])
    assert any("E" in x and "合计" in x for x in G.read("anomalies").内容) and len(daily(账户="B"))
    f = tmp_path / "e.py"
    f.write_text("import pandas as pd\ndef run(s, w, a, b, money, basis, bps):\n    d = pd.bdate_range(a, b)\n    return pd.DataFrame({'净值': [money * (1 + .001 * (i + 1)) for i in range(len(d))]}, d)\n")
    M.CFG["E"] |= {"权重": [.6, .4], "引擎": str(f)}
    go(w3, DAYS[0])
    assert set(daily(账户="E").口径) == set(M.BASES) and np.allclose(daily(账户="E").净值, 10010)


def test_pair_start_checked_against_calendar(w3):
    M.CFG["配对"]["配对1"]["起点"] = DAYS[1]
    go(w3, DAYS[-1])
    assert "配对起点不对" in set(G.read("anomalies").类别)  # 24 日是半天市，不能当起点（冻结日 23 本身才是第一个）


# ---------- 实时信号 ----------
def test_live_signals_are_kept_and_compared(w3, tmp_path):
    go(w3, DAYS[0])
    r = G.read("signals_replay").astype({"分钟": int, "重放_价": float, "重放_目标": float})
    lines = [f"{x.时刻} 价 {x.重放_价:.3f} 判断 {x.重放_目标:.2f}" for x in r[r.类别 == "日内判断"].itertuples()]
    lines[3] = lines[3].rsplit(" ", 1)[0] + " 0.99"
    lines += [f"15:51 波段该拿 {r[r.类别 == '波段判断'].重放_目标.iloc[0]:.0%}", "15:51:07 波段调到 9 股"]
    assert "没有实时信号" in set(G.read("anomalies").类别)
    f = write_log(tmp_path, DAYS[0], lines)
    go(w3, DAYS[0])
    x = G.read("signals_diff")
    assert x.结论.value_counts().to_dict() == {"一致": len(r) - 1, "不一致": 1}
    kept = G.read("signals_live")
    assert (G.OUT / "live_logs" / f"{DAYS[0]}_{DAYS[0]}.log").read_bytes() == f.read_bytes() and "调仓" in set(kept.类别)
    f.write_text(f.read_text().replace("0.99", "0.17"))  # 事后改日志
    go(w3, DAYS[0])
    pd.testing.assert_frame_equal(G.read("signals_live"), kept)
    assert "0.99" in (G.OUT / "live_logs" / f"{DAYS[0]}_{DAYS[0]}.log").read_text() and "实时日志被改过" in set(G.read("anomalies").类别)


def test_restarted_bot_two_logs(w3, tmp_path):
    write_log(tmp_path, DAYS[0], ["10:00 价 670.1 判断 0.00", "10:05 价 67"], f"{DAYS[0]}-1.log")
    f = write_log(tmp_path, DAYS[0], ["11:00 价 671.1 判断 0.17"], f"{DAYS[0]}-2.log")
    f.write_text(f.read_text() + "11:05 价 671.2 判")  # 还没写完的半行不算
    write_log(tmp_path, "2025-12-23", ["10:10 价 1 判断 1.00"])  # 去年同一天的
    go(w3, DAYS[0])
    x = G.read("signals_live")
    assert list(x[x.类别 == "日内判断"].分钟) == ["029", "089"] and "11:05" not in "".join(x.原文)


def test_fill_kinds(w3):
    o = [T.order(DAYS[0], 30, "TQQQ", 30, 50.0), T.order(DAYS[0], 30, "TQQQ", 30, 50.0), T.order(DAYS[0], 60, "TQQQ", -60, 50.0), T.order(DAYS[0], 60, "TQQQ", -9, 50.0), T.order(DAYS[0], 90, "TQQQ", 9, 50.0), T.order(DAYS[0], 100, "TQQQ", 9, 50.0)]
    for i, x in enumerate(o):
        x["id"] += str(i)
        x["filled_at"] = str(pd.Timestamp(x["filled_at"]) + pd.Timedelta(milliseconds=i))
    o[4]["filled_qty"], o[5]["filled_qty"], o[5]["filled_avg_price"], o[5]["filled_at"], o[5]["status"] = "5", "0", None, None, "canceled"
    w3.orders = o
    go(w3, DAYS[0])
    assert dict(zip(G.read("fills_broker").订单号.str[-1], G.read("fills_broker").归类)) == {"0": "全部成交", "1": "疑似重复", "2": "全部成交", "3": "全部成交", "4": "部分成交", "5": "没成交"}


# ---------- 窗口、检查点 ----------
def test_pending_until_days_are_there(w3):
    go(w3, DAYS[-1])
    r, c = G.read("rolling"), G.read("checkpoints")
    assert set(r.状态) == {"PENDING"} == set(c.状态) == set(r.累计收益) == set(c.数字) and list(c.已有) == ["2"] * 5  # 24 日半天市不算，配对从 28 日起
    ret = {("配对1", a, M.REAL): pd.Series(.001, pd.bdate_range("2026-12-28", periods=61)) for a in "BC"}
    M.windows(ret, pd.Series(0.0, ret["配对1", "B", M.REAL].index))
    r = G.read("rolling").set_index(["账户", "窗口"])
    assert r.状态["C", "滚动60日"] == "已算" and r.状态["C", "滚动126日"] == "PENDING" and float(r.比同组B多["C", "滚动60日"]) == 0
    text = (M.REPORTS / "周报_2026-W53.md").read_text()
    assert "PENDING（2/4" in text and (M.REPORTS / "月报_2026-12.md").exists()


# ---------- 历史回放 ----------
def replay(mp, out, a, b, limit=1e9):
    """a 到 b 假装是前向。逐日跑进 out/逐日，整段一次跑进 out/整段。机器人日志用引擎的信号造，只是为了走通那条路。"""
    D, desk = F.base()[0], F.ev.Desk()
    whole = {("B", 1.0): desk.run(start=a, end=b), ("C", 1.0): desk.run(start=a, end=b, thr=.4), ("D", 1.0): desk.run(start=a, end=b, thr=.4, trade="QQQ"), ("C", 0.0): desk.run(start=a, end=b, thr=.4, bp=0)}
    _, L = desk.run(start=a, end=b, log=True)
    k = [i for i, d in enumerate(D["days"]) if a <= str(d.date()) <= b]
    cal = {str(D["days"][i].date()): "13:00" if D["half"][i] else "16:00" for i in k}
    close = {s: pd.Series(D[s]["close"], D["days"]) for s in F.SYM}
    divs = [{"symbol": s, "ex_date": str(D["days"][i].date()), "rate": float(D[s]["div"][i])} for s in F.SYM for i in k if D[s]["div"][i]]
    orders = [T.order(str(r.日期.date()), int(r.分钟), r.代码, int(r.股数), r.价 + np.sign(r.股数) * r.滑点 / abs(r.股数)) for r in L.itertuples()]
    fake = T.Fake(T.real_frames(a, b), close, cal, orders, divs)
    full = [d for d in cal if cal[d] == "16:00"]
    t0 = time.time()
    for name, todo in (("逐日", list(cal)), ("整段", list(cal)[-1:])):
        d0 = Path(out) / name
        d0.mkdir(parents=True, exist_ok=True)
        T.setup(mp, d0, fake, a)
        point(mp, d0, a, full[0])
        for i in k:
            d = str(D["days"][i].date())
            if D["half"][i]:
                continue
            lines = [f"{F.clock(m + 1)} 价 {D['QQQ']['c'][i, m]:.3f} 判断 {desk.way[i, j]:.2f}" for j, m in enumerate(F.ev.DEC)]
            write_log(d0, d, lines + [f"15:51 波段该拿 {desk.s.w[i] * 1.5:.0%}"])
        done = set(G.read("daily").日期) if name == "逐日" else set()
        for d in todo:
            if d not in done:
                go(fake, d)
                if time.time() - t0 > limit:
                    return None
    x, y = Path(out) / "逐日/records3", Path(out) / "整段/records3"
    same(x, y)
    rows = []
    t = daily(组="原账")
    for (acct, bp), w in whole.items():
        mine = t[(t.账户 == acct) & (t.口径 == {1.0: M.ONE, 0.0: M.ZERO}[bp])].净值.to_numpy()
        rows.append({"比什么": f"{acct} 每边 {bp:.0f}bp：逐日净值 对 引擎直接整段跑", "天数": len(w), "最大差（美元）": np.abs(mine - w.nav.to_numpy()).max()})
    u = t[t.账户 == "A"]
    rows.append({"比什么": "A 按模拟成交重算 对 旧账 daily_A", "天数": len(cal), "最大差（美元）": np.abs(u[u.口径 == "券商模拟成交"].净值.to_numpy() - F.read("daily_A").净值.astype(float).to_numpy()).max()})
    n = {f.stem: len(pd.read_csv(f, encoding="utf-8-sig")) for f in sorted(x.glob("*.csv")) if f.stem != "anomalies"}
    rows.append({"比什么": f"逐日 对 一次补齐：{len(n)} 张表 {sum(n.values())} 行逐格相同", "天数": len(cal), "最大差（美元）": 0.0})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("a,b", [("2026-11-24", "2026-12-02")])
def test_replay_short(monkeypatch, tmp_path, a, b):
    """含感恩节、半天市、短债分红、跨月。"""
    x = replay(monkeypatch, tmp_path, a, b)
    assert x["最大差（美元）"].max() < 1e-6 and set(G.read("signals_diff").结论) == {"一致"}
    f = G.read("trades")
    assert set(f[(f.账户 == "F") & (f.组 == "原账")].日期) == {"2026-11-24", "2026-12-01"}


if __name__ == "__main__":
    x = replay(pytest.MonkeyPatch(), sys.argv[3], *sys.argv[1:3], limit=45)
    if x is None:
        sys.exit("没跑完，再跑一次接着来")
    x.to_csv(HERE / "Raw_Results/forward_replay.csv", index=False, encoding="utf-8-sig")
    print(x.to_string())
