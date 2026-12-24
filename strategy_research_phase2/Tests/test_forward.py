"""前向测试程序的测试。不联网：假服务器按券商、行情接口的样子回话，冻结日之前的历史用本机缓存。
python3 -m pytest -q test_forward.py
python3 test_forward.py 2026-12-15 2026-12-22 输出目录      端到端演练（假装这几天是前向）"""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Forward_Testing"))
import forward as F  # noqa

NY, FULL = F.NY, {}


class Fake:
    """假券商＋假行情。frames 是不复权分钟线，orders 是券商那边的单子，down 里的字出现在网址里就断网。"""
    def __init__(self, frames, close, cal, orders=(), divs=()):
        self.frames, self.close, self.cal, self.orders, self.divs, self.down, self.now, self.asked = frames, close, cal, list(orders), divs, "", None, []

    def __call__(self, url, tries=3):
        self.asked.append(url)
        if self.down and self.down in url:
            raise RuntimeError("断网")
        u = urlsplit(url)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        T = lambda k: pd.Timestamp(q[k])
        if u.path.endswith("/calendar"):
            return [{"date": d, "close": c} for d, c in self.cal.items() if q["start"] <= d <= q["end"]]
        if u.path.endswith("/bars"):
            out = {}
            for s in q["symbols"].split(","):
                x = self.frames[s].loc[T("start"):T("end")]
                if q["timeframe"] == "1Day":
                    d = T("start").tz_convert(NY)
                    out[s] = [{"t": F.utc(d), "c": self.close[s][d.tz_localize(None)]}] if len(x) else []
                else:
                    out[s] = [{"t": F.utc(t), **dict(zip("ohlcv", map(float, r)))} for t, r in zip(x.index, x[list("ohlcv")].to_numpy())]
            return {"bars": {s: v for s, v in out.items() if v}, "next_page_token": None}
        if u.path.endswith("/corporate-actions"):
            return {"corporate_actions": {"cash_dividends": [d for d in self.divs if q["start"] <= d["ex_date"] <= q["end"]]}, "next_page_token": None}
        if u.path.endswith("/quotes"):
            s = u.path.split("/")[-2]
            p = float(self.frames[s].o[:T("start")].iloc[-1])
            return {"quotes": [{"t": q["start"], "bp": p * (1 - 1e-4), "ap": p * (1 + 1e-4)}]}
        mine = [o for o in self.orders if pd.Timestamp(o["submitted_at"]) <= self.now]
        if u.path.endswith("/positions"):
            have = pd.Series([float(o["filled_qty"]) * (1 if o["side"] == "buy" else -1) for o in mine], [o["symbol"] for o in mine], dtype=float).groupby(level=0).sum()
            return [{"symbol": s, "qty": str(n)} for s, n in have.items() if n]
        mine = [o for o in mine if T("after") < pd.Timestamp(o["submitted_at"]) < T("until")]
        if u.path.endswith("/FILL"):
            return [{"id": o["id"], "order_id": o["id"], "symbol": o["symbol"], "side": o["side"], "qty": o["filled_qty"], "price": o["filled_avg_price"]} for o in mine if float(o["filled_qty"])]
        assert u.path.endswith("/orders"), url
        return mine


def order(day, m, s, q, price, tag="ea-"):
    t = pd.Timestamp(day, tz=NY) + pd.Timedelta(minutes=570 + m, seconds=3)
    return {"id": f"{day}-{m}-{s}", "client_order_id": f"{tag}{s}-{m}", "symbol": s, "side": "buy" if q > 0 else "sell", "qty": str(abs(q)), "filled_qty": str(abs(q)), "filled_avg_price": repr(float(price)), "submitted_at": t.tz_convert("UTC").isoformat(), "filled_at": (t + pd.Timedelta(seconds=1)).tz_convert("UTC").isoformat(), "status": "filled"}


def real_frames(a, b):
    """缓存里的真实分钟线，只取这几天。"""
    out = {}
    for s, f in {"QQQ": "QQQ", "TQQQ": "TQQQ", "QQQM": "rawmin_QQQM", "SGOV": "rawmin_SGOV", "IEF": "IEF"}.items():
        if s not in FULL:
            FULL[s] = pd.read_pickle(F.ev.US / f"{f}.pkl")
        out[s] = FULL[s].loc[str(a):str(b)]
    return out


def setup(mp, tmp, fake, first, freeze_c=""):
    """把程序指到临时目录和假服务器，first 之前的都算历史。"""
    mp.setattr(F, "OUT", tmp / "records")
    mp.setattr(F, "STORE", tmp / "store")
    mp.setattr(F, "CAND", tmp / "candidate.py")
    mp.setattr(F, "NAP", 0)
    mp.setattr(F, "_get", fake)
    mp.setattr(F.ev, "END", str((pd.Timestamp(first) - pd.Timedelta(days=1)).date()))
    cfg = json.loads(json.dumps(F.CFG))
    cfg["A"] = {"冻结日": str(first), "冻结版本": {str(first): "daybot_v2.py"}}
    cfg["B"]["冻结日"], cfg["C"]["冻结日"], cfg["已用于研究截至"] = str(first), freeze_c, "2026-12-22"
    mp.setattr(F, "CFG", cfg)


def go(fake, day, at="16:30"):
    now = pd.Timestamp(f"{day} {at}", tz=NY)
    fake.now = now

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.to_pydatetime()
    F.datetime = Clock
    F.main(now.to_pydatetime())


def rehearse(mp, tmp, a, b):
    """a 到 b 假装是前向：逐日增量跑一遍，再和引擎一次性整段跑（原封不动的 ev.data）逐格比。
    券商的单子用引擎的成交造（滑点放进成交价），所以 A 的账也必须和 B 一分不差。"""
    D, desk = F.base()[0], F.ev.Desk()
    T, L = desk.run(start=a, end=b, log=True)
    close = {s: pd.Series(D[s]["close"], D["days"]) for s in F.SYM}
    cal = {str(d.date()): "13:00" if h else "16:00" for d, h in zip(D["days"], D["half"]) if a <= str(d.date()) <= b}
    divs = [{"symbol": s, "ex_date": str(D["days"][i].date()), "rate": float(D[s]["div"][i])} for s in F.SYM for i in np.flatnonzero(D[s]["div"]) if a <= str(D["days"][i].date()) <= b]
    orders = [order(str(r.日期.date()), int(r.分钟), r.代码, int(r.股数), r.价 + np.sign(r.股数) * r.滑点 / abs(r.股数)) for r in L.itertuples()]
    fake = Fake(real_frames(a, b), close, cal, orders, divs)
    setup(mp, tmp, fake, a)
    for d in cal:
        go(fake, d)
    A, B = F.read("daily_A"), F.read("daily_B")
    x = pd.DataFrame({"整段": T.nav.to_numpy(), "逐日B": B.净值.astype(float).to_numpy(), "逐日A（假单）": A.净值.astype(float).to_numpy()}, B.日期)
    for k in ("利息", "分红", "规费", "滑点", "盘中最低", "盘中最高"):
        assert np.abs(T[k].to_numpy() - B[k].astype(float)).max() < 1e-9, k
    tr = F.read("trades_model")
    L = L.sort_values(["日期", "分钟", "代码"])  # 同一分钟几只基金的先后，表里按代码排
    assert len(tr) == len(L) and np.abs(tr.模型_股数.astype(float).to_numpy() - L.股数.to_numpy()).max() == 0 and np.abs(tr.模型_成交后现金.astype(float).to_numpy() - L.现金后.to_numpy()).max() < 1e-9
    return x, L


# ---------- 演练 ----------
@pytest.mark.parametrize("a,b", [("2026-12-15", "2026-12-22"), ("2026-10-08", "2026-10-15"), ("2026-11-24", "2026-12-01")])
def test_daily_equals_whole(monkeypatch, tmp_path, a, b):
    """第二段有波段、借款利息；第三段有半天市（11-27）、感恩节、短债分红。"""
    x, _ = rehearse(monkeypatch, tmp_path, a, b)
    assert np.abs(x.逐日B - x.整段).max() < 1e-9
    assert np.abs(x["逐日A（假单）"] - x.整段).max() < 1e-4  # 规费按含滑点的成交价算，差千分之几分钱
    r = F.read("reconcile")
    assert len(r) == 7 * len(x) and set(r.结论) == {"一致"}, r[r.结论 != "一致"].to_string()
    assert "重算和旧记录不同" not in set(F.read("anomalies").类别)


# ---------- 假数据 ----------
DAYS = ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]


@pytest.fixture
def world(monkeypatch, tmp_path):
    """冻结日起四天的随机行情（24 日半天、25 日休市）。"""
    D, rng, frames, close = F.base()[0], np.random.default_rng(1), {s: [] for s in F.SYM}, {s: {} for s in F.SYM}
    p = {s: float(D[s]["c"][-1, 389]) for s in F.SYM}
    for d in DAYS:
        z = rng.normal(0, 6e-4, 390)
        for s, k in F.TIMES.items():
            c = p[s] * np.exp(np.cumsum(z * k))
            o = np.r_[p[s], c[:-1]]
            n = 210 if d == "2026-12-24" else 390
            ix = pd.date_range(f"{d} 9:30", periods=390, freq="min", tz=NY)
            frames[s].append(pd.DataFrame({"o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c, "v": 1e5}, ix)[:n])
            p[s] = float(c[n - 1])
            close[s][pd.Timestamp(d)] = p[s]
    fake = Fake({s: pd.concat(v) for s, v in frames.items()}, close, {d: "13:00" if d == "2026-12-24" else "16:00" for d in [*DAYS, "2026-12-30", "2026-12-31"]})
    setup(monkeypatch, tmp_path, fake, DAYS[0])
    return fake


def cut(fake, d, a, b, syms=F.SYM):
    """挖掉某天 a 到 b 分钟的成交。"""
    t = pd.Timestamp(f"{d} 9:30", tz=NY)
    for s in syms:
        x = fake.frames[s]
        fake.frames[s] = x[(x.index < t + pd.Timedelta(minutes=a)) | (x.index > t + pd.Timedelta(minutes=b))]


def day_row(d):
    x = F.read("days")
    return x[x.日期 == d].iloc[0]


def test_halt_day_is_recorded(world):
    cut(world, DAYS[0], 60, 75)
    go(world, DAYS[0])
    assert (day_row(DAYS[0]).分类, day_row(DAYS[0]).状态) == ("熔断或停牌", "已记录")
    assert len(F.read("daily_B")) == 1 and "熔断或停牌" in set(F.read("anomalies").类别)
    assert F.read("reconcile").set_index("项目").结论["信号"] == "一致"


def test_level3_halt_waits_one_night(world):
    """停到收盘的，当天分不清是停牌还是数据没到齐，隔天才认。"""
    cut(world, DAYS[0], 200, 389)
    go(world, DAYS[0])
    assert day_row(DAYS[0]).状态 == "待补" and len(F.read("daily_B")) == 0
    go(world, "2026-12-24", "10:00")
    assert (day_row(DAYS[0]).分类, day_row(DAYS[0]).状态) == ("熔断或停牌", "已记录") and len(F.read("daily_B")) == 1


def test_one_fund_missing_is_not_halt(world):
    cut(world, DAYS[0], 60, 75, ["QQQ"])
    go(world, DAYS[0])
    assert (day_row(DAYS[0]).分类, day_row(DAYS[0]).状态) == ("行情缺失", "待补")


def test_half_day_holiday_and_early_run(world):
    go(world, DAYS[0], "16:10")
    assert not F.OUT.exists() and not world.asked  # 16:20 以前什么都不碰
    go(world, DAYS[-1])
    x = F.read("days")
    assert list(x.分类) == ["正常", "提前收盘", "休市", "正常", "正常"] and set(x.状态) == {"已记录"}
    b = F.read("daily_B")
    assert list(b.日期) == DAYS and float(b.成交金额[1]) == 0 and b.目标仓位[1] == "半天市不调"
    t = F.read("trades_model")
    assert DAYS[1] not in set(t.日期)


@pytest.mark.parametrize("down", ["/calendar", "1Min", "/orders", "/positions"])
def test_network_failure_is_retried(world, down):
    world.down = down
    go(world, DAYS[0])
    r = day_row(DAYS[0])
    assert (r.分类, r.状态) == ("网络故障", "待补") and len(F.read("daily_A")) == 0
    world.down = ""
    go(world, DAYS[1])
    assert set(F.read("days").状态) == {"已记录"} and list(F.read("daily_A").日期) == DAYS[:2]
    assert "网络故障" in set(F.read("anomalies").类别)  # 补上了，断过的事还留着


BAD = {"没有文件": None, "空文件": b"", "只有换行": b"\n", "只有表头": "表头", "写了一半": "一半", "最后一行少一截但列数够": "少尾", "全是零字节": b"\0" * 50, "乱码": b"\xff\xfe\x00abc"}


@pytest.mark.parametrize("how", BAD)
def test_broken_files_recover(world, how):
    world.orders = [order(DAYS[0], 30, "TQQQ", 10, 50.0), order(DAYS[0], 60, "TQQQ", -10, 51.0)]
    go(world, DAYS[1])
    names = [n for n in F.KEYS if n not in ("anomalies", "monitor", "daily_C")]
    good = {n: F.read(n) for n in names}
    assert len(good["orders_A"]) == 2
    for n in names:
        f, raw = F.OUT / f"{n}.csv", (F.OUT / f"{n}.csv").read_bytes()
        v = BAD[how]
        if v is None:
            f.unlink()
        else:
            head = raw.split(b"\n")[0] + b"\n"
            f.write_bytes({"表头": head, "一半": raw[:len(head) + (len(raw) - len(head)) // 2 + 3], "少尾": raw[:-2]}.get(v, v))
    go(world, DAYS[1])
    for n in names:
        new = F.read(n)
        skip = ["记录时间"] if n == "days" else []
        pd.testing.assert_frame_equal(new.drop(columns=skip), good[n].drop(columns=skip), obj=n)
        assert bool(list(F.OUT.glob(f"{n}.csv*.bad"))) == (how not in ("没有文件", "空文件", "只有换行", "只有表头"))


def test_power_cut_between_tables(world, monkeypatch):
    """写到一半断电：下次跑完和没断过一样；原始数据那份写坏了就重取。"""
    real, n = F.save, []
    def cut_off(name, df):
        n.append(name)
        if len(n) == 3:
            raise KeyboardInterrupt
        real(name, df)
    monkeypatch.setattr(F, "save", cut_off)
    with pytest.raises(KeyboardInterrupt):
        go(world, DAYS[0])
    monkeypatch.setattr(F, "save", real)
    assert len(F.read("days")) == 0
    (F.STORE / f"{DAYS[0]}.json").write_text('{"日期": "2026-1')
    go(world, DAYS[0])
    assert day_row(DAYS[0]).状态 == "已记录" and len(F.read("reconcile")) == 7 and list(F.STORE.glob("*.bad"))


def test_old_rows_never_change(world):
    go(world, DAYS[0])
    before = (F.OUT / "daily_B.csv").read_text()
    f = F.STORE / f"{DAYS[0]}.json"
    raw = json.loads(f.read_text())
    for r in raw["bars"]["TQQQ"]:
        r[1:5] = [p * (1 + r[0] * 1e-4) for p in r[1:5]]
    raw["official"]["SGOV"] += 1
    f.write_text(json.dumps(raw))
    go(world, DAYS[0])
    assert (F.OUT / "daily_B.csv").read_text() == before and "重算和旧记录不同" in set(F.read("anomalies").类别)


def test_three_accounts(world):
    go(world, DAYS[0])
    assert len(F.read("daily_C")) == 0 and "还没有候选" in set(F.read("monitor").期间)
    F.CAND.write_text("def candidate(desk):\n    return {'thr': .1}\n")
    F.CFG["C"] = {"冻结日": DAYS[2], "参数": {"bills": False}}
    go(world, DAYS[-1])
    assert [list(F.read(f"daily_{a}").日期) for a in "ABC"] == [DAYS, DAYS, DAYS[2:]]
    c = F.read("daily_C")
    assert float(c.净值[0]) - float(c.净收益[0]) == pytest.approx(10000) and "SGOV" not in "".join(c.实际仓位)
    for a in "ABC":  # 毛收益、各项钱、净收益要对得上
        x = F.read(f"daily_{a}")
        v = {k: pd.to_numeric(x[k], errors="coerce").fillna(0) for k in ("净收益", "毛收益", "利息", "分红", "滑点", "规费")}
        assert np.abs(v["毛收益"] + v["利息"] + v["分红"] - v["滑点"] - v["规费"] - v["净收益"]).max() < 1e-6
    F.CAND.write_text("def candidate(desk):\n    raise ValueError('坏候选')\n")
    go(world, DAYS[-1])
    assert "候选出错" in set(F.read("anomalies").类别)


def test_mismatch_is_caught(world):
    """乱下的单、别人的单、没全成交、没平的仓，都要报。"""
    o = [order(DAYS[0], 33, "TQQQ", 77, 50.0), order(DAYS[0], 100, "QQQM", 5, 270.0, "手工-"), order(DAYS[0], 200, "SGOV", 9, 100.0)]
    o[2]["filled_qty"] = "4"
    world.orders = o
    go(world, DAYS[0])
    r = F.read("reconcile").set_index("项目").结论
    assert (r["信号"], r["资金"]) == ("一致", "一致") and set(r[["订单", "目标持仓", "实际持仓", "成本"]]) == {"不一致"}, r
    assert {"别的单子", "没全成交", "日内没平", "对账不一致"} <= set(F.read("anomalies").类别)
    x = F.read("orders_A")
    assert len(x) == 2 and all(c in x for c in ("报价_买一", "模拟_成交价", "模型_理论成交价")) and set(x.提醒) == {F.WARN}


def test_v1_day_then_v2(world):
    """12-23 用的是 v1（日内买卖 QQQ 本身），第二个完整日换 v2。"""
    F.CFG["A"]["冻结版本"] = {DAYS[0]: "daybot_v1.py", DAYS[1]: "daybot_v2.py"}
    go(world, DAYS[2])
    r = F.read("reconcile").set_index(["日期", "项目"])
    assert {r.结论[d, "信号"] for d in DAYS[:3]} == {"一致"} and list(F.read("daily_A").版本) == ["daybot_v1.py"] + ["daybot_v2.py"] * 2
    assert "；QQQ " in r.说明[DAYS[0], "订单"] and "TQQQ" not in r.说明[DAYS[0], "订单"] and "SGOV" in r.说明[DAYS[2], "订单"] and "SGOV" not in r.说明[DAYS[0], "订单"]  # v1 不买短债


def test_v4_month_end(monkeypatch, tmp_path):
    """12-28 起的新机器人：拿影子账 G 的单子当券商成交（跨月末、含半天市），七项对账都要一致；漏了换国债那一单要报。"""
    sys.path.insert(0, str(F.ev.ROOT / "forward_live"))
    import test_recorder as O
    a, b = "2026-11-24", "2026-12-01"
    D, days = O.DESK.D, O.DESK.days
    px = lambda i, m, s, q: float(D[s]["o"][i, m]) * (1 + np.sign(q) * O.BP * 1e-4)
    o = [order(str(days[i].date()), int(m), s, q, px(i, m, s, q)) for i, m, s, q in O.replay("G", a, b)[0]]
    assert {x["symbol"] for x in o} >= {"SGOV", "IEF"}
    keep = [i for i, d in enumerate(days) if a <= str(d.date()) <= b]
    cal = {str(days[i].date()): "13:00" if D["half"][i] else "16:00" for i in keep}
    divs = [{"symbol": s, "ex_date": str(days[i].date()), "rate": float(D[s]["div"][i])} for s in F.SYM for i in keep if D[s]["div"][i]]
    for miss in (False, True):
        fake = Fake(real_frames(a, b), {s: pd.Series(D[s]["close"], days) for s in F.SYM}, cal, [x for x in o if not (miss and x["symbol"] == "IEF" and x["side"] == "buy")], divs)
        (tmp_path / str(miss)).mkdir()
        setup(monkeypatch, tmp_path / str(miss), fake, a)
        F.CFG["A"]["冻结版本"] = {a: "daybot_v4.py"}
        for d in cal:
            go(fake, d)
        r = F.read("reconcile")
        bad = set(r[r.结论 != "一致"].项目)
        assert bad == (bad & {"订单", "目标持仓"} if miss else set()) and bool(bad) == miss, r[r.结论 != "一致"].to_string()


def test_old_day_without_a_fund_added_later(world):
    """换版以前存的那天没有后来才加的基金（2026-12-23 就没有 IEF）：照样读得出来、接着记，账不变。"""
    world.asked.clear()
    go(world, DAYS[0])
    f = F.STORE / f"{DAYS[0]}.json"
    raw = json.loads(f.read_text())
    before = F.read("daily_A").净值[0]
    for k in ("bars", "official"):
        del raw[k]["IEF"]
    f.write_text(json.dumps(raw))
    go(world, DAYS[1])
    r = F.read("daily_A")
    assert list(r.日期) == DAYS[:2] and r.净值[0] == before and not F.read("anomalies").类别.isin(["计算出错", "重算和旧记录不同"]).any()


def test_half_day_reference_is_just_holding(world):
    """半天市机器人不动：收益的参照是原样拿着，不是 B 的收益。"""
    F.CFG["A"]["冻结版本"] = {DAYS[0]: "daybot_v4.py"}
    world.orders = [order(DAYS[0], 389, "QQQM", 30, world.close["QQQM"][pd.Timestamp(DAYS[0])])]
    for d in DAYS[:2]:
        go(world, d)
    r = F.read("reconcile").set_index(["日期", "项目"]).loc[(DAYS[1], "收益")]
    assert r.结论 == "一致" and float(r.A) and abs(float(r.A) - float(r.参照)) < 1e-12


def test_crash_leaves_a_note(world, monkeypatch):
    world.divs = [{"symbol": "QQQM", "ex_date": DAYS[0], "rate": 0}]
    real = Fake.__call__
    monkeypatch.setattr(Fake, "__call__", lambda self, url, tries=3: {"corporate_actions": {"forward_splits": world.divs}} if "corporate-actions" in url else real(self, url))
    with pytest.raises(RuntimeError, match="拆股"):
        go(world, DAYS[0])
    assert "计算出错" in set(F.read("anomalies").类别) and len(F.read("days")) == 0


def test_pending_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "OUT", tmp_path)
    monkeypatch.setitem(F.CFG, "已用于研究截至", "2027-01-05")
    days = [str(d.date()) for d in pd.bdate_range("2026-12-28", periods=61)]
    cal = dict.fromkeys(str(d.date()) for d in pd.bdate_range("2026-12-28", periods=90))
    r = np.random.default_rng(0).normal(0, .01, 61)
    for a in "AB":
        F.save(f"daily_{a}", pd.DataFrame({"日期": days, "日收益": r}))
    m = F.monitor(cal, pd.Series(0.0, pd.DatetimeIndex(days)))
    b = m[m.账户 == "B"].set_index("窗口")
    assert [b.状态[f"滚动{n}日"] for n in (30, 60, 120, 252)] == ["已算", "已算", "PENDING", "PENDING"]
    assert b.累计收益["滚动120日"] == "PENDING" and b.累计收益["滚动60日"] == pytest.approx(np.prod(1 + r[-60:]) - 1)
    mon, wk = b.loc["每月"].set_index("期间"), b.loc["每周"].set_index("期间")
    assert mon.状态["2027-01"] == "已算" and mon.状态["2027-03"] == "PENDING" and mon.累计收益["2027-03"] == "PENDING"
    assert wk.状态.iloc[-1] == "PENDING" and set(wk.状态.iloc[:-1]) == {"已算"} and set(wk.夏普) == {"PENDING"}
    assert mon["其中已用于研究的天数"]["2027-01"] == 3
    assert set(m[m.账户 == "C"].状态) == {"PENDING"}


def test_only_reads_two_hosts():
    for url in ("https://api.alpaca.markets/v2/orders", "https://paper-api.alpaca.markets.evil.com/v2"):
        with pytest.raises(AssertionError):
            F.get(url)


if __name__ == "__main__":
    mp = pytest.MonkeyPatch()
    x, L = rehearse(mp, Path(sys.argv[3]), *sys.argv[1:3])
    print(x.to_string(float_format="%.10f"), "\n最大差", np.abs(x.逐日B - x.整段).max(), np.abs(x["逐日A（假单）"] - x.整段).max(), "成交", len(L), L.代码.value_counts().to_dict())
    r = F.read("reconcile")
    print(r.groupby(["项目", "结论"]).size().to_string())
