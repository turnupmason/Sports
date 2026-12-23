"""daybot_v3 的故障注入和恢复测试。假券商、假时钟，全在内存里，不联网。
python3 test_risk.py 或 python3 -m pytest -q test_risk.py"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
V3 = HERE / "Risk_Management/daybot_v3.py"
NY = ZoneInfo("America/New_York")
TODAY = date(2027, 1, 13)  # 周三，全天市
PRICE = {"QQQ": 600.0, "TQQQ": 50.0, "QQQM": 250.0, "SGOV": 100.0}


class Clock:
    t = None


class FakeTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls.fromtimestamp(Clock.t.timestamp(), tz)


def sleep(seconds):
    Clock.t += timedelta(seconds=seconds)
    for f in list(BROKER.timers):
        f()


def at(h, m, s=0, day=TODAY):
    Clock.t = datetime(day.year, day.month, day.day, h, m, s, tzinfo=NY)


def weekdays(start, end):
    return [start + timedelta(days=i) for i in range((end - start).days + 1) if (start + timedelta(days=i)).weekday() < 5]


class Broker:
    """mode：ok 立刻成交；hang 挂着不成交；partial 成交一半剩下挂着；reject 拒单；lost 成交了但回话丢了；drop 根本没送到。"""
    def __init__(self, today=TODAY):
        self.pos, self.orders, self.mode, self.timers = {}, [], "ok", []
        self.multiplier, self.power, self.halves, self.holidays = "4", 400_000, set(), set()
        self.down, self.fail, self.asset, self.quote_age, self.skew = False, None, {}, 0, 0
        self.splits, self.dividends, self.stuck_cancel, self.today = [], [], False, today
        self.closed, self.trade_missing, self.cut, self.lag, self.last_daily = False, None, 0, None, None

    # 行情：前 40 天小幅波动，今天先涨破、再跌破、再回来，多空都会走到
    def minute(self, day, m):
        n = day.toordinal()
        base = 600 * (1 + 0.012 * ((n * 7) % 5 - 2) / 2)
        if day != TODAY:
            return base * (1 + 0.002 * ((m // 30 + n) % 3 - 1))
        return 600 * (1 + (0 if m < 20 else 0.02 if m < 120 else -0.02 if m < 240 else 0.0005 if m < 300 else 0.03) + 0.0001 * (m % 7))

    def fill(self, o, qty):
        q = qty if o["side"] == "buy" else -qty
        self.pos[o["symbol"]] = self.pos.get(o["symbol"], 0) + q
        done = int(o["filled_qty"]) + qty
        o.update(filled_qty=str(done), filled_avg_price=str(PRICE[o["symbol"]]), status="filled" if done == int(o["qty"]) else "partially_filled")
        if o["status"] == "filled":
            o["filled_at"] = self.iso()

    def iso(self, t=None):
        return (t or Clock.t).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")

    def session(self, day):
        if day.weekday() > 4 or day in self.holidays:
            return None
        return "13:00" if day in self.halves else "16:00"

    def is_open(self):
        end, hm = self.session(Clock.t.date()), Clock.t.strftime("%H:%M")
        return bool(end) and "09:30" <= hm < end and not self.closed

    def send(self, method, url, body=None):
        if self.down:
            raise subprocess.CalledProcessError(28, ["curl"])
        if self.fail and (e := self.fail(method, url)):
            raise e
        u = urlparse(url)
        q, path = {k: v[0] for k, v in parse_qs(u.query).items()}, u.path
        assert u.netloc in ("paper-api.alpaca.markets", "data.alpaca.markets")
        if method == "POST":
            return self.post(body)
        if method == "DELETE":
            o = next(o for o in self.orders if o["id"] == path.rsplit("/", 1)[1])
            if o["status"] == "filled":
                raise RuntimeError("DELETE x 返回 422：order is already filled")
            if not self.stuck_cancel:
                o.update(status="canceled")  # 故意不给 filled_at、canceled_at
            return None
        if path.endswith("/positions"):
            pos = self.lag if self.lag is not None else self.pos
            return [{"symbol": s, "qty": str(n)} for s, n in pos.items() if n]
        if path.endswith("/orders"):
            got = [dict(o) for o in self.orders if o["symbol"] in q["symbols"].split(",")]
            if q["status"] == "open":
                return [o for o in got if o["status"] in ("new", "partially_filled")]
            after = q["after"][:19]
            return [o for o in got if o["submitted_at"][:19] > after][:int(q["limit"])]
        if path.endswith("/account"):
            return {"status": "ACTIVE", "multiplier": self.multiplier, "buying_power": str(self.power)} | self.asset.get("account", {})
        if path.endswith("/clock"):
            nxt = next(d for d in weekdays(Clock.t.date(), Clock.t.date() + timedelta(days=9)) if self.session(d) and (d > Clock.t.date() or Clock.t.hour * 60 + Clock.t.minute < 570))
            return {"timestamp": self.iso(Clock.t - timedelta(seconds=self.skew)), "is_open": self.is_open(), "next_open": datetime(nxt.year, nxt.month, nxt.day, 9, 30, tzinfo=NY).isoformat()}
        if path.endswith("/calendar"):
            return [{"date": str(d), "close": self.session(d)} for d in weekdays(date.fromisoformat(q["start"]), date.fromisoformat(q["end"])) if self.session(d)]
        if "/assets/" in path:
            return {"tradable": True, "status": "active", "shortable": True, "easy_to_borrow": True} | self.asset.get(path.rsplit("/", 1)[1], {})
        if path.endswith("/corporate-actions"):
            if "split" in q["types"]:
                return {"corporate_actions": {"forward_splits": self.splits}}
            return {"corporate_actions": {"cash_dividends": self.dividends}}
        if path.endswith("/snapshot"):
            s = path.split("/")[-2]
            if s == self.trade_missing:
                return {"latestTrade": None}
            t = self.iso(Clock.t - timedelta(seconds=self.quote_age))
            return {"latestTrade": {"p": PRICE[s], "t": t}, "latestQuote": {"t": t}, "dailyBar": {"o": PRICE[s], "t": f"{Clock.t.date()}T05:00:00Z"}}
        if q.get("timeframe") == "1Day":
            days = weekdays(date.fromisoformat(q["start"]), self.last_daily or date.fromisoformat(q["end"]))
            return {"bars": {"QQQ": [{"t": f"{d}T05:00:00Z", "c": self.minute(d, 389)} for d in days]}}
        a, b = (datetime.fromisoformat(q[k].replace("Z", "+00:00")).astimezone(NY) for k in ("start", "end"))
        out = []
        for d in weekdays(a.date(), b.date()):
            t0 = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY)
            for m in range(390):
                t = t0 + timedelta(minutes=m)
                if a <= t < b - timedelta(minutes=self.cut if d == TODAY else 0):
                    p = self.minute(d, m)
                    out.append({"t": t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "o": p, "h": p, "l": p, "c": p, "v": 1000})
        return {"bars": {"QQQ": out}}

    def post(self, body):
        if self.mode == "drop":
            raise subprocess.CalledProcessError(28, ["curl"])
        if self.mode == "reject":
            raise RuntimeError("POST x 返回 403：insufficient buying power")
        if any(o["client_order_id"] == body["client_order_id"] for o in self.orders):
            raise RuntimeError("POST x 返回 422：client_order_id must be unique")
        o = dict(body, id=f"id{len(self.orders)}", status="new", filled_qty="0", filled_avg_price=None, filled_at=None, submitted_at=self.iso())
        self.orders.append(o)
        if self.mode in ("ok", "lost"):
            self.fill(o, int(o["qty"]))
        if self.mode == "partial":
            self.fill(o, int(o["qty"]) // 2)
        if self.mode in ("lost", "lost_hang"):
            raise subprocess.CalledProcessError(28, ["curl"])
        return dict(o)

    def shares(self, symbol="TQQQ"):
        return self.pos.get(symbol, 0)


BROKER = Broker()


def load(path=V3):
    spec = importlib.util.spec_from_file_location("bot_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Risk(unittest.TestCase):
    def setUp(self):
        global BROKER
        BROKER = self.b = Broker()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.v = self.boot()
        at(10, 0, 3)

    def boot(self, **enable):
        """重新加载一遍 = 程序重启。状态目录不变。"""
        v = load()
        v.HERE = Path(self.dir.name)
        v.STATE, v.STOP = v.HERE / "state", v.HERE / "STOP"
        v.STATE.mkdir(exist_ok=True)
        v.CFG["confirmed"] = True
        v.datetime = v.bot.datetime = FakeTime
        v.time = SimpleNamespace(sleep=sleep)
        v.bot.send = lambda *a: self.b.send(*a)
        v.print = lambda *a, **k: None
        for k, x in enable.items():
            v.CFG["limits"][k].update(enabled=True, **({} if x is True else {"value": x}))
        return v

    def alerts(self):
        return "".join(p.read_text() for p in sorted((self.v.STATE / "alerts").glob("*.txt"))) if (self.v.STATE / "alerts").exists() else ""

    def ids(self):
        return [o["client_order_id"] for o in self.b.orders]

    # ---- 规则没变 ----
    def test_same_orders_as_v2_all_day(self):
        """跑完整一天，v3 下的单和冻结版 v2 一模一样（代码、方向、股数、时刻）。"""
        at(9, 0)
        self.assertEqual(self.v.main(False), 0, self.alerts())
        v3 = [(o["symbol"], o["side"], o["qty"], o["submitted_at"][11:16]) for o in self.b.orders]
        self.assertEqual(self.b.shares(), 0)
        ids = self.ids()
        self.assertEqual(len(ids), len(set(ids)))
        global BROKER
        BROKER = self.b = Broker()
        v2 = load(HERE.parent / "strategy_validation/frozen_strategy/daybot_v2.py")
        v2.datetime, v2.time, v2.send, v2.print = FakeTime, SimpleNamespace(sleep=sleep, time_ns=lambda: len(self.b.orders)), self.b.send, lambda *a, **k: None
        at(9, 0)
        v2.main(False)
        self.assertEqual(v3, [(o["symbol"], o["side"], o["qty"], o["submitted_at"][11:16]) for o in self.b.orders])
        self.assertGreater(len({q for q in v3 if q[0] == "TQQQ"}), 5)
        self.assertEqual({q[0] for q in v3}, {"TQQQ", "QQQM", "SGOV"})

    def test_strategy_functions_untouched(self):
        for f in ("decide", "target", "leverage", "vote", "rebalance", "move", "flat", "main", "room", "most", "ledger"):
            self.assertTrue(getattr(self.v.bot, f).__code__.co_filename.endswith("frozen_strategy/daybot_v2.py"), f)

    # ---- 启动、锁、确认 ----
    def test_lock_blocks_second_copy(self):
        import fcntl
        with open(self.v.STATE / "lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertEqual(self.v.main(False), 2)
        self.assertEqual(self.b.orders, [])
        self.assertIn("已经有一个", self.alerts())

    def test_needs_confirm_and_paper_address(self):
        self.v.CFG["confirmed"] = False
        self.assertEqual(self.v.main(False), 1)
        self.v.CFG["confirmed"], self.v.BROKER = True, "https://api.alpaca.markets/v2"
        self.assertEqual(self.v.main(False), 1)
        self.assertEqual(self.b.orders, [])
        self.assertIs(json.loads((V3.parent / "risk_config.json").read_text())["confirmed"], False)
        self.assertFalse([k for k, x in json.loads((V3.parent / "risk_config.json").read_text())["limits"].items() if x["enabled"]])

    def test_other_robot_blocks_opening(self):
        self.b.mode = "ok"
        self.b.send("POST", "https://paper-api.alpaca.markets/v2/orders", {"symbol": "TQQQ", "qty": "5", "side": "buy", "client_order_id": "ea-TQQQ-123"})
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertEqual(self.b.shares(), 5)
        self.v.bot.move(0)  # 平仓不拦
        self.assertEqual(self.b.shares(), 0)

    # ---- 幂等、重复、断网 ----
    def test_order_id_is_deterministic(self):
        self.v.bot.move(20)
        self.assertEqual(self.ids(), ["ea-20270113-1000-TQQQ-L20"])
        self.v.bot.move(-7)
        self.assertEqual(self.ids()[1:], ["ea-20270113-1000-TQQQ-L0", "ea-20270113-1000-TQQQ-S7"])
        self.assertEqual(self.b.shares(), -7)

    def test_reply_lost_no_double(self):
        self.b.mode = "lost"
        self.v.bot.move(20)
        self.assertEqual((self.b.shares(), len(self.b.orders)), (20, 1))

    def test_request_dropped_is_resent_same_id(self):
        self.b.mode = "drop"
        n = [0]
        def back():
            n[0] += 1
            self.b.mode = "ok"
        self.b.timers.append(back)
        self.v.bot.move(20)
        self.assertEqual((self.b.shares(), self.ids()), (20, ["ea-20270113-1000-TQQQ-L20"]))

    def test_restart_with_live_order_adopts_it(self):
        self.b.mode = "lost_hang"  # 单到了、没成交、回话丢了，程序此时被杀
        self.b.fail = lambda m, u: RuntimeError("GET x 返回 500") if m == "GET" and self.b.orders else None
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.b.fail = None
        self.v = self.boot()
        self.b.timers.append(lambda: [self.b.fill(o, 20) for o in self.b.orders if o["status"] == "new"])
        self.v.bot.move(20)
        self.assertEqual((self.b.shares(), len(self.b.orders)), (20, 1))

    def test_restart_main_cancels_leftover_orders(self):
        self.b.mode = "hang"
        self.v.bot.held()
        self.v.bot.order("TQQQ", 20)
        self.v, self.b.mode = self.boot(), "ok"
        self.v.cancel(self.v.OURS)
        self.assertEqual(self.b.orders[0]["status"], "canceled")
        self.v.bot.move(20)
        self.assertEqual((self.b.shares(), self.ids()[-1]), (20, "ea-20270113-1000-TQQQ-L20-r2"))

    def test_restart_midday_same_day_plan(self):
        """中午被杀再重启：满仓股数不变，不因为重启多下单，收盘照样平。"""
        at(9, 0)
        real = self.b.send
        def killer(method, url, body=None):
            if Clock.t.hour == 12:
                raise KeyboardInterrupt
            return real(method, url, body)
        self.b.send = killer
        with self.assertRaises(KeyboardInterrupt):
            self.v.main(False)
        full, n = json.loads((self.v.STATE / "full.json").read_text())["full"], self.b.shares()
        self.assertNotEqual(n, 0)
        self.b.send = real
        self.v = self.boot()
        self.assertEqual(self.v.main(False), 0, self.alerts())
        self.assertEqual(json.loads((self.v.STATE / "full.json").read_text())["full"], full)
        self.assertEqual(self.b.shares(), 0)
        self.assertEqual(len(self.ids()), len(set(self.ids())))

    def test_old_live_order_cancelled_before_new(self):
        self.b.mode = "hang"
        self.v.bot.held()
        self.v.bot.order("TQQQ", 20)
        self.b.mode = "ok"
        at(10, 5, 3)
        self.v.bot.move(12)
        self.assertEqual((self.b.orders[0]["status"], self.b.shares()), ("canceled", 12))

    def test_stuck_cancel_blocks_new_order(self):
        self.b.mode, self.b.stuck_cancel = "hang", True
        for t in (0, 5):
            at(10, t, 3)
            with self.assertRaises(RuntimeError):
                self.v.bot.move(20 + t)
        self.assertEqual(len(self.b.orders), 1)
        self.assertIn("没确认撤掉", self.alerts())

    def test_position_lag_no_double(self):
        """成交了但持仓接口还是旧数：不许再买一遍。"""
        self.b.lag = {}
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        at(10, 5, 3)
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertEqual(len(self.b.orders), 1)

    def test_partial_fill_then_topped_up(self):
        self.b.mode = "partial"
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertEqual((self.b.shares(), self.b.orders[0]["status"]), (10, "canceled"))
        self.assertIn("30 秒只到 10 股", self.alerts())
        self.assertEqual(self.v.bot.ledger()[1]["TQQQ"], 10)  # 没有 filled_at 也不崩
        self.b.mode = "ok"
        at(10, 5, 3)
        self.v.bot.move(20)
        self.assertEqual(self.b.shares(), 20)

    def test_v2_ledger_crashes_on_cancelled_partial(self):
        """证明 v2 的缺陷：部分成交后撤单且 filled_at 为空，账本直接崩。"""
        self.test_partial_fill_then_topped_up()
        v2 = load(HERE.parent / "strategy_validation/frozen_strategy/daybot_v2.py")
        v2.datetime, v2.send = FakeTime, self.b.send
        with self.assertRaises(TypeError):
            v2.ledger()

    def test_get_retries_then_recovers(self):
        n = [0]
        def flaky(m, u):
            n[0] += 1
            return subprocess.CalledProcessError(6, ["curl"]) if n[0] < 3 else None
        self.b.fail = flaky
        self.assertEqual(self.v.bot.held(), 0)
        self.b.fail, n[0] = lambda m, u: n.__setitem__(0, n[0] + 1) or RuntimeError("GET x 返回 401：no"), 0
        with self.assertRaises(RuntimeError):
            self.v.bot.held()
        self.assertEqual(n[0], 1)  # 钥匙错这种不会好的，不重试

    def test_outage_midday_recovers(self):
        at(9, 0)
        def outage():
            self.b.down = Clock.t.hour == 11
        self.b.timers.append(outage)
        self.assertEqual(self.v.main(False), 1)
        self.assertEqual(self.b.shares(), 0)
        self.assertIn("出错", self.alerts())
        self.assertTrue([o for o in self.b.orders if o["submitted_at"][11:13] == "17"])  # 12 点以后又接着做

    def test_garbage_json(self):
        self.b.fail = lambda m, u: ValueError("Expecting value")
        with self.assertRaises(ValueError):
            self.v.bot.held()

    def test_reject_raises_alert(self):
        self.b.mode = "reject"
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertIn("被拒", self.alerts())
        self.assertEqual(self.v.sent(), {"ea-20270113-1000-TQQQ-L20": "拒单"})

    # ---- 对账 ----
    def test_reconcile(self):
        self.v.bot.move(20)
        self.v.reconcile()
        self.assertEqual(self.alerts(), "")
        self.b.pos["QQQM"] = 3
        self.v.reconcile()
        self.assertIn("持仓对不上", self.alerts())
        self.b.pos["QQQM"], self.b.orders = 0, []
        self.v.reconcile()
        self.assertIn("券商那边却没有", self.alerts())

    def test_only_closes_own_shares(self):
        self.v.bot.move(20)
        self.b.pos["TQQQ"] += 100  # 用户自己另外买的
        at(15, 59, 3)
        with self.assertRaises(RuntimeError):
            self.v.bot.move(0)
        self.assertEqual(self.b.shares(), 100)

    # ---- 钱、保证金、杠杆 ----
    def test_margin_by_hand(self):
        price = {"QQQM": 275.0, "TQQQ": 50.0, "SGOV": 100.0}
        # QQQM 40 股 = 11,000；TQQQ 空 54 股 = 2,700；SGOV 26 股 = 2,600
        first, keep = self.v.margin({"QQQM": 40, "TQQQ": -54, "SGOV": 26}, price)
        self.assertAlmostEqual(first, 5500 + 2430 + 1300)
        self.assertAlmostEqual(keep, 3300 + 2430 + 780)
        first, keep = self.v.margin({"QQQM": 40, "TQQQ": 54, "SGOV": 26}, price)
        self.assertAlmostEqual(first, 5500 + 2025 + 1300)
        first, _ = self.v.margin({"QQQM": 40, "TQQQ": -54, "SGOV": 26}, price, {"TQQQ": {"margin_requirement_short": "100"}})
        self.assertAlmostEqual(first, 5500 + 2700 + 1300)  # 券商要得更高就用券商的
        _, keep = self.v.margin({"TQQQ": -100}, {"TQQQ": 5.0})
        self.assertAlmostEqual(keep, 500)  # 每股至少 5 美元

    def test_limits_warn_or_block(self):
        cases = {"max_order_equity": 0.05, "max_orders_per_day": 0, "max_exposure": 0.1, "margin_use": 0.05, "buying_power": 0.001}
        for name, x in cases.items():
            with self.subTest(name):
                self.setUp()
                self.v.CFG["limits"][name]["value"] = x
                self.v.bot.move(20)
                self.assertEqual(self.b.shares(), 20)
                self.assertIn("阈值未启用", self.alerts())
                self.v.CFG["limits"][name]["enabled"] = True
                at(10, 5, 3)
                with self.assertRaises(RuntimeError):
                    self.v.bot.move(40)
                self.v.bot.move(5)  # 减仓不拦
                self.assertEqual(self.b.shares(), 5)

    def test_account_blocked(self):
        self.b.asset["account"] = {"trading_blocked": True}
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertEqual(self.b.orders, [])

    def test_equity_jump(self):
        self.v.append(self.v.STATE / "equity.jsonl", '{"date": "2027-01-12", "equity": 20000}')
        self.v.CFG["limits"]["day_loss"]["enabled"] = True
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertIn("少了 50.0%", self.alerts())
        with self.assertRaises(RuntimeError):
            self.v.sane(float("nan"))

    # ---- 行情、时间、停牌 ----
    def test_clock_skew(self):
        self.b.skew = -40
        self.v.CFG["limits"]["clock_skew_seconds"]["enabled"] = True
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertIn("本机时间和券商差 -40", self.alerts())

    def test_stale_and_missing_bars(self):
        open_ = FakeTime.now(NY).replace(hour=9, minute=30, second=0, microsecond=0)
        at(12, 0, 3)
        self.v.bot.today_bars(open_, FakeTime.now(NY))
        self.assertEqual(self.alerts(), "")
        self.b.cut = 8
        self.v.bot.today_bars(open_, FakeTime.now(NY))
        self.assertIn("行情晚了", self.alerts())
        self.assertIn("缺 7 根", self.alerts())
        self.v.CFG["limits"]["bars_behind_minutes"]["enabled"] = True
        with self.assertRaises(RuntimeError):
            self.v.bot.today_bars(open_, FakeTime.now(NY))

    def test_missing_daily_bar(self):
        self.v.bot.closes(FakeTime.now(NY))
        self.assertEqual(self.alerts(), "")
        self.b.last_daily = date(2027, 1, 11)
        self.v.bot.closes(FakeTime.now(NY))
        self.assertIn("日线只到 2027-01-11，缺 1 个", self.alerts())

    def test_no_price(self):
        self.b.trade_missing = "TQQQ"
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertIn("没有最新价", self.alerts())

    def test_halt(self):
        """停牌：报价不动→提醒；单子挂着→30 秒撤掉，复牌后不会突然成交。"""
        self.b.quote_age, self.b.mode = 300, "hang"
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertIn("可能停牌", self.alerts())
        self.assertEqual(self.b.orders[0]["status"], "canceled")
        self.b.closed = True  # 全市场熔断，券商时钟说没开市
        at(10, 5, 3)
        with self.assertRaises(RuntimeError):
            self.v.bot.move(20)
        self.assertEqual(len(self.b.orders), 1)

    def test_not_borrowable(self):
        self.b.asset["TQQQ"] = {"easy_to_borrow": False}
        self.v.CFG["limits"]["asset_status"]["enabled"] = True
        self.v.bot.move(20)  # 做多不受影响
        with self.assertRaises(RuntimeError):
            self.v.bot.move(-20)
        self.assertEqual(self.b.shares(), 0)

    # ---- 分红、拆股 ----
    def test_split_and_dividend(self):
        at(15, 51, 3, date(2027, 1, 6))
        self.v.bot.held("QQQM")
        self.v.bot.order("QQQM", 10)  # 250 美元买 10 股
        at(10, 0, 3)
        self.v = self.boot()
        self.b.dividends = [{"ex_date": "2027-01-07", "symbol": "QQQM", "rate": 0.5}]
        cash, _ = self.v.bot.ledger()
        self.b.splits = [{"symbol": "QQQM", "ex_date": "2027-01-08", "new_rate": 2, "old_rate": 1}]
        self.v = self.boot()
        after, have = self.v.bot.ledger()
        self.assertEqual(have["QQQM"], 20)
        self.assertAlmostEqual(after, cash)
        self.assertAlmostEqual(after, 10_000 - 2500 + 5)
        self.v.reconcile()  # 模拟盘不处理拆股，持仓还是 10 股：要报警，不许照错的数加仓
        self.assertIn("或者拆股", self.alerts())
        self.b.pos["QQQM"] = 20  # 真账户会换成 20 股
        self.v.S["alerts"] = 0
        self.v.reconcile()
        self.assertEqual(self.v.S["alerts"], 0)

    # ---- 收盘没平掉、停机 ----
    def test_not_flat_at_close(self):
        at(9, 0)
        def halt():
            if Clock.t.hour == 15 and Clock.t.minute >= 56:
                self.b.mode = "hang"
        self.b.timers.append(halt)
        self.assertEqual(self.v.main(False), 1)
        self.assertNotEqual(self.b.shares(), 0)
        self.assertIn("要人工去 Alpaca 平", self.alerts())
        self.assertFalse([o for o in self.b.orders if o["status"] == "new"])  # 没留下会在第二天开盘成交的单
        left = self.b.shares()
        self.b.mode, self.b.timers = "ok", []
        at(9, 0, 0, date(2027, 1, 14))  # 第二天一开盘先平
        self.v = self.boot()
        n = len(self.b.orders)
        self.v.main(False)
        first = self.b.orders[n]
        self.assertEqual((first["symbol"], int(first["qty"]), first["submitted_at"][11:16]), ("TQQQ", abs(left), "14:30"))

    def test_leftover_sold_on_half_day(self):
        self.v.bot.move(20)
        self.b.halves = {date(2027, 1, 14)}
        at(9, 0, 0, date(2027, 1, 14))
        self.v = self.boot()
        self.v.main(False)
        self.assertEqual(self.b.shares(), 0)

    def test_v2_keeps_leftover_on_half_day(self):
        """证明 v2 的缺陷：半天市直接退出，昨天漏平的 TQQQ 继续拿着。"""
        self.v.bot.move(20)
        self.b.halves = {date(2027, 1, 14)}
        at(9, 0, 0, date(2027, 1, 14))
        v2 = load(HERE.parent / "strategy_validation/frozen_strategy/daybot_v2.py")
        v2.datetime, v2.time, v2.send, v2.print = FakeTime, SimpleNamespace(sleep=sleep), self.b.send, lambda *a, **k: None
        with self.assertRaises(SystemExit):
            v2.main(False)
        self.assertEqual(self.b.shares(), 20)

    def test_overslept_flat_is_reported(self):
        """电脑 15:54 睡着、16:05 才醒：v2 会悄悄跳过平仓、退出码还是 0，v3 要报警。"""
        at(9, 0)
        def doze():
            if Clock.t.hour == 15 and Clock.t.minute == 54:
                at(16, 5)
        self.b.timers.append(doze)
        self.assertEqual(self.v.main(False), 1)
        self.assertNotEqual(self.b.shares(), 0)
        self.assertIn("没平", self.alerts())

    def test_stop_file(self):
        at(9, 0)
        def stop():
            if Clock.t.hour == 11 and Clock.t.minute == 2:
                self.v.STOP.touch()
        self.b.timers.append(stop)
        self.assertEqual(self.v.main(False), 1)
        self.assertEqual(self.b.shares(), 0)
        self.assertEqual(self.b.orders[-1]["submitted_at"][11:16], "16:02")  # 几秒内就平
        n = len(self.b.orders)
        self.v = self.boot()
        self.assertEqual(self.v.main(False), 1)  # 文件还在，重启也不开工
        self.assertEqual(len(self.b.orders), n)
        self.v.S["stopping"] = True
        self.v.bot.held("QQQM")
        with self.assertRaises(RuntimeError):
            self.v.bot.order("QQQM", 5)

    def test_crash_flattens(self):
        self.v.bot.move(20)
        self.v = self.boot()
        self.v.bot.main = lambda look: 1 / 0
        self.assertEqual(self.v.main(False), 1)
        self.assertEqual(self.b.shares(), 0)
        self.assertIn("ZeroDivisionError", self.alerts())

    # ---- 日志 ----
    def test_log_appends_every_request(self):
        self.v.bot.move(20)
        path = self.v.STATE / "logs/2027-01-13.jsonl"
        a = path.read_text()
        rows = [json.loads(x) for x in a.splitlines()]
        post = [r for r in rows if r.get("method") == "POST"]
        self.assertEqual(len(post), 1)
        self.assertTrue(post[0]["ok"] and "id0" in post[0]["result"])
        self.b.down = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.v.bot.held()
        b = path.read_text()
        self.assertTrue(b.startswith(a))
        self.assertEqual(sum('"ok": false' in x for x in b.splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
