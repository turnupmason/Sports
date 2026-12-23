"""第三阶段：安全版（../Risk_Management/daybot_v3_safe.py）的故障注入。假券商直接用第二阶段的 Tests/test_risk.py。不联网，不下单。
python3 test_risk3.py    约 1 分钟；结果写 ../Raw_Results/risk_tests.csv。第二阶段那 40 条也会在安全版上重跑一遍。"""
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
P2 = HERE.parent / "strategy_research_phase2"


def load(path):
    spec = importlib.util.spec_from_file_location("m", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = load(P2 / "Tests/test_risk.py")
T.load = lambda path=None: load(path) if path else load(HERE / "Risk_Management/daybot_v3_safe.py").v3
LIMITS = json.loads((P2 / "Risk_Management/risk_config.json").read_text())["limits"]
ROWS, NEXT = [], date(2027, 1, 14)


def tearDownModule():
    with open(HERE / "Raw_Results/risk_tests.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("项目", "场景", "期望", "实际", "通过"), *ROWS])


class Again(T.Risk):
    """第二阶段 40 条原样在安全版上重跑：阈值和开关恢复成当时的（全部只报警）。"""
    def boot(self, **enable):
        v = super().boot()
        v.CFG["limits"] = json.loads(json.dumps(LIMITS))
        for k in enable:
            v.CFG["limits"][k]["enabled"] = True
        return v

    # 下面两条是故意改掉的行为，换成新的期望
    def test_stale_and_missing_bars(self):
        with self.assertRaisesRegex(AssertionError, "RuntimeError not raised"):  # 行情晚了不再整次跳过
            super().test_stale_and_missing_bars()
        with self.assertRaisesRegex(RuntimeError, "不开新仓"):
            self.v.bot.move(20)

    def test_strategy_functions_untouched(self):
        with self.assertRaisesRegex(AssertionError, "flat"):  # 只有 flat 外面包了一层“先撤单”
            super().test_strategy_functions_untouched()
        for f in ("decide", "target", "leverage", "vote", "rebalance", "move", "main", "room", "most", "ledger"):
            self.assertTrue(getattr(self.v.bot, f).__code__.co_filename.endswith("frozen_strategy/daybot_v2.py"), f)

    @classmethod
    def tearDownClass(cls):
        n = sum(k.startswith("test_") for k in dir(T.Risk))
        bad = sum(r[0] == "回归" for r in ROWS)
        ROWS.append(("回归", f"第二阶段 {n} 条测试在安全版上重跑", "全部通过", f"{n - 2 - bad} 条原样通过；2 条的期望按故意改掉的行为改写；失败 {bad} 条", "否" if bad else "是"))

    def tearDown(self):
        if not self._outcome.success:
            ROWS.append(("回归", self._testMethodName, "通过", "失败", "否"))


class New(unittest.TestCase):
    alerts = T.Risk.alerts
    old = False  # True：换成第二阶段原版，用来证明洞确实存在

    def fresh(self, on="推荐", old=False):
        """一套新的假券商、新目录、新程序。on：“推荐”按推荐配置，“全开”13 条全开，或只开某一条。"""
        T.BROKER = self.b = T.Broker()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.on, self.old = on, old
        self.v = self.boot()
        T.at(10, 0, 3)

    def boot(self):
        was = T.load
        if self.old:
            T.load = lambda path=None: load(P2 / "Risk_Management/daybot_v3.py")
        try:
            v = T.Risk.boot(self)
        finally:
            T.load = was
        for k, x in v.CFG["limits"].items():
            if self.on != "推荐":
                x.update(enabled=self.on in ("全开", k), value=LIMITS[k]["value"])
        return v

    def check(self, item, scene, want, got, ok):
        ROWS.append((item, scene, want, str(got), "是" if ok else "否"))
        self.assertTrue(ok, f"{item}｜{scene}｜{got}｜{self.alerts()[-600:]}")

    def when(self, h, m, act, s=0):
        """假时钟走到某一刻时做一件事，只做一次。"""
        done = []
        def f():
            t = T.Clock.t
            if not done and (t.hour, t.minute, t.second) >= (h, m, s):
                done.append(1)
                act()
        self.b.timers.append(f)

    def tries(self, want, symbol="TQQQ"):
        """试着调到 want 股，返回最后几股；被拦就停在原地。"""
        v = self.v
        try:
            if symbol == "TQQQ":
                v.bot.move(want)
            else:
                v.bot.order(symbol, want - v.bot.held(symbol))
        except RuntimeError:
            pass
        return self.b.shares(symbol)

    def day(self, start=(9, 0)):
        T.at(*start, 0, T.Clock.t.date())
        return self.v.main(False)

    def time_of(self, o):
        return T.datetime.fromisoformat(o["submitted_at"][:19] + "+00:00").astimezone(T.NY).strftime("%H:%M:%S")

    def opens_after(self, hhmm):
        """这个时刻以后，让 TQQQ 仓位变大的单有几张。"""
        pos, n, cuts = 0, 0, 0
        for o in self.b.orders:
            if o["symbol"] == "TQQQ":
                new = pos + int(o["filled_qty"]) * (1 if o["side"] == "buy" else -1)
                if self.time_of(o) >= hhmm:
                    n, cuts = n + (abs(new) > abs(pos)), cuts + (abs(new) < abs(pos))
                pos = new
        return n, cuts

    # ---- 任务书列的 13 个场景 ----
    def test_01_stop(self):
        self.fresh("全开")
        self.when(11, 2, lambda: self.v.STOP.touch())
        code = self.day()
        last = self.time_of(self.b.orders[-1])
        self.check("紧急停止开仓", "11:02 建 STOP 文件", "1 分钟内平掉 TQQQ，之后不再下单，退出码 1", f"最后一单 {last}，剩 {self.b.shares()} 股，退出码 {code}", self.b.shares() == 0 and last < "11:03:00" and code == 1)
        n = len(self.b.orders)
        self.v = self.boot()
        self.v.main(False)
        self.check("紧急停止开仓", "STOP 还在时重启", "不下单", f"新增 {len(self.b.orders) - n} 单", len(self.b.orders) == n)

    def test_02_cancel_all(self):
        self.fresh("全开")
        self.b.mode = "hang"
        for s in ("TQQQ", "QQQM", "SGOV"):
            self.v.bot.held(s)
            self.v.bot.order(s, 5)
        self.b.post({"symbol": "QQQM", "qty": "1", "side": "buy", "client_order_id": "manual-1"})
        self.v.cancel(self.v.OURS)
        got = [o["status"] for o in self.b.orders]
        self.check("撤销所有挂单", "三张自己的挂单，一张用户手下的", "自己的全撤，用户的不碰", got, got == ["canceled"] * 3 + ["new"])

    def test_03_safe_flat(self):
        for old in (True, False):
            self.fresh("全开", old)
            def pend():  # 开仓单卡在券商那边，撤也没确认；15:59:20 才成交
                self.b.mode, self.b.stuck_cancel = "hang", True
                self.v.note("ea-late", "收到")
                self.b.post({"symbol": "TQQQ", "qty": "20", "side": "buy", "client_order_id": "ea-late"})
                self.b.mode = "ok"
            def fill():
                self.b.stuck_cancel = False
                self.b.fill(self.b.orders[0], 20)
            self.when(15, 58, pend)
            self.when(15, 59, fill, 20)
            self.day((15, 57))
            end = T.Clock.t.strftime("%H:%M:%S")
            T.sleep(max(0, 25 - T.Clock.t.second) if end < "15:59:25" else 0)
            left = self.b.shares()
            if old:
                self.check("安全平仓", "【第二阶段原版】持仓 0、开仓单还挂着，15:59:20 才成交", "复现缺陷：平仓直接返回，留下 20 股", f"{end} 收工，剩 {left} 股", left == 20)
            else:
                self.check("安全平仓", "持仓 0、开仓单还挂着，15:59:20 才成交", "16:00 前平掉", f"{end} 收工，剩 {left} 股", left == 0 and end < "16:00:00")

    def test_04_outage(self):
        self.fresh("全开")
        self.b.timers.append(lambda: setattr(self.b, "down", T.Clock.t.hour == 11))
        self.day()
        n = sum(self.time_of(o) >= "12:00" for o in self.b.orders)
        self.check("断网后恢复", "11:00 到 12:00 断网", "恢复后接着做，收盘空仓", f"12:00 后 {n} 单，剩 {self.b.shares()} 股", n > 0 and self.b.shares() == 0)
        for old in (True, False):
            self.fresh("全开", old)
            self.when(11, 2, lambda: (self.v.STOP.touch(), setattr(self.b, "down", True)))
            self.when(11, 30, lambda: setattr(self.b, "down", False))
            self.day()
            left, t = self.b.shares(), self.time_of(self.b.orders[-1])
            if old:
                self.check("断网后恢复", "【第二阶段原版】紧急停机时正好断网 28 分钟", "复现缺陷：试一轮就退出，仓位留着", f"剩 {left} 股", left != 0)
            else:
                self.check("断网后恢复", "紧急停机时正好断网 28 分钟", "网一通就平", f"{t} 平，剩 {left} 股", left == 0 and "11:30" <= t < "11:32")
        self.fresh("全开")
        self.when(15, 55, lambda: setattr(self.b, "down", True), 30)
        self.when(15, 59, lambda: setattr(self.b, "down", False), 35)
        self.day()
        self.check("断网后恢复", "15:55:30 到 15:59:35 断网", "16:00 前平掉", f"剩 {self.b.shares()} 股", self.b.shares() == 0)

    def test_05_api_timeout(self):
        def dead(part, cost):
            def f(method, url):
                if part in url:
                    T.sleep(cost)
                    return subprocess.CalledProcessError(28, ["curl"])
            return f
        for old in (True, False):
            self.fresh("全开", old)
            cost = 40 if old else 10
            self.when(15, 56, lambda: setattr(self.b, "fail", dead("corporate-actions", cost)))
            self.day()
            left = self.b.shares()
            if old:
                self.check("券商 API 超时", "【第二阶段原版】15:56 起分红接口一直超时", "复现缺陷：平仓单下不出去，过夜", f"剩 {left} 股", left != 0)
            else:
                self.check("券商 API 超时", "15:56 起分红接口一直超时", "照样平掉", f"剩 {left} 股", left == 0)
        self.fresh("全开", old=True)
        self.tries(20)
        self.when(15, 56, lambda: setattr(self.b, "fail", dead("/clock", 40)))
        T.at(15, 59, 3)
        T.sleep(0)
        try:
            self.v.bot.flat()
        except SystemExit:
            pass
        self.check("券商 API 超时", "【第二阶段原版】15:56 起时钟接口一直超时", "复现缺陷：平仓单下不出去，过夜", f"剩 {self.b.shares()} 股", self.b.shares() == 20)
        self.fresh("全开")
        self.tries(20)
        self.b.fail = dead("/clock", 10)
        T.at(10, 5, 3)
        a, b = self.tries(40), self.tries(5)
        self.v.bot.flat()
        self.check("券商 API 超时", "时钟接口一直超时", "不加仓；减仓、平仓照做", f"想加到 40 停在 {a}，减到 {b}，平到 {self.b.shares()}", (a, b, self.b.shares()) == (20, 5, 0))
        self.fresh("全开")
        self.b.fail = dead("corporate-actions", 10)  # 一开始就没拿到过
        a = self.tries(20)
        self.b.fail = None
        T.at(10, 5, 3)
        self.tries(20)
        T.at(10, 10, 3)
        self.check("券商 API 超时", "分红接口从开工就坏，后来好了", "坏时不开仓，好了以后能开", f"{a} 股 → {self.tries(20)} 股", a == 0 and self.b.shares() == 20)
        seen = []
        m = load(HERE / "Risk_Management/daybot_v3_safe.py")
        m.old.run = lambda cmd, **k: seen.append(cmd[cmd.index("-m") + 1]) or subprocess.CompletedProcess(cmd, 0, "{}\n200")
        m.bot.send("GET", f"{m.bot.BROKER}/clock"), m.bot.send("GET", f"{m.bot.DATA}?x=1")
        self.check("券商 API 超时", "一个请求最多等多久", "券商 10 秒，行情 40 秒", seen, seen == ["10", "40"])

    def test_06_duplicate(self):
        self.fresh("全开")
        self.b.mode = "lost"
        self.tries(20)
        self.b.mode = "ok"
        self.tries(20)
        self.check("重复订单", "单成交了但回话丢了，再要求调到同样股数", "只有 1 张单、20 股", f"{len(self.b.orders)} 张、{self.b.shares()} 股", (len(self.b.orders), self.b.shares()) == (1, 20))

    def test_07_partial(self):
        self.fresh("全开")
        self.tries(20)
        self.b.mode = "partial"
        self.when(15, 59, lambda: setattr(self.b, "mode", "ok"), 20)
        T.at(15, 59, 3)
        self.v.bot.flat()
        t = T.Clock.t.strftime("%H:%M:%S")
        self.check("部分成交", "15:59 平 20 股，只成交 10 股", "撤掉剩下的，补一张，16:00 前归零", f"{t} 剩 {self.b.shares()} 股，{[o['qty'] for o in self.b.orders]}", self.b.shares() == 0 and t < "16:00:00")

    def test_08_second_copy(self):
        import fcntl
        self.fresh("全开")
        with open(self.v.STATE / "lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            code = self.v.main(False)
        self.check("程序重复启动", "同一台机器再开一个", "退出码 2，不下单", f"退出码 {code}，{len(self.b.orders)} 单", code == 2 and not self.b.orders)
        self.b.post({"symbol": "TQQQ", "qty": "5", "side": "buy", "client_order_id": "ea-TQQQ-1"})
        a = self.tries(20)
        self.v.bot.flat()
        self.check("程序重复启动", "另一台机器（或旧版）也在下单", "不加仓，平仓照做", f"停在 {a} 股，平到 {self.b.shares()}", (a, self.b.shares()) == (5, 0))

    def test_09_money(self):
        for name, hurt in {"账户被限制交易": lambda: self.b.asset.update(account={"trading_blocked": True}), "购买力变成 0": lambda: setattr(self.b, "power", 0),
                           "购买力是负数": lambda: setattr(self.b, "power", -5000), "账面净值算成负数": lambda: self.b.dividends.append({"ex_date": "2027-01-13", "symbol": "QQQM", "rate": -9e4}),
                           "昨天净值是今天两倍": lambda: self.v.append(self.v.STATE / "equity.jsonl", '{"date": "2027-01-12", "equity": 20000}')}.items():
            self.fresh("推荐")
            if "负数" in name and "净值" in name:
                T.at(10, 0, 3, date(2027, 1, 12))
                self.v.bot.held("QQQM"), self.v.bot.order("QQQM", 1)  # 昨天拿着 1 股，今天来一笔荒唐分红
                T.at(10, 0, 3)
                hurt()
                self.b.post({"symbol": "TQQQ", "qty": "20", "side": "buy", "client_order_id": "ea-seed"}), self.v.note("ea-seed", "收到")
            else:
                self.tries(20)
                hurt()
            T.at(10, 5, 3)
            a, b = self.tries(40), self.tries(5)
            self.v.bot.flat()
            self.check("账户资金异常", name, "不加仓；减仓、平仓照做", f"想加到 40 停在 {a}，减到 {b}，平到 {self.b.shares()}", (a, b, self.b.shares()) == (20, 5, 0))

    def test_10_negative(self):
        self.fresh("全开")
        self.tries(20)
        self.b.post({"symbol": "TQQQ", "qty": "200", "side": "sell", "client_order_id": "ea-oops"})  # 多卖了，变成空 180 股
        T.at(10, 5, 3)
        a = self.b.shares()
        self.v.bot.flat()
        self.check("负持仓", "平多时卖过头，变成空 180 股", "买回到 0，不来回翻", f"{a} → {self.b.shares()}", (a, self.b.shares()) == (-180, 0))
        self.fresh("全开")
        self.b.pos["TQQQ"] = -30
        T.at(15, 59, 3)
        try:
            self.v.bot.flat()
        except SystemExit:
            pass
        self.check("负持仓", "账户里有 30 股空头，但不是机器人下的", "不碰，报警等人", f"剩 {self.b.shares()}，{len(self.b.orders)} 单", self.b.shares() == -30 and not self.b.orders and "对不上" in self.alerts())

    def test_11_overnight(self):
        for n in (20, -20):
            self.fresh("全开")
            self.tries(n)
            T.at(9, 0, 0, NEXT)
            self.v = self.boot()
            k = len(self.b.orders)
            self.v.main(False)
            o = self.b.orders[k]
            self.check("意外隔夜持仓", f"昨天留下 {n} 股", "9:30 一开盘先平", f"{self.time_of(o)} {o['side']} {o['qty']}，收盘剩 {self.b.shares()}", self.time_of(o) < "09:31:00" and o["qty"] == "20" and o["side"] == ("sell" if n > 0 else "buy") and self.b.shares() == 0)

        self.fresh("全开")
        self.tries(20)
        self.b.holidays = {NEXT}
        T.at(9, 0, 0, NEXT)
        self.v = self.boot()
        self.v.main(False)
        end = T.Clock.t.strftime("%H:%M")
        self.check("意外隔夜持仓", "昨天留下 20 股，今天休市", "平不了，马上报警退出，不空转一天", f"{end} 退出，剩 {self.b.shares()} 股，报警{'有' if '人工' in self.alerts() else '无'}", end < "09:05" and "人工" in self.alerts())

    def test_12_halt(self):
        self.fresh("全开")
        self.when(13, 0, lambda: (setattr(self.b, "mode", "hang"), setattr(self.b, "quote_age", 9999)))
        self.when(13, 30, lambda: (setattr(self.b, "mode", "ok"), setattr(self.b, "quote_age", 0)))
        self.day()
        n = sum(o["status"] == "new" for o in self.b.orders)
        self.check("交易所暂停交易", "13:00 到 13:30 停牌", "没有遗留挂单，收盘空仓", f"遗留 {n} 单，剩 {self.b.shares()} 股", n == 0 and self.b.shares() == 0)
        self.fresh("全开")
        self.when(15, 56, lambda: setattr(self.b, "mode", "hang"))
        self.day()
        n = sum(o["status"] == "new" for o in self.b.orders)
        self.check("交易所暂停交易", "15:56 停牌到收盘", "平不掉（没人能平），但报警要人工，且不留挂单", f"剩 {self.b.shares()} 股，遗留 {n} 单，报警{'有' if '人工' in self.alerts() else '无'}", self.b.shares() != 0 and n == 0 and "人工" in self.alerts())
        self.fresh("全开")
        self.tries(20)
        self.b.closed = True  # 全市场熔断
        T.at(10, 5, 3)
        k = len(self.b.orders)
        self.tries(40)
        self.check("交易所暂停交易", "全市场熔断，券商时钟说没开市", "不下单（免得排队到复牌）", f"新增 {len(self.b.orders) - k} 单", len(self.b.orders) == k)

    def test_13_stale(self):
        self.fresh("全开")
        self.when(11, 1, lambda: setattr(self.b, "cut", 300))
        self.day()
        o, c = self.opens_after("11:01:00")
        self.check("行情长时间不更新", "11:01 起 QQQ 行情停住", "不开仓；15:59 平仓不靠行情，照平", f"之后开仓 {o} 单，剩 {self.b.shares()} 股", o == 0 and self.b.shares() == 0)
        for old in (True, False):
            self.fresh("全开", old)
            self.when(11, 1, lambda: setattr(self.b, "cut", 4))
            self.day()
            pos = sum(int(x["filled_qty"]) * (1 if x["side"] == "buy" else -1) for x in self.b.orders if x["symbol"] == "TQQQ" and self.time_of(x) < "15:50")
            o, c = self.opens_after("11:01:00")
            if old:
                self.check("行情长时间不更新", "【第二阶段原版】11:01 起行情慢 3 分钟，三条行情限制启用", "复现缺陷：该减仓也不减，抱到 15:59", f"15:50 还有 {pos} 股", pos > 0)
            else:
                self.check("行情长时间不更新", "11:01 起行情慢 3 分钟，三条行情限制启用", "信号转空时照样减到 0，不开新仓", f"15:50 有 {pos} 股，减仓 {c} 单、开仓 {o} 单，收盘剩 {self.b.shares()}", pos == 0 and o == 0 and c > 0 and self.b.shares() == 0)

    # ---- 13 条限制：逐条破坏，开仓要拦住，减仓和平仓不能拦 ----
    def hurt(self, name, tiny):
        """把第 name 条弄坏。tiny：数值类把阈值调到几乎 0（整天跑用），否则靠大单触发原阈值。返回一个会触发它的加仓目标。"""
        b, v = self.b, self.v
        eq = lambda x: (v.STATE / "equity.jsonl").write_text(json.dumps({"date": "2027-01-12", "equity": x}) + "\n")
        if name in ("max_order_equity", "max_orders_per_day", "max_exposure", "margin_use", "buying_power"):
            if tiny:
                v.CFG["limits"][name]["value"] = 0
            elif name == "max_orders_per_day":
                for i in range(45):
                    self.tries(20 + (i + 1) % 2)
            elif name == "buying_power":
                b.power = 100
            return {"max_order_equity": 400, "max_exposure": 180, "margin_use": 300}.get(name, 40)
        {"clock_skew_seconds": lambda: setattr(b, "skew", -40), "bars_behind_minutes": lambda: setattr(b, "cut", 4), "bars_missing_minutes": lambda: setattr(b, "cut", 7),
         "daily_bars_missing_days": lambda: setattr(b, "last_daily", date(2027, 1, 11)), "quote_age_seconds": lambda: setattr(b, "quote_age", 5000),
         "asset_status": lambda: b.asset.update({s: {"tradable": False} for s in T.PRICE}), "day_loss": lambda: eq(20000), "day_gain": lambda: eq(5000)}[name]()
        return 40

    def test_14_each_limit(self):
        for name in LIMITS:
            sym = "QQQM" if name == "daily_bars_missing_days" else "TQQQ"
            for on in (name, "全开"):
                self.fresh(on)
                self.tries(20, sym)
                big = self.hurt(name, False)
                start = self.b.shares(sym)
                T.at(10, 5, 3)
                now = T.FakeTime.now(T.NY)
                if name.startswith("bars"):
                    self.v.bot.today_bars(now.replace(hour=9, minute=30, second=0, microsecond=0), now)
                if name.startswith("daily"):
                    self.v.bot.closes(now)
                a = self.tries(big if sym == "TQQQ" else 24, sym)
                b = self.tries(5, sym)
                c = self.tries(0, sym)
                self.check("13 条限制", f"{name}（{'只开这一条' if on == name else '13 条全开'}）", "加仓拦住；减到 5、平到 0 都放行", f"加仓后 {a}（原 {start}），减到 {b}，平到 {c}", (a, b, c) == (start, 5, 0))

    def test_15_each_limit_all_day(self):
        for name in LIMITS:
            self.fresh("全开")
            self.when(11, 1, lambda: self.hurt(name, True))
            self.day()
            o, c = self.opens_after("11:01:00")
            only_swing = name.startswith("daily")  # 日线只管波段，日内照常
            self.check("13 条限制全开，跑一整天", f"11:01 起 {name} 一直超限", "之后只减不加，15:59 空仓" if not only_swing else "日内照常，波段不加仓，15:59 空仓",
                       f"TQQQ 加仓 {o} 单、减仓 {c} 单，收盘剩 {self.b.shares()}，QQQM {self.b.shares('QQQM')} 股", c > 0 and self.b.shares() == 0 and (self.b.shares("QQQM") == 0 if only_swing else o == 0))

    def test_16_recommended(self):
        cfg = json.loads((HERE / "Risk_Management/recommended_risk_config.json").read_text())
        self.fresh("推荐")
        self.v.CFG["confirmed"] = cfg["confirmed"]
        self.v.main(False)
        self.check("推荐配置", "confirmed 仍是 false 时启动", "不开工", f"confirmed={cfg['confirmed']}，{len(self.b.orders)} 单", cfg["confirmed"] is False and not self.b.orders)
        got, end = [], []
        for old in (True, False):
            self.fresh("推荐" if not old else "都不开", old)
            self.day()
            got.append([(o["symbol"], o["side"], o["qty"], self.time_of(o)[:5]) for o in self.b.orders])
            end.append({k: n for k, n in self.b.pos.items() if n})
        diff = [x for x in got[0] if x not in got[1]], [x for x in got[1] if x not in got[0]]
        ok = end[0] == end[1] and all(x[0] != "TQQQ" for x in diff[0] + diff[1])
        self.check("推荐配置", "没有故障的一天，和第二阶段原版逐单比", "TQQQ 一样，收盘持仓一样；波段可以从 15:51 推迟到 15:59", f"只在原版 {diff[0]}；只在推荐配置 {diff[1]}；收盘持仓 {end[0]} 和 {end[1]}", ok)


if __name__ == "__main__":
    unittest.main()
