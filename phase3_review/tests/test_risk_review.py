"""第 10 项：安全版的离线复核。假券商，不联网，不下单，confirmed 不动。
一、把第三阶段原来的测试原样重跑（结果写到这边，不覆盖原来的）。二、补四种原来没测的：半天市、交易所时钟坏、撤单撤不掉、突然借不到股票。
python3 tests/test_risk_review.py [类名.方法名…]   全部约 1 分钟；分三份同时跑更快"""
import csv
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("risk3", HERE.parent / "strategy_research_phase3/Tests/test_risk3.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
T = R.T
Again, Old = R.Again, R.New
R.tearDownModule = lambda: None


def tearDownModule():
    with open(HERE / f"results/risk_tests{os.environ.get('PART', '')}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("项目", "场景", "期望", "实际", "通过"), *R.ROWS])


class Review(R.New):
    def test_20_half_day(self):
        self.fresh("推荐")
        self.b.halves = {T.Clock.t.date()}
        self.day()
        self.check("半天市", "13:00 收市的日子照常启动", "整天不做，不下单", f"{len(self.b.orders)} 单", not self.b.orders)
        self.fresh("推荐")
        self.tries(20)
        self.b.halves = {R.NEXT}
        T.at(9, 0, 0, R.NEXT)
        self.v = self.boot()
        self.v.main(False)
        o = self.b.orders[-1]
        self.check("半天市", "昨天留下 20 股，今天 13:00 收市", "当天开市时间里平掉", f"{self.time_of(o)} {o['side']}，剩 {self.b.shares()} 股", self.b.shares() == 0 and self.time_of(o) < "13:00:00")

    def test_21_clock_down_all_day(self):
        self.fresh("推荐")
        self.when(11, 1, lambda: setattr(self.b, "fail", lambda m, u: T.subprocess.CalledProcessError(28, ["curl"]) if "/clock" in u else None))
        self.day()
        o, c = self.opens_after("11:01:00")
        self.check("交易所时钟坏了", "11:01 起时钟接口一直不通", "之后不开仓，减仓平仓照做，收盘空仓", f"开仓 {o} 单、减仓 {c} 单，剩 {self.b.shares()}", o == 0 and c > 0 and self.b.shares() == 0)

    def test_22_cancel_fails(self):
        self.fresh("推荐")
        self.b.mode, self.b.stuck_cancel = "hang", True
        a = self.tries(20)
        n = len(self.b.orders)
        T.at(10, 5, 3)
        self.tries(40)
        self.check("撤单撤不掉", "第一张单挂着，撤单一直没确认", "状态不明时不再下新单，并报警", f"{n} 单 → {len(self.b.orders)} 单，报警{'有' if '还没确认撤掉' in self.alerts() else '无'}", len(self.b.orders) == n == 1 and a == 0 and "还没确认撤掉" in self.alerts())
        self.b.mode, self.b.stuck_cancel = "ok", False
        self.b.fill(self.b.orders[0], 20)  # 晚到的成交
        T.at(15, 59, 3)
        self.v.bot.flat()
        self.check("撤单撤不掉", "那张单后来自己成交了 20 股", "15:59 照样平掉", f"剩 {self.b.shares()} 股", self.b.shares() == 0)

    def test_23_borrow_lost(self):
        self.fresh("推荐")
        a = self.tries(-20)
        self.b.asset["TQQQ"] = {"easy_to_borrow": False}
        T.at(10, 5, 3)
        b, c = self.tries(-40), self.tries(-5)
        d = self.tries(20)
        self.v.bot.flat()
        self.check("突然借不到股票", "空 20 股后券商改成不好借", "不加空；减空、平空、做多都照做", f"{a} → 想空 40 停在 {b} → 减到 {c} → 做多 {d} → 平到 {self.b.shares()}", (a, b, c, d, self.b.shares()) == (-20, -20, -5, 20, 0))

    def test_24_what_is_on(self):
        self.fresh("推荐")
        c = json.loads((R.HERE / "Risk_Management/recommended_risk_config.json").read_text())
        on = [k for k, v in c["limits"].items() if v["enabled"]]
        self.check("开关清单", "推荐配置里 13 条各是什么", "写着拦的 11 条、只报警的 2 条；confirmed=false，现在一条都没生效", f"拦 {len(on)}，只报警 {[k for k in c['limits'] if k not in on]}，confirmed={c['confirmed']}", len(on) == 11 and c["confirmed"] is False)


for k in [k for k in dir(R.New) if k.startswith("test_")]:
    setattr(Review, k, None)  # 原来的 16 条在 Old 里跑，这里只跑新加的
if __name__ == "__main__":
    unittest.main()
