"""新版机器人（daybot_v5.py）的离线测试：假券商、假时钟，不联网、不碰任何账户。python3 -m pytest -q test_daybot_v5.py"""
import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("daybot_v5", HERE / "daybot_v5.py")
real = datetime


def load(tmp, share=False):
    bot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bot)
    home = tmp if share else tmp / str(len(list(tmp.iterdir())))  # 锁文件各用各的，除非专门测锁
    home.mkdir(exist_ok=True)
    bot.KEYS = home / "none.curl"
    return bot


class World:
    """一整天：行情是随机走出来的，券商按 rules 出各种毛病。"""
    def __init__(self, bot, start="09:24", easy=True, reject_short=False, dead_close=(), qty=None, drift=0.0, seed=4, stuck=False, dies=None):
        n, rng = 30, np.random.default_rng(seed)
        self.bot, self.days = bot, [t.date() for t in pd.bdate_range("2026-03-16", periods=n)]
        step = rng.normal(0, .0008, (n, 390)); step[-1] += drift
        c = 100 * np.exp(np.cumsum(step.ravel())).reshape(n, 390); o = np.r_[100.0, c.ravel()[:-1]].reshape(n, 390)
        self.c, self.book = c, {d: {m: (o[i, m], max(o[i, m], c[i, m]), min(o[i, m], c[i, m]), c[i, m], 100.0) for m in range(390)} for i, d in enumerate(self.days)}
        self.t = real(*self.days[-1].timetuple()[:3], *map(int, start.split(":")), tzinfo=bot.NY)
        self.qty = dict.fromkeys(bot.OURS, 0) | (qty or {})
        self.easy, self.reject_short, self.dead_close, self.orders, self.log, self.pending = easy, reject_short, dead_close, [], [], []
        self.stuck, self.dies, self.resting = stuck, dies, {}  # stuck：挂单撤不掉；dies：几点死机；resting：等收盘竞价的单
        self.price = {"TQQQ": 50.0, "SQQQ": 20.0, "QQQM": 200.0, "SGOV": 100.0, "IEF": 95.0, "QQQ": 100.0}
        w = self

        class Now(real):
            @classmethod
            def now(cls, tz=None):
                return w.t
        bot.datetime, bot.send, bot.bars, bot.closes = Now, self.send, self.bars, lambda now: list(c[:-1, -1]) * 3

        def sleep(s):
            if hasattr(bot, "guard") and s > 60 and f"{w.t:%H:%M}" < "15:45":  # 要睡到下一格了：保险单必须和仓位正好对上
                assert w.resting == {k: -w.qty[k] for k in ("TQQQ", "SQQQ") if w.qty[k]} or w.stuck
            w.t += timedelta(seconds=s)
            if w.dies and f"{w.t:%H:%M}" >= w.dies:
                raise KeyboardInterrupt
        bot.time.sleep = sleep

    def bars(self, start, end, feed):
        open_ = lambda d: real(*d.timetuple()[:3], 9, 30, tzinfo=self.bot.NY)
        return {d: {m: b for m, b in x.items() if open_(d) + timedelta(minutes=m + 1) <= end} for d, x in self.book.items() if d >= start.date()}

    def auction(self):
        """16:00 收盘竞价：挂着的保险单成交。"""
        if f"{self.t:%H:%M}" >= "16:00":
            for s in list(self.resting):
                self.qty[s] += self.resting.pop(s)

    def send(self, method, url, body=None):
        self.auction()
        if method == "DELETE":
            if self.stuck: raise RuntimeError("DELETE orders 返回 422：撤不掉")
            return self.pending.pop() if self.pending else self.resting.pop(url.split("/")[-1])
        if method == "GET":
            if "calendar" in url: return [{"date": str(d), "close": "16:00"} for d in self.days]
            if "status=open" in url:
                return [{"id": "9", "client_order_id": p} for p in self.pending] + [{"id": s, "client_order_id": "ea-x", "time_in_force": "cls", "side": "buy" if n > 0 else "sell", "qty": str(abs(n))} for s, n in self.resting.items() if s in url.split("symbols=")[1].split(",")]
            if "/orders?" in url: return self.orders
            if url.endswith("/account"): return {"multiplier": "2"}
            if url.endswith("/positions"): return [{"symbol": k, "qty": str(v)} for k, v in self.qty.items() if v]
            if "/assets/" in url: return {"shortable": True, "easy_to_borrow": self.easy}
            if "snapshot" in url:
                s = url.split("/")[-2]; return {"latestTrade": {"p": self.price[s]}, "dailyBar": {"o": self.price[s]}}
            return {"corporate_actions": {}}
        s, n = body["symbol"], int(body["qty"]) * (1 if body["side"] == "buy" else -1)
        hm = f"{self.t:%H:%M}"
        assert s not in self.resting, "有挂单时券商不许再下"
        if body["time_in_force"] == "cls":
            assert hm < "15:50" and body["type"] == "market" and n == -self.qty[s]; self.resting[s] = n
            return
        if s in ("TQQQ", "SQQQ"):
            if "15:59" <= hm < "16:00" and "15:59" in self.dead_close: raise RuntimeError("断网")
            if self.reject_short and s == "TQQQ" and self.qty[s] + n < 0: raise RuntimeError("POST orders 返回 403：不能做空")
        if hm >= "16:00": assert body["type"] == "limit" and body["extended_hours"] is True
        else: assert body["type"] == "market"
        self.qty[s] += n
        assert s != "SQQQ" or self.qty[s] >= 0, "SQQQ 不许做空"
        assert not (self.qty["TQQQ"] and self.qty["SQQQ"]), "两只不许同时拿"
        self.orders.append(dict(body, filled_qty=body["qty"], filled_avg_price=str(self.price[s]), filled_at=self.t.astimezone(self.bot.timezone.utc).isoformat()))
        self.log.append((hm, s, self.qty[s]))


def day_of(bot, w):
    bot.main(False)
    return w


def shorted(w):
    return min((q for _, s, q in w.log if s == "TQQQ"), default=0)


def test_same_as_v4_when_borrow_is_fine(tmp_path):
    """能借到券、没出故障时，和 v4 下的单一模一样。"""
    a = load(tmp_path)
    wa = day_of(a, World(a, drift=-.0004))
    s4 = importlib.util.spec_from_file_location("daybot_v4", ROOT / "strategy_validation/frozen_strategy/daybot_v4.py"); b = importlib.util.module_from_spec(s4); s4.loader.exec_module(b)
    wb = day_of(b, World(b, drift=-.0004, qty={"SQQQ": 0}))
    assert wa.log == wb.log and shorted(wa) < 0 and len(wa.log) > 4


def test_no_borrow_buys_inverse(tmp_path):
    bot = load(tmp_path); w = day_of(bot, World(bot, easy=False, drift=-.0004))
    assert shorted(w) == 0 and max(q for _, s, q in w.log if s == "SQQQ") > 0
    assert w.qty["TQQQ"] == w.qty["SQQQ"] == 0
    bot2 = load(tmp_path); v = day_of(bot2, World(bot2, drift=-.0004))  # 大小：和做空 TQQQ 花一样多的钱
    x, y = max(q for _, s, q in w.log if s == "SQQQ") * 20, -shorted(v) * 50
    assert abs(x - y) <= 50


def test_rejected_short_switches_at_once(tmp_path):
    bot = load(tmp_path); w = day_of(bot, World(bot, reject_short=True, drift=-.0004))
    v = load(tmp_path); u = day_of(v, World(v, drift=-.0004))
    first = lambda z, s: next(t for t, k, q in z.log if k == s and q)
    assert first(w, "SQQQ") == first(u, "TQQQ") and w.qty["SQQQ"] == 0  # 同一格就换上，不用等 5 分钟


def test_follow_matches_engine_rule(tmp_path):
    """四成门槛：和回测引擎 acct.walk 的写法逐步相同（SQQQ 折成负的份数再比）。"""
    bot = load(tmp_path); w = World(bot); rng = np.random.default_rng(7)
    for _ in range(400):
        full = {"TQQQ": rng.uniform(20, 200), "SQQQ": rng.uniform(50, 500)} if rng.random() < .7 else {"TQQQ": rng.uniform(20, 200)}
        w.qty.update(TQQQ=0, SQQQ=0); q = [0, 0]; inv = len(full) == 2; f = [full["TQQQ"], full.get("SQQQ", full["TQQQ"])]
        for g in rng.integers(-6, 7, 12) / 6:
            bot.follow(full, g)
            h = q[0] / f[0] - abs(q[1]) / f[1]; z = 0 if g >= 0 else 1; x = np.rint(f[z] * abs(g)); t = x / f[z] * (1 if z == 0 else -1)
            if not (x != 0 and abs(t - h) < .4 - 1e-9 / f[z]):
                q = [x if z == 0 else 0, x if z == 1 else 0]
            assert (w.qty["TQQQ"], w.qty["SQQQ"]) == ((q[0], q[1]) if inv else (q[0] - q[1], 0))


@pytest.mark.parametrize("easy", [True, False])
def test_close_fails_then_after_hours(tmp_path, easy):
    """15:59 一直断网：盘后用限价单平掉；波段当天不动。"""
    bot = load(tmp_path); w = day_of(bot, World(bot, easy=easy, drift=-.0004, dead_close=("15:59",)))
    assert w.qty["TQQQ"] == w.qty["SQQQ"] == 0 and w.log[-1][0] >= "16:00"
    assert not any(s == "QQQM" for _, s, _ in w.log)


def test_restart_after_close_still_flattens(tmp_path):
    """中途死机，16:05 才重开：手里漏的日内仓盘后平掉。v4 会放着过夜。"""
    bot = load(tmp_path); w = day_of(bot, World(bot, start="16:05", qty={"TQQQ": 40}))
    assert w.qty["TQQQ"] == 0 and w.log[0][0] == "16:05"


def test_leftover_order_cancelled_and_lock(tmp_path):
    bot = load(tmp_path, True); w = World(bot, start="16:05"); w.pending = ["ea-TQQQ-1"]
    day_of(bot, w); assert not w.pending
    other = load(tmp_path, True); World(other, start="16:05")
    with pytest.raises(SystemExit, match="已经有一个在跑"):
        other.main(False)


def test_split_in_ledger(tmp_path):
    """拿着的 QQQM 一股变两股、SGOV 两股并一股：账本股数跟着变，净值不跳。"""
    bot = load(tmp_path); w = World(bot)
    d = lambda day: f"2026-12-{day}T15:00:00+00:00"
    w.t = real(2026, 12, 31, 12, tzinfo=bot.NY)
    w.orders = [{"client_order_id": "ea-1", "filled_qty": "10", "filled_at": d(23), "symbol": "QQQM", "side": "buy", "filled_avg_price": "200"}, {"client_order_id": "ea-2", "filled_qty": "11", "filled_at": d(23), "symbol": "SGOV", "side": "buy", "filled_avg_price": "100"}]
    keep = w.send
    bot.send = lambda m, u, b=None: {"corporate_actions": {"forward_splits": [{"ex_date": "2026-12-28", "symbol": "QQQM", "new_rate": 2, "old_rate": 1}], "reverse_splits": [{"ex_date": "2026-12-29", "symbol": "SGOV", "new_rate": 1, "old_rate": 2}], "cash_dividends": [{"ex_date": "2026-12-30", "symbol": "QQQM", "rate": .5}]}} if "corporate-actions" in u else keep(m, u, b)
    cash, have = bot.ledger()
    assert have["QQQM"] == 20 and have["SGOV"] == 5 and abs(cash - (10_000 - 2000 - 1100 + 20 * .5)) < 1e-9


@pytest.mark.parametrize("easy", [True, False])
def test_dies_midday_broker_flattens(tmp_path, easy):
    """手里有日内仓时死机，再没人重开：保险单在收盘竞价平掉。v4 会带着杠杆过夜。"""
    full = load(tmp_path); w = day_of(full, World(full, easy=easy, drift=-.0004))
    when = next(t for t, s, q in w.log if s in ("TQQQ", "SQQQ") and q)
    bot = load(tmp_path); w = World(bot, easy=easy, drift=-.0004, dies=f"{int(when[:2])}:{int(when[3:]) + 1:02d}")
    with pytest.raises(KeyboardInterrupt):
        bot.main(False)
    assert w.qty["TQQQ"] or w.qty["SQQQ"]
    w.t = w.t.replace(hour=16, minute=0); w.auction()
    assert w.qty["TQQQ"] == w.qty["SQQQ"] == 0


def test_guard_cannot_be_cancelled(tmp_path):
    """保险单怎么都撤不掉：那就不再动手，等它在收盘竞价平掉，不会平两次。"""
    bot = load(tmp_path); w = day_of(bot, World(bot, drift=-.0004, stuck=True))
    assert w.qty["TQQQ"] == w.qty["SQQQ"] == 0 and not w.resting
    assert sum(s == "TQQQ" for _, s, _ in w.log) == 1 and not any(s == "QQQM" for _, s, _ in w.log)


def test_base_and_day_cap(tmp_path):
    """底仓五成、白天上限 2.4：和回测引擎同一套算式。波段满仓时，上限从 1.9 放到 2.4，日内能多做，但不超过 2 倍账户的额度。"""
    bot = load(tmp_path); w = World(bot, qty={"QQQM": 75})  # 75 股 × 200 ＝ 1.5 倍
    assert abs(bot.full_size(10_000, 2.0)["TQQQ"] * 50 - 10_000 * (1.9 - 1.5) / 3) < 1e-6
    bot.DAY_CAP = 2.4
    assert abs(bot.full_size(10_000, 2.0)["TQQQ"] * 50 - 10_000 * min((2.4 - 1.5) / 3, (1.9 - 1.5) / 2)) < 1e-6
    bot = load(tmp_path); bot.BASE, bot.DAY_CAP = .5, 2.4; w = day_of(bot, World(bot, drift=.0004))
    c = bot.closes(None) + [w.c[-1, 380]]; share = .5 + .5 * bot.vote(c) * 1.5
    assert w.qty["QQQM"] == int(10_000 * share / 200) and w.qty["TQQQ"] == 0
    spent = w.qty["QQQM"] * 200; past = [w.book[d] for d in w.days[:-1]]; size = bot.leverage([*past, w.book[w.days[-1]] | {}])
    room = min(.98 - spent / 1e4, 1.9 - spent / 1e4 - 2 * min(size, 2.4 - spent / 1e4) / 3)
    assert abs((w.qty["SGOV"] * 100 + w.qty["IEF"] * 95) / 1e4 - max(room, 0)) < .02
