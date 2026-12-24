import unittest

import numpy as np
import pandas as pd

import factors
import fast
import fx
import hourly
import intraday
import minute


def fake(days=1600, drift=0.0):
    rng, index = np.random.default_rng(0), pd.bdate_range("2000-01-03", periods=days)
    price = pd.DataFrame(np.exp(np.cumsum(rng.normal(drift, 0.006, (days, len(fx.PAIRS))), axis=0)), index, list(fx.PAIRS))
    carry = pd.DataFrame(rng.normal(0, 0.02, len(fx.PAIRS)) + np.zeros((days, 1)), index, list(fx.PAIRS))
    macro = pd.DataFrame({k: np.exp(np.cumsum(rng.normal(0, 0.01, days))) * 20 for k in fx.MACRO}, index)
    return price, carry, pd.concat([macro, carry.add_prefix("长端 ")], axis=1)


class Test(unittest.TestCase):
    def test_no_lookahead(self):
        """打乱未来价格，过去的信号和仓位都不能变。"""
        price, carry, macro = fake()
        cut = 1400
        other, unrest = price.copy(), macro.copy()
        for x in (other, unrest):
            x.iloc[cut:] = x.iloc[cut:].sample(frac=1, random_state=1).to_numpy() * 1.3
        a, b = factors.library(price, carry, macro), factors.library(other, carry, unrest)
        for name, (_, signal, hold) in a.items():
            pd.testing.assert_frame_equal(signal.iloc[:cut], b[name][1].iloc[:cut], obj=name)
            pd.testing.assert_frame_equal(fx.backtest(signal, price, carry, hold)[1].iloc[:cut],
                                          fx.backtest(b[name][1], other, carry, hold)[1].iloc[:cut], obj=name)

    def test_accounting(self):
        """手算一笔：做多 1 倍欧元，涨 1%，过夜 1 天，利差 3.65%。"""
        index = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        price = pd.DataFrame({"EUR": [1.0, 1.01, 1.01]}, index)
        carry = pd.DataFrame({"EUR": [0.0365] * 3}, index)
        x = fx.net(pd.DataFrame({"EUR": [1.0, 0.0, 0.0]}, index), price.pct_change(), carry)
        fee = fx.PAIRS["EUR"][3] / 2e4
        self.assertAlmostEqual(x.iloc[1], 0.01 + 0.0365 / 365 - fx.SWAP_MARKUP / 365 - fee)
        self.assertAlmostEqual(x.iloc[2], -fee)

    def test_perfect_foresight_wins_and_flips(self):
        price, carry, _ = fake()
        future = np.sign(price.shift(-1) - price)
        self.assertGreater(fx.stats(fx.backtest(future, price, carry, costs=0)[0])["夏普"], 10)
        self.assertLess(fx.stats(fx.backtest(-future, price, carry, costs=0)[0])["夏普"], -10)

    def test_intraday_no_lookahead(self):
        """改掉某个时点之后的行情，之前的日内仓位都不能变。cut 落在交易日中间，能抓到偷看当天的错误。"""
        rng, index = np.random.default_rng(0), pd.date_range("2015-01-01", periods=9000, freq="h", tz="UTC")
        def bars(noise):
            c = pd.Series(np.exp(np.cumsum(noise)), index)
            d = pd.DataFrame({"open": c.shift().fillna(1.0), "close": c, "half": 1e-5})
            d["high"], d["low"] = d[["open", "close"]].max(axis=1) * 1.0005, d[["open", "close"]].min(axis=1) * 0.9995
            ny, ldn = index.tz_convert("America/New_York"), index.tz_convert("Europe/London")
            d["ny"], d["ldn"], d["dow"] = ny.hour, ldn.hour, ny.dayofweek
            d["day"] = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
            return d
        a = rng.normal(0, 0.002, 9000)
        for cut in range(8000, 8024, 3):
            b = a.copy()
            b[cut:] = -3 * b[cut:]
            one, two = bars(a), bars(b)
            for (name, (_, x)), (_, y) in zip(intraday.library(one).items(), intraday.library(two).values()):
                np.testing.assert_allclose(x.to_numpy()[:cut], y.to_numpy()[:cut], err_msg=f"{name} {cut}")

    def test_hourly_accounting(self):
        d = pd.DataFrame({"open": 1.0, "half": 1e-4, "day": pd.date_range("2020-01-01", periods=2000, freq="h").normalize()},
                         pd.date_range("2020-01-01", periods=2000, freq="h", tz="UTC"))
        d["open"] = 1 + 0.001 * (np.arange(2000) % 2)
        pos = pd.Series(0.0, d.index)
        pos.iloc[1500] = 1  # 1501 开盘买，1502 开盘平
        gross, net, held = hourly.trade(d, pos)
        size = held.iloc[1501]
        self.assertAlmostEqual(gross.iloc[1501], size * (d.open.iloc[1502] / d.open.iloc[1501] - 1))
        self.assertAlmostEqual((gross - net).sum(), 2 * size * (1e-4 + hourly.SLIP))

    def test_fast_no_lookahead(self):
        """改掉某时点之后的行情，之前的快线特征和交易成本估计都不能变。"""
        rng, n = np.random.default_rng(0), 6000
        index = pd.date_range("2015-01-01", periods=n, freq="5min", tz="UTC")
        moves = {p: rng.normal(0, 2e-4, n) for p in minute.PAIRS}
        def build(bend):
            out = {}
            for p, a in moves.items():
                a = np.where(np.arange(n) >= 5001, bend * a, a)
                m = pd.Series(np.exp(np.cumsum(a)), index)
                o = m.shift().fillna(1.0)
                out[p] = pd.DataFrame({"mid": m, "hi": m * 1.0001, "lo": m * 0.9999, "bo": o * (1 - 1e-5), "ao": o * (1 + 1e-5)})
            return list(fast.features(out))
        for (name, f, i), (_, g, j) in zip(build(1), build(-3)):
            cut = f.index < index[5001]
            np.testing.assert_allclose(f[cut], g[cut], rtol=1e-3, atol=1e-3, err_msg=name)
            np.testing.assert_allclose(i.v[cut], j.v[cut])

    def test_minute_fills(self):
        """市价买在卖价、卖在买价；挂单要被打穿才成交。"""
        n = 10
        t = np.arange(n)
        bid = np.array([1, 1, 1, 1.01, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02])
        ask = bid + 0.001
        sig = np.zeros(n, np.int64)
        sig[0] = 1
        args = (t, bid, bid, bid, bid, ask, ask, ask, ask, sig, np.full(n, 1e-3))
        (_, net, _), = minute.play(*args, 0, 4, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(net, bid[5] / ask[1] - 1)
        self.assertEqual(len(minute.play(*args, 5, 4, 0.0, 0.0, 0.0)), 0)

    def test_hold_uses_only_the_past(self):
        import hold
        days = pd.date_range("1971-01-01", periods=60, freq="MS")
        self.assertAlmostEqual(hold.bond(pd.Series(0.05, days)).iloc[-1], 0.05 / 12)
        r = pd.DataFrame(np.random.default_rng(0).normal(0.005, 0.03, (60, 3)), days)
        bill, later = pd.Series(0.003, days), r.copy()
        later.iloc[40:] += 0.1  # 改以后的行情，以前的成绩不能变
        a, b = hold.run(r, bill, True), hold.run(later, bill, True)
        pd.testing.assert_series_equal(a[:days[39]], b[:days[39]])
        # 只有一样涨：没超过偏离线不动，超过了下个月初调回三等分，钱数对得上
        one = pd.DataFrame(0.0, pd.bdate_range("2020-01-01", "2020-03-31"), ["a", "b", "c"])
        one.iloc[3, 0] = 0.10
        self.assertEqual(hold.drift(one, 0.05)[2], 0)
        one.iloc[3, 0] = 0.50
        level, have, count = hold.drift(one, 0.05, 300)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(have.iloc[-1, 0] / level.iloc[-1], 1 / 3, 4)
        self.assertAlmostEqual(level.iloc[-1], 350, delta=0.6)

    def test_robot(self):
        import robot
        days = pd.bdate_range("2025-01-01", "2026-12-10")
        d = pd.DataFrame(100.0, days, list(robot.NAMES))
        for n, k in enumerate(("SMH", "XLU", "GDX", "KIE", "ITB")):
            d.loc["2026-03-02":, k] = 150.0 + n
        d.loc["2026-11-02":, "PBJ"] = 900.0  # 最近一个月的暴涨不算
        d.loc["2026-12-01":, "PEJ"] = 900.0  # 没走完的月不算
        want = robot.targets(robot.finished(d, pd.Timestamp("2026-12-11")))
        self.assertAlmostEqual(sum(want.values()), 1)
        self.assertEqual(set(want) - set(robot.FACTOR) - set(robot.SAFE), {"SMH", "XLU", "GDX", "KIE", "ITB"})
        d["GLD"] = np.nan
        self.assertRaises(RuntimeError, robot.targets, robot.finished(d, pd.Timestamp("2026-12-11")))
        have = {"SPY": ("3.5", 2000.0), "IEF": ("20", 2050.0), "GLD": ("10", 3000.0)}
        todo = robot.orders({"IEF": 0.2, "GLD": 0.2, "SMH": 0.06}, have, 10000)
        self.assertEqual(todo, [("GLD", "sell", {"notional": "1000.00"}), ("SPY", "sell", {"qty": "3.5"}), ("SMH", "buy", {"notional": "600.00"})])

    def test_daybot_matches_backtest(self):
        import day
        import daybot
        n, rng = 40, np.random.default_rng(1)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0008, (n, 390)).ravel())).reshape(n, 390)
        d = object.__new__(day.Day)
        d.c, d.o = c, np.r_[100.0, c.ravel()[:-1]].reshape(n, 390)
        d.h, d.l, d.v = np.maximum(d.o, c) * 1.0002, np.minimum(d.o, c) * 0.9998, rng.integers(1, 1000, (n, 390)).astype(float)
        d.before, d.days = np.r_[np.nan, c[:-1, -1]], pd.bdate_range("2026-01-01", periods=n)
        d.vwap = np.cumsum((d.h + d.l + c) / 3 * d.v, 1) / np.cumsum(d.v, 1)
        d.vol = np.ones(n)
        want = day.rules(d)["噪音区突破 30分"]
        past = [{m: (d.o[i, m], d.h[i, m], d.l[i, m], c[i, m], d.v[i, m]) for m in range(390)} for i in range(n)]
        got = np.array([[daybot.decide(past[i], past[:i], m) for m in range(29, 390, 30)] for i in range(20, n)])
        np.testing.assert_array_equal(got, want[20:, 29::30])
        self.assertEqual(daybot.target(past[-1], past[:-1], 44), sum(daybot.decide(past[-1], past[:-1], m) for m in (29, 34, 39, 44)) / 6)
        self.assertEqual(set(np.unique(got)), {-1, 0, 1})

    def test_daybot_vote_matches_chart(self):
        """自动交易的波段仓位和回测（chart.py）逐日一致。"""
        import chart
        import daybot
        c = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0003, 0.013, 900))))
        s = chart.signals(c)
        want = sum(s[k] for k in chart.CHOSEN) / 4
        for i in range(300, 900, 7):
            self.assertEqual(daybot.vote(list(c[:i + 1])), want[i])

    def test_daybot_rebalances(self):
        """波段差不到一成不动；闲钱买短债，给日内留够保证金；先卖后买；总额不超。"""
        import daybot
        sent, now = [], {"QQQM": 100, "SGOV": 0, "IEF": 0, "SPY": 5}

        def call(method, url, body=None):
            if url.endswith("/account"):
                return {"multiplier": "2"}
            if url.endswith("/positions"):
                return [{"symbol": k, "qty": str(v)} for k, v in now.items()]
            if "snapshot" in url:
                return {"latestTrade": {"p": 100.0}}
            sent.append((body["side"], body["symbol"], body["qty"]))
            now[body["symbol"]] += int(body["qty"]) * (1 if body["side"] == "buy" else -1)

        old, daybot.call = daybot.call, call
        try:
            daybot.rebalance(0.25, 1, 41000, False)  # 该 102 股，差 2 股不动；闲钱 0.98-0.244
            self.assertEqual(sent, [("buy", "SGOV", "301")])
            daybot.rebalance(1.5, 1, 40000, False)  # 先卖短债再买波段
            self.assertEqual(sent[1:], [("sell", "SGOV", "301"), ("buy", "QQQM", "500")])
            daybot.rebalance(0, 2, 40000, False)  # 日内满仓 1.9 倍时短债只能放 1.9-2×1.9/3
            self.assertEqual(sent[3:], [("sell", "QQQM", "600"), ("buy", "SGOV", "253")])
            now["TQQQ"] = -120
            self.assertEqual(daybot.room(40000, "QQQM"), 40000 * 1.9 - 25300 - 24000)  # 做空的 TQQQ 一块占两块
            now["TQQQ"] = 0
            daybot.rebalance(1.5, 1, 40000, True)  # 月末换品种那天：短债全卖；波段按旧短债还占着 25,300 算，只能买到 507 股
            self.assertEqual(sent[5:], [("sell", "SGOV", "253"), ("buy", "QQQM", "507")])
            daybot.rebalance(0, 0, 40000, True)  # 波段空了，闲钱进国债
            daybot.rebalance(0, 0, 40000, False)  # 月末那天换回短债
            self.assertEqual(sent[7:], [("sell", "QQQM", "507"), ("buy", "IEF", "392"), ("sell", "IEF", "392"), ("buy", "SGOV", "392")])
        finally:
            daybot.call = old

    def test_daybot_waits_for_forty_percent(self):
        """差不到满仓四成不动；要空仓时照平；月末只看本月还剩几个交易日。"""
        import daybot
        did, old = [], (daybot.held, daybot.move)
        daybot.held, daybot.move = lambda s="TQQQ": 50, did.append
        try:
            for way in (.89, .9, .11, .1, 0, -.1):
                daybot.follow(100.0, way)
        finally:
            daybot.held, daybot.move = old
        self.assertEqual(did, [90, 10, 0, -10])
        cal = ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04"]
        self.assertEqual([d for d in cal if daybot.bond_night(d, cal)], cal[1:6])

    def test_daybot_flips_through_flat(self):
        import daybot
        log, state = [], {"qty": 10}

        def call(method, url, body=None):
            if method == "GET":
                return [{"symbol": "SHY", "qty": "5"}] + ([{"symbol": "TQQQ", "qty": str(state["qty"])}] if state["qty"] else [])
            log.append((body["side"], body["qty"]))
            state["qty"] += int(body["qty"]) * (1 if body["side"] == "buy" else -1)
        old, daybot.call = daybot.call, call
        try:
            daybot.move(10)  # 已经是 10 股，不动
            daybot.move(12)
            daybot.move(-7)
            daybot.move(0)
            daybot.move(0)
        finally:
            daybot.call = old
        self.assertEqual(log, [("buy", "2"), ("sell", "12"), ("sell", "7"), ("buy", "7")])

    def test_daybot_cancels_stuck_orders(self):
        """停牌时单子挂着不成交：每次都先撤掉，复牌后不会买重；别的程序的单不碰。"""
        import daybot
        pending, posts = {"x": "other"}, []

        def call(method, url, body=None):
            if method == "POST":
                posts.append(body["client_order_id"])
                pending[str(len(posts))] = body["client_order_id"]
            elif method == "DELETE":
                pending.pop(url.rsplit("/", 1)[1])
            elif "/orders?" in url:
                return [{"id": k, "client_order_id": v} for k, v in pending.items()]
            return []

        old, nap, daybot.call, daybot.time.sleep = daybot.call, daybot.time.sleep, call, lambda s: None
        try:
            for _ in range(3):
                self.assertRaises(RuntimeError, daybot.move, 6)
        finally:
            daybot.call, daybot.time.sleep = old, nap
        self.assertEqual((len(posts), pending), (3, {"x": "other"}))

    def test_daybot_whole_day_with_failures(self):
        """假时钟、假券商跑完一整天：开盘有昨天漏平的、中途下单失败、收盘平仓先失败两次，最后必须空仓，每次成交后的方向和 decide 一致。"""
        import daybot
        from datetime import datetime, timedelta
        real, n, rng = datetime, 30, np.random.default_rng(4)
        days = [t.date() for t in pd.bdate_range("2026-03-16", periods=n)]
        step = rng.normal(0, 0.0008, (n, 390))
        step[-1, 200:] += 0.0003  # 下午单边涨，收盘前一定有仓位
        c = 100 * np.exp(np.cumsum(step.ravel())).reshape(n, 390)
        o = np.r_[100.0, c.ravel()[:-1]].reshape(n, 390)
        book = {d: {m: (o[i, m], max(o[i, m], c[i, m]), min(o[i, m], c[i, m]), c[i, m], 100.0) for m in range(390)} for i, d in enumerate(days)}
        clock, qty, log, broken = {"t": real(*days[-1].timetuple()[:3], 9, 24, tzinfo=daybot.NY)}, {"TQQQ": 5, "QQQM": 0, "SGOV": 0, "IEF": 0}, [], {"buy": 1, "close": 0}
        orders = []

        class Now(real):
            @classmethod
            def now(cls, tz=None):
                return clock["t"]

        def bars(start, end, feed):
            return {d: {m: b for m, b in x.items() if real(*d.timetuple()[:3], 9, 30, tzinfo=daybot.NY) + timedelta(minutes=m + 1) <= end} for d, x in book.items() if d >= start.date()}

        def send(method, url, body=None):
            if "calendar" in url:
                return [{"date": str(d), "close": "16:00"} for d in days]
            if "/orders?" in url:
                return orders
            if url.endswith("/account"):
                return {"multiplier": "2"}
            if url.endswith("/positions"):
                return [{"symbol": k, "qty": str(v)} for k, v in qty.items() if v]
            if "snapshot" in url:
                return {"latestTrade": {"p": 50.0}, "dailyBar": {"o": 50.0}}
            if "corporate-actions" in url:
                return {"corporate_actions": {}}
            minute = (clock["t"].hour - 9) * 60 + clock["t"].minute - 30
            if body["symbol"] == "TQQQ":
                if minute >= 389 and broken["close"] < 2:
                    broken["close"] += 1
                    raise RuntimeError("断网")
                if minute and broken["buy"]:
                    broken["buy"] -= 1
                    raise RuntimeError("断网")
            qty[body["symbol"]] += int(body["qty"]) * (1 if body["side"] == "buy" else -1)
            orders.append(dict(body, filled_qty=body["qty"], filled_avg_price="50", filled_at=clock["t"].astimezone(daybot.timezone.utc).isoformat()))
            if body["symbol"] == "TQQQ":
                log.append((minute, qty["TQQQ"]))

        fake = {"send": send, "bars": bars, "closes": lambda now: list(c[:-1, -1]) * 3, "datetime": Now}
        old, sleep = {k: getattr(daybot, k) for k in fake}, daybot.time.sleep
        for k, v in fake.items():
            setattr(daybot, k, v)
        daybot.time.sleep = lambda s: clock.update(t=clock["t"] + timedelta(seconds=s))
        try:
            daybot.main(False)
        finally:
            daybot.time.sleep = sleep
            for k, v in old.items():
                setattr(daybot, k, v)
        self.assertEqual(log[0], (0, 0))
        self.assertEqual((qty["TQQQ"], broken), (0, {"buy": 0, "close": 2}))
        have = {"TQQQ": 0, "QQQM": 0, "SGOV": 0, "IEF": 0}
        for o in orders[1:]:  # 两套合计不超过券商给的 2 倍；第一单是平昨天漏的
            have[o["symbol"]] += int(o["qty"]) * (1 if o["side"] == "buy" else -1)
            self.assertLessEqual(sum(map(abs, have.values())) * 50, 10000 * 2)
        past = [book[d] for d in days[:-1]]
        full = min(10000 * daybot.leverage(past), 19000) / 3 / 50
        now, day_log, checked = 0, dict(log[1:]), 0
        for m in range(29, 385, 5):  # 每 5 分钟的仓位都等于六份的平均，差不到四成的不动；先断网一次的那格除外
            want = round(full * daybot.target(book[days[-1]], past, m))
            want = now if want and abs(want - now) < .4 * full else want
            now = day_log.get(m + 1, now)
            checked += now == want
        self.assertGreaterEqual(checked, 71)
        self.assertGreater(len(day_log), 3)

    def test_daybot_ledger(self):
        """自己的账：别人的单不算，借钱过夜扣利息，卖出扣规费。"""
        import daybot
        one = lambda who, symbol, side, qty, price, at: {"client_order_id": who, "symbol": symbol, "side": side, "filled_qty": qty, "filled_avg_price": price, "filled_at": at, "submitted_at": at}
        page = [one("quant-1", "QQQ", "buy", "27", "600", "2026-12-23T15:00:00Z"), one("ea-1", "QQQM", "buy", "50", "300", "2026-12-23T20:51:03.123456Z"),
                one("ea-2", "QQQ", "sell", "10", "600", "2026-12-28T15:00:03Z"), one("ea-3", "QQQ", "buy", "10", "590", "2026-12-28T20:59:03Z"), one("ea-4", "QQQM", "buy", "0", None, None)]

        class Now(daybot.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 12, 29, 12, tzinfo=tz)

        old = daybot.call, daybot.datetime
        daybot.call, daybot.datetime = lambda method, url, body=None: page if "/orders?" in url else {"corporate_actions": {"cash_dividends": [{"ex_date": "2026-12-28", "symbol": "QQQM", "rate": 0.3}, {"ex_date": "2026-12-23", "symbol": "QQQM", "rate": 9}]}} if "corporate" in url else {"latestTrade": {"p": 310.0}}, Now
        try:
            cash, have = daybot.ledger()
            money = daybot.equity()
        finally:
            daybot.call, daybot.datetime = old
        self.assertEqual(have, {"QQQ": 0, "TQQQ": 0, "QQQM": 50, "SGOV": 0, "IEF": 0})
        self.assertAlmostEqual(cash, 10000 - 15000 + 100 - 5000 * 0.0675 / 360 * 5 - 6000 * daybot.SELL_FEE - 4906 * 0.0675 / 360 + 50 * 0.3, 1)  # 除息日当天才买的不算
        self.assertAlmostEqual(money, cash + 15500)


if __name__ == "__main__":
    unittest.main()
