"""独立逐分钟回放 B+。只照 Engine_Spec.md 和 frozen_strategy/daybot_v2.py 写，不引用引擎代码。
python3 independent_replay.py          跑一遍，写 s1_replay_daily.csv、s1_replay_orders.csv
python3 independent_replay.py compare  再和引擎 ev.py 逐单比对，写 s1_replay_compare.json（约 40 秒）"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
US, LONG, OUT = ROOT / "cache/us", ROOT / "cache/long", ROOT / "strategy_research_phase2/Raw_Results"
BEGIN, END, START = pd.Timestamp("2016-02-01"), pd.Timestamp("2026-12-22"), 10_000.0
LOOK, RISK, CAP, TIMES, SWING_CAP, MOST = 14, 0.02, 2.0, 3, 1.5, 2 * 0.95
LOAN, SLIP, SELL_FEE = 0.0675, 1e-4, 3e-5
T, Q, S = "TQQQ", "QQQM", "SGOV"
JUDGE = set(range(29, 385, 5))
HALF = set(pd.DatetimeIndex((ROOT / "strategy_validation/scripts/engine.py").read_text().split('HALF_DAYS = pd.DatetimeIndex("')[1].split('"')[0].split()))


# ---------- 读原始数据 ----------
def minutes(name):
    """{日期: 390×5 的开高低收量，没成交的分钟是 nan}。半天市只留 13:00 以前。"""
    d = pd.read_pickle(US / f"{name}.pkl")
    m = (d.index.hour * 60 + d.index.minute - 570).to_numpy()
    day = d.index.tz_localize(None).normalize()
    ok = (m >= 0) & (m < np.where(day.isin(list(HALF)), 210, 390))
    v, m, day, out = d[list("ohlcv")].to_numpy(float)[ok], m[ok], day[ok], {}
    cut = np.r_[0, np.flatnonzero(np.diff(day.asi8)) + 1, len(day)]
    for a, b in zip(cut, cut[1:]):
        x = np.full((390, 5), np.nan)
        x[m[a:b]] = v[a:b]
        out[day[a]] = x
    return out


def official(name):
    return pd.read_pickle(US / f"rawday_{name}.pkl")["c"].to_dict()


ACTIONS = json.loads((US / "phase2_actions.json").read_text())


def dividends(name):
    return [(pd.Timestamp(a["ex_date"]), a["rate"]) for a in ACTIONS["cash_dividend"] if a["symbol"] == name]


def split_factor(name, day):
    """当日真实价 = 复权价 × 以后所有拆股倍数之积。"""
    f = 1.0
    for a in ACTIONS["forward_split"] + ACTIONS["reverse_split"]:
        if a["symbol"] == name and pd.Timestamp(a["ex_date"]) > day:
            f *= a["new_rate"] / a["old_rate"]
    return f


def scaled(day_bars, f):
    return day_bars * [f, f, f, f, 1] if f != 1 else day_bars


def splice(new, first, old_min, old_close, old_div, adjust):
    """first 以前用旧代理 × k；adjust(日期) 是旧代理自己的拆股还原倍数。返回分钟线、官方收盘、分红。"""
    m, c = minutes(f"rawmin_{new}"), official(new)
    k = c[first] / (old_close[first] * adjust(first))
    mm = {d: scaled(x, k * adjust(d)) for d, x in old_min.items() if d < first} | {d: x for d, x in m.items() if d >= first}
    cc = {d: x * k * adjust(d) for d, x in old_close.items() if d < first} | {d: x for d, x in c.items() if d >= first}
    dv = [(d, r * k * adjust(d)) for d, r in old_div if d < first] + [(d, r) for d, r in dividends(new) if d >= first]
    return mm, cc, dv


def load():
    qqq = minutes("QQQ")
    raw = pd.read_csv(US / "raw_QQQ.csv", parse_dates=["t"]).set_index("t")["c"].to_dict()
    px, close, div = {T: {d: scaled(x, split_factor(T, d)) for d, x in minutes("TQQQ").items()}}, {}, {}
    px[Q], close[Q], div[Q] = splice(Q, pd.Timestamp("2020-10-14"), qqq, raw, dividends("QQQ"), lambda d: 1.0)
    # BIL 2 并 1 之前的价和分红先乘 2
    px[S], close[S], div[S] = splice(S, pd.Timestamp("2020-05-29"), minutes("rawmin_BIL"), official("BIL"), dividends("BIL"), lambda d: 1 / split_factor("BIL", d))
    return qqq, raw, px, close, div


# ---------- 信号（逐句照机器人） ----------
def leverage(last):
    return min(RISK / statistics.stdev(b / a - 1 for a, b in zip(last, last[1:])), CAP)


def vote(c):
    fast = slow = c[0]
    up = down = 0.0
    dip = drop = False
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        fast += (c[i] - fast) * 2 / 13
        slow += (c[i] - slow) * 2 / 27
        up, down = (up + max(d, 0)) / 2, (down + max(-d, 0)) / 2
        if i < 5:
            continue
        dip = 100 * up < 10 * (up + down) or (dip and c[i] <= sum(c[i - 4:i + 1]) / 5)
        drop = c[i] < c[i - 1] < c[i - 2] < c[i - 3] or (drop and d <= 0)
    return sum(map(int, (dip, drop, fast > slow, c[-1] > sum(c[-50:]) / 50))) / 4  # 先转 int：numpy 的真假值相加等于“或”，第一版错在这里


class Day:
    """当天 QQQ，一分钟一分钟喂进来，只记已经看到的。"""

    def __init__(self):
        self.close, self.seen, self.pv, self.vol, self.last_bar, self.open = [], 0, 0.0, 0.0, -1, None

    def feed(self, m, bar):
        o, h, l, c, v = bar
        if c == c:
            if self.open is None:
                self.open = o
            self.pv += (h + l + c) / 3 * v
            self.vol += v
            self.last_bar = m
            self.seen += 1
        self.close.append(c if c == c else self.close[-1])

    def decide(self, past, m):
        now, first, before = self.close[m], self.open, past[-1].close[389]
        noise = statistics.fmean(abs(d.close[m] / d.open - 1) for d in past[-LOOK:])
        vwap = self.pv / self.vol
        if now > max(max(first, before) * (1 + noise), vwap):
            return 1
        return -1 if now < min(min(first, before) * (1 - noise), vwap) else 0


# ---------- 账户 ----------
class Book:
    def __init__(self):
        self.cash, self.have, self.last, self.queue, self.log = START, {T: 0, Q: 0, S: 0}, {}, [], []
        self.stat = {"no_later_bar": 0, "stale_skip": 0, "waited": 0}

    def new_day(self):
        self.gain, self.slip, self.fee = {T: 0.0, Q: 0.0, S: 0.0}, 0.0, 0.0

    def held(self, s):
        """连同已下未成的单，等于机器人 settle 之后看到的持仓。"""
        return self.have[s] + sum(q for x, q, _ in self.queue if x == s)

    def worth(self, s):
        n = self.held(s)
        return abs(n) * self.last[s] if n else 0.0

    def equity(self):
        return self.cash + sum(n * self.last[s] for s, n in self.have.items() if n)

    def order(self, s, q, m):
        if q:
            self.queue.append((s, q, m))

    def fill(self, day, m, s, q, price):
        amount = abs(q) * price
        slip, fee = amount * SLIP, amount * SELL_FEE if q < 0 else 0.0
        self.cash += -q * price - slip - fee
        self.gain[s] -= q * price
        self.have[s] += q
        self.slip += slip
        self.fee += fee
        self.log.append((day.date(), m, s, q, price, slip, fee, self.cash))

    def room(self, money, s):
        used = sum(self.worth(x) * (2 if x == T else 1) for x in (T, Q, S) if x != s)
        return max(MOST * money - used, 0) / (2 if s == T else 1)

    def rebalance(self, share, size, money, m):
        price, now = {s: self.last[s] for s in (Q, S)}, {s: self.held(s) for s in (Q, S)}
        want = {Q: int(money * min(share, MOST) / price[Q])}
        if abs(want[Q] - now[Q]) * price[Q] <= 0.1 * money:
            want[Q] = now[Q]
        share = want[Q] * price[Q] / money
        spare = max(min(0.98 - share, MOST - share - 2 * min(size, max(MOST - share, 0)) / TIMES), 0)
        want[S] = int(money * spare / price[S])
        if want[S] and abs(want[S] - now[S]) * price[S] <= 0.05 * money:
            want[S] = now[S]
        for s in sorted(want, key=lambda s: want[s] - now[s]):
            gap = want[s] - now[s]
            if gap > 0:
                gap = min(gap, max(int(self.room(money, s) / price[s]) - now[s], 0))
            self.order(s, gap, m)


def replay(like=()):
    """like：比对用，照引擎的样子改某几处，看差异是不是全由它们来：旧行情也判断、提前成交、389净值、空日用收盘。"""
    qqq, raw, px, close, div = load()
    ndx = pd.read_csv(LONG / "NASDAQ100.csv", parse_dates=["observation_date"]).dropna()
    ndx = ndx[ndx.observation_date < "2016-01-04"]
    k = raw[pd.Timestamp("2016-01-04")] / float(pd.read_csv(LONG / "NASDAQ100.csv", index_col=0).NASDAQ100["2016-01-04"])
    hist = [(d, c * k) for d, c in zip(ndx.observation_date, ndx.NASDAQ100)]  # (日期, 官方收盘)，旧的在前
    past, book, rows, prev, empty = [], Book(), [], None, np.full((390, 5), np.nan)
    net = START
    for day in sorted(qqq):
        half, live = day in HALF, BEGIN <= day <= END
        bars = {s: px[s].get(day, empty) for s in (T, Q, S)}
        interest = paid = 0.0
        if live:
            book.new_day()
            start_value = {s: book.have[s] * close[s][prev] if book.have[s] else 0.0 for s in (Q, S)}
            if prev is not None:
                interest = min(book.cash, 0) * LOAN / 360 * (day - prev).days
                book.cash += interest
                paid = sum(book.have[s] * r for s in (Q, S) for d, r in div[s] if prev < d <= day)
                book.cash += paid
            if not half:
                size = leverage([d.close[389] for d in past[-LOOK - 1:]])
        today, way, full, share = Day(), {}, None, None
        while (day - hist[0][0]).days > 1100:
            hist.pop(0)
        if "空日用收盘" in like and live:
            book.last |= {s: close[s][day] for s in (Q, S) if np.isnan(bars[s][:, 3]).all()}
        for m in range(390):
            if live:  # 1、2：到点的单按这一分钟开盘价成交
                left = []
                for s, q, at in book.queue:
                    price = bars[s][m, 0]
                    if "提前成交" in like and price != price:
                        price = next((x for x in bars[s][m:, 0] if x == x), book.last[s])
                    if price == price:
                        book.fill(day, m, s, q, price)
                        book.stat["waited"] += m > at + 1
                    else:
                        left.append((s, q, at))
                book.queue = left
            for s in (T, Q, S):  # 3：最新价
                if bars[s][m, 3] == bars[s][m, 3]:
                    book.last[s] = bars[s][m, 3]
            today.feed(m, qqq[day][m])
            if not live or half:
                continue
            if m == 388:  # 4：判断下单，下一分钟成交
                equity = book.equity()
                book.order(T, -book.held(T), m)
                if "389净值" in like:  # 净值里 TQQQ 按第 389 分钟开盘真实平仓价算，并扣掉平仓成本
                    n, o = book.have[T], bars[T][389, 0]
                    o = o if o == o else book.last[T]
                    equity += n * (o - book.last[T]) - abs(n) * o * (SLIP + SELL_FEE * (n > 0))
                if share is not None:
                    book.rebalance(share, size_next, equity, m)
                continue
            if m not in JUDGE and m != 380:
                continue
            if m in JUDGE:
                way[m] = today.decide(past, m)  # 六份平均每次重算，行情旧的那次以后也能补上
            if today.last_bar < m - 5 and "旧行情也判断" not in like:
                book.stat["stale_skip"] += 1
                continue
            if m == 380:
                size_next = leverage([d.close[389] for d in past[-LOOK:]] + [today.close[380]])
                share = vote([c for _, c in hist] + [today.close[380]]) * SWING_CAP
                book.rebalance(share, size_next, book.equity(), m)
                continue
            if full is None:
                money = book.equity()
                risk = min(money * size, max(MOST * money - book.worth(Q), 0)) / TIMES
                full = min(risk, book.room(money, T)) / bars[T][0, 0]
            want, now = round(full * sum(way.get(i, 0) for i in range(m, m - 30, -5)) / 6), book.held(T)
            if now * want < 0:  # 多空先过零，两张单
                book.order(T, -now, m)
                now = 0
            book.order(T, want - now, m)
        if live:
            for s, q, at in book.queue:  # 之后再没有成交的分钟：按最近价成交（规则书没写）
                book.fill(day, 389, s, q, book.last[s])
                book.stat["no_later_bar"] += 1
            book.queue = []
            assert book.have[T] == 0
            end = {s: book.have[s] * close[s][day] for s in (Q, S)}
            gain = {T: book.gain[T]} | {s: book.gain[s] + end[s] - start_value[s] for s in (Q, S)}
            new = book.cash + sum(end.values())
            assert abs(new - net - sum(gain.values()) - interest - paid + book.slip + book.fee) < 1e-6
            net, prev = new, day
            rows.append((day.date(), net, gain[T], gain[Q], gain[S], interest, paid, book.slip, book.fee))
        hist.append((day, raw[day]))
        if not half and today.seen > 380:
            past.append(today)
    daily = pd.DataFrame(rows, columns=["日期", "净值", "日内毛利", "波段毛利", "短债毛利", "利息", "分红", "滑点", "规费"])
    orders = pd.DataFrame(book.log, columns=["日期", "分钟", "代码", "股数", "价", "滑点", "规费", "现金后"])
    return daily, orders, book.stat


def summary(daily):
    net = np.r_[START, daily["净值"]]
    r = net[1:] / net[:-1] - 1
    bill = pd.read_csv(LONG / "DGS3MO.csv", parse_dates=["observation_date"]).dropna()
    at = np.searchsorted(bill.observation_date.to_numpy(), pd.to_datetime(daily["日期"]).to_numpy()) - 1  # 严格早于当天的最近一个
    x = r - bill.DGS3MO.to_numpy()[at] / 100 / 252
    return {"年化": float((net[-1] / START) ** (252 / len(r)) - 1), "最大收盘回撤": float((1 - net / np.maximum.accumulate(net)).max()),
            "夏普": float(x.mean() / x.std(ddof=1) * 252 ** 0.5), "期末净值": float(net[-1]), "天数": len(r)}


CAUSES = ("提前成交", "389净值")  # 另两处（旧行情也判断、空日用收盘价）引擎已改成规则书的做法；改前的比对在 s1_replay_compare_before_fix.json


def compare():
    """逐单比对。同一天同一分钟同一代码的单先合并（过零的两张单引擎记成一张）。"""
    sys.path.insert(0, str(ROOT / "strategy_research_phase2/scripts"))
    import ev
    desk = ev.Desk()
    table, flow = desk.run(log=True)
    flow = flow[["日期", "分钟", "代码", "股数", "价"]].copy()
    flow["日期"] = flow["日期"].dt.date
    engine = table.nav.to_numpy()

    def gap(daily, orders):
        a, b = (x.groupby(["日期", "分钟", "代码"])[["股数"]].sum().query("股数 != 0")["股数"] for x in (orders, flow))
        both = pd.concat([a, b], axis=1, keys=["回放", "引擎"]).fillna(0).sort_index()
        bad = both[both["回放"] != both["引擎"]]
        rel = np.abs(daily["净值"].to_numpy() / engine - 1)
        out = {"回放": summary(daily), "回放单数": len(a), "引擎单数": len(b), "对不上的(日,分,代码)": len(bad), "每日净值最大相对差": float(rel.max()), "最大差日": str(daily["日期"][rel.argmax()]),
               "年化差(引擎减回放)": float((engine[-1] / START) ** (252 / len(engine)) - 1 - summary(daily)["年化"])}
        return out | ({"第一处不同": f"{bad.index[0][0]} 第{bad.index[0][1]:.0f}分钟 {bad.index[0][2]}：回放{bad.iloc[0, 0]:+.0f} 引擎{bad.iloc[0, 1]:+.0f}"} if len(bad) else {})

    daily, orders, stat = replay()
    res = {"引擎": {"年化": float((engine[-1] / START) ** (252 / len(engine)) - 1), "最大收盘回撤": float(ev.stats(table.r)["回撤"]), "夏普": float(ev.stats(table.r, desk.rf)["夏普"]), "期末净值": float(engine[-1]), "流水单数": len(flow)},
           "照规则书的回放_对_引擎": gap(daily, orders) | {"回放计数": stat}}
    daily, orders, _ = replay(CAUSES)
    res["回放剩下两处改成引擎的做法_对_引擎"] = gap(daily, orders)
    assert res["回放剩下两处改成引擎的做法_对_引擎"]["对不上的(日,分,代码)"] == 0
    res["两处里只留一处按规则书_对_引擎"] = {c: gap(*replay([x for x in CAUSES if x != c])[:2]) for c in CAUSES}
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["compare"]:
        res = compare()
        (OUT / "s1_replay_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        sys.exit(print(json.dumps(res, ensure_ascii=False, indent=1)))
    daily, orders, stat = replay()
    daily.to_csv(OUT / "s1_replay_daily.csv", index=False)
    orders.to_csv(OUT / "s1_replay_orders.csv", index=False)
    print(json.dumps(summary(daily) | {"订单数": len(orders)} | stat, ensure_ascii=False, indent=1))
