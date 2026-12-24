"""四本影子账的当场记录：和机器人同一时刻各自看行情、当场写判断和报价。只读行情，不下单，不碰 daybot.py。
B＝现在跑的规则，C＝A2（目标和现仓差不到满仓四成就不动），D＝A2 但日内直接买卖 QQQ，F＝QQQ 两份加 SGOV 一份、每月调一次。
四本都从 START 那天的 10,000 美元起，成交价都用“单子到达时挂着的买一卖一”（只有 IEX 交易所的，比全市场略宽），所以能同日同口径比。
账就是存档：每行都带成交后的现金和持股，断了重开从最后一行接着来；错过的时刻不补，那天算故障日。
python3 recorder.py        跟到收盘
python3 recorder.py sum    按存档归类每一天，写 days.csv 和 nav.csv"""
import fcntl
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "phase3_review")]
import daybot as bot  # noqa  只借它的看盘和判断函数
import forward_status as S  # noqa

START, MONEY, BOOKS, SYM = "2026-12-28", 10_000.0, HERE / "records", ("QQQ", "TQQQ", "QQQM", "SGOV")
CAP, SWING = 1.9, 1.5
RULES = {"B": ("TQQQ", 3, 2, 0.0), "C": ("TQQQ", 3, 2, 0.4), "D": ("QQQ", 1, 1, 0.4), "F": None}  # 日内买什么、几倍、一块钱占几块额度、差多少不动
PARTS = {"QQQ": 2 / 3, "SGOV": 1 / 3}


class Book:
    """一本账。算法和 strategy_research_phase2/scripts/ev.py 的 walk() 一样，test_recorder.py 拿历史逐单对过。"""
    def __init__(self, name, cash=MONEY, have=None):
        self.name, self.cash, self.have, self.full = name, cash, dict.fromkeys(SYM, 0) | (have or {}), None

    def nav(self, px):
        return self.cash + sum(n * px[s] for s, n in self.have.items() if n)

    def fill(self, s, n, ask):
        """ask(代码, 方向) 给成交价。"""
        if not n:
            return []
        p = ask(s, 1 if n > 0 else -1)
        self.cash -= n * p + max(-n, 0) * p * bot.SELL_FEE
        self.have[s] += n
        return [(s, n, p)]

    def night(self, days, pays):
        """过了 days 天：欠款付利息，除息日前拿着的收分红。pays：{代码: 每股分红}。"""
        self.cash += min(self.cash, 0) * bot.LOAN / 360 * days
        self.cash += sum(self.have[s] * r for s, r in pays.items())
        self.full = None

    def size(self, px, first, size):
        """今天日内满仓几股，一天只定一次。first：日内那只基金今天的开盘价。"""
        s, times, marg, _ = RULES[self.name]
        v, a, b = self.nav(px), self.have["QQQM"] * px["QQQM"], self.have["SGOV"] * px["SGOV"]
        self.full = min(min(v * size, max(CAP * v - a, 0)) / times, max(CAP * v - a - b, 0) / marg) / first

    def intraday(self, way):
        """该调几股（正买负卖）。"""
        s, _, _, thr = RULES[self.name]
        want = round(self.full * way)
        gap = want - self.have[s]
        return 0 if thr and want and abs(gap) < thr * self.full - 1e-9 else gap

    def rebalance(self, share, nxt, px, ask):
        """波段和短债，先卖后买，留够明天日内的额度。"""
        s, times, marg, _ = RULES[self.name]
        E = self.nav(px)
        a, b, now = px["QQQM"], px["SGOV"], dict(self.have)
        want = {"QQQM": int(E * min(share, CAP) / a)}
        if abs(want["QQQM"] - now["QQQM"]) * a <= 0.1 * E:
            want["QQQM"] = now["QQQM"]
        sh = want["QQQM"] * a / E
        want["SGOV"] = int(E * max(min(0.98 - sh, CAP - sh - marg * min(nxt, max(CAP - sh, 0)) / times), 0) / b)
        if want["SGOV"] and abs(want["SGOV"] - now["SGOV"]) * b <= 0.05 * E:
            want["SGOV"] = now["SGOV"]
        done = []
        for x in sorted(want, key=lambda x: want[x] - now[x]):
            gap = want[x] - now[x]
            if gap > 0:
                other = "SGOV" if x == "QQQM" else "QQQM"
                room = max(CAP * E - abs(self.have[s]) * px[s] * marg - self.have[other] * px[other], 0)
                gap = min(gap, max(int(room / px[x]) - now[x], 0))
            done += self.fill(x, gap, ask)
        return done

    def monthly(self, px, ask):
        E, now, done = self.nav(px), dict(self.have), []
        want = {s: round(E * k / px[s]) for s, k in PARTS.items()}
        for s in sorted(want, key=lambda s: want[s] - now[s]):
            n = want[s] - now[s]
            done += self.fill(s, min(n, int(self.cash / ask(s, 1))) if n > 0 else n, ask)
        return done


# ---------- 现场 ----------
def look():
    """四只基金此刻的最近成交价、买一卖一、今天开盘价。"""
    x = bot.call("GET", f"{bot.DATA.removesuffix('bars')}snapshots?{urlencode({'symbols': ','.join(SYM), 'feed': 'iex'})}")
    q = {s: x[s]["latestQuote"] for s in SYM}
    quote = {s: {"买一": v["bp"], "卖一": v["ap"], "时刻": v["t"]} if 0 < v["bp"] <= v["ap"] < v["bp"] * 1.004 else None for s, v in q.items()}
    return {s: x[s]["latestTrade"]["p"] for s in SYM}, quote, {s: (x[s]["dailyBar"]["o"], x[s]["dailyBar"]["t"]) for s in SYM}


def pays(day):
    q = {"symbols": ",".join(SYM), "types": "cash_dividend,forward_split,reverse_split", "start": day, "end": day, "limit": 1000}
    x = bot.call("GET", f"{bot.PAYOUT}?{urlencode(q)}")["corporate_actions"]
    # shortcut: 遇到拆股直接停下，要人工换算股数再接着记
    if any(v for k, v in x.items() if k != "cash_dividends"):
        raise SystemExit(f"今天有拆股，影子账要先人工处理：{x}")
    return {d["symbol"]: d["rate"] for d in {(d["symbol"], d["rate"]): d for d in x.get("cash_dividends", [])}.values()}


def files():
    return sorted(BOOKS.glob("20*.jsonl"))


def restore(today):
    """从存档接着来。返回四本账、上一次记账是哪天、今天已经记过的时刻、每本今天的满仓股数。"""
    books, last, full = {v: Book(v) for v in RULES}, None, {}
    for f in files():
        for r in S.read(f):
            b = books[r["版本"]]
            b.cash, b.have = r["现金后"], dict.fromkeys(SYM, 0) | r["持股后"]
            last = r["日期"]
            if last == today:
                b.full = r["输入"].get("满仓股数")
    return books, last


def note(book, day, slot, went, way, want, before, done, px, seen, landed, extra, version):
    names = [s for s, *_ in done] or ([RULES[book.name][0]] if RULES[book.name] else list(PARTS))
    S.record(BOOKS / f"{day}.jsonl", {
        "版本": book.name, "规则版本": version, "日期": day, "目标时刻": slot, "记录时间": datetime.now(bot.NY).isoformat(timespec="milliseconds"), "数据来源": "15 分钟前用全市场，最近 15 分钟用 IEX",
        "行情时间戳": extra.pop("最后一根分钟线", None), "输入": extra, "判断": way, "判断前持仓": {s: n for s, n in before.items() if n}, "目标持仓": want, "净值": round(book.nav(px), 4),
        "看得到的报价": {s: seen[s] for s in names} if all(seen[s] for s in names) else None, "到达后首个报价": {s: landed[s] for s in names} if all(landed[s] for s in names) else None,
        "成交": [{"代码": s, "股数": n, "价": p} for s, n, p in done], "现金后": book.cash, "持股后": {s: n for s, n in book.have.items() if n}, "价": px, "判断完成": went})


def main():
    now = datetime.now(bot.NY)
    day = str(now.date())
    if day < START:
        sys.exit(f"{START} 才开始记")
    BOOKS.mkdir(parents=True, exist_ok=True)
    lock = open(BOOKS / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 已经有一个在记就直接报错退出
    cal = {d["date"]: d["close"] for d in bot.call("GET", f"{bot.BROKER}/calendar?start={now.date() - timedelta(days=40)}&end={now.date()}")}
    if cal.get(day) != "16:00":
        sys.exit("今天不开市或提前收市，不记")
    open_ = now.replace(hour=9, minute=30, second=0, microsecond=0)
    history = bot.bars(open_ - timedelta(days=40), open_ - timedelta(hours=9), "sip")
    past = [history[k] for k in sorted(history) if cal.get(str(k)) == "16:00" and len(history[k]) > 380]
    size, version = bot.leverage(past), S.rule_version(__file__, bot.__file__)
    old = bot.closes(now)
    books, last = restore(day)
    if last and last < day:
        gone = (now.date() - datetime.fromisoformat(last).date()).days
        paid = pays(day)
        for b in books.values():
            b.night(gone, paid)
    print(f"{now:%m-%d %H:%M} 开始记，仓位 {size:.2f} 倍，规则版本 {version}", flush=True)
    share = nxt = None
    for m in sorted([*range(29, 385, 5), 380, 388]):
        at = open_ + timedelta(minutes=m + 1, seconds=3)
        slot = f"{at:%H:%M}"
        if (datetime.now(bot.NY) - at).total_seconds() > 45:
            continue
        time.sleep(max((at - datetime.now(bot.NY)).total_seconds(), 0))
        try:
            bars = bot.today_bars(open_, datetime.now(bot.NY))
            if 0 not in bars or max(bars) < m - 5:
                raise RuntimeError(f"行情只到第 {max(bars, default=None)} 分钟")
            px, seen, first = look()
            stale = [s for s in SYM if first[s][1][:10] != day]
            if stale and m < 380:
                raise RuntimeError(f"{stale} 今天还没有开盘价")
            way = bot.target(bars, past, m) if m not in (380, 388) else None
            if m == 380:
                nxt, share = bot.leverage([*past, bars]), bot.vote(old + [bot.close_at(bars, m)]) * SWING
            elif m == 388 and share is None:  # 15:51 那次断了，15:59 照样先平日内，波段今天不动
                print("15:51 没赶上，波段今天不动", flush=True)
            went = datetime.now(bot.NY).isoformat(timespec="milliseconds")
            time.sleep(1)  # 单子送到交易所大约要的时间
            _, landed, _ = look()

            def ask(s, side):
                q = landed[s] or seen[s]
                if not q:
                    raise RuntimeError(f"{s} 没有可用报价，这次不成交")
                return q["卖一"] if side > 0 else q["买一"]
            first_time = m == 380 and not any(r["版本"] == "F" and r["目标时刻"] == "15:51" for f in BOOKS.glob(f"{day[:7]}-*.jsonl") for r in S.read(f))
            for v, b in books.items():
                before, cash, done, want = dict(b.have), b.cash, [], None
                extra = {"最后一根分钟线": f"{open_ + timedelta(minutes=max(bars)):%H:%M}", "QQQ": bot.close_at(bars, m)}
                try:
                    if v == "F":
                        if first_time:
                            done = b.monthly(px, ask)
                    elif m == 380:
                        extra |= {"波段倍": share, "明天仓位倍": nxt}
                        done = b.rebalance(share, nxt, px, ask)
                    elif m == 388:
                        done = b.fill(RULES[v][0], -b.have[RULES[v][0]], ask)
                        if share is not None:
                            done += b.rebalance(share, nxt, px, ask)
                    else:
                        if b.full is None:
                            b.size(px, first[RULES[v][0]][0], size)
                        extra |= {"满仓股数": b.full, "仓位倍": size}
                        want = round(b.full * way)
                        done = b.fill(RULES[v][0], b.intraday(way), ask)
                    note(b, day, slot, went, way, want if want is not None else {s: n for s, n in b.have.items() if n}, before, done, px, seen, landed, extra, version)
                except Exception as e:  # 没存进去就当没发生，账退回原样
                    b.cash, b.have = cash, before
                    print(f"{slot} {v} 没记成：{e}", flush=True)
            print(f"{slot} " + "，".join(f"{v} {b.nav(px):,.0f}" for v, b in books.items()), flush=True)
        except Exception as e:
            print(f"{slot} 这次没记：{type(e).__name__} {e}", flush=True)
    print("记完了", flush=True)


def summary():
    """收盘后归类。券商订单和对账拿第二阶段那份记录，没有就按“没拿到”算故障，不会算通过。"""
    import pandas as pd
    P2, P3 = ROOT / "strategy_research_phase2/Forward_Testing/records", ROOT / "strategy_research_phase3/Forward_Testing/records"
    orders, rec = pd.read_csv(P2 / "orders_A.csv"), pd.read_csv(P2 / "reconcile.csv")
    days = sorted(d for d in pd.read_csv(P2 / "days.csv").日期 if d >= START)
    word = {"filled": "全部成交", "canceled": "已撤", "rejected": "被拒", "expired": "过期"}
    out, nav = [], []
    for d in days:
        rows, o, h = S.read(BOOKS / f"{d}.jsonl"), orders[orders.日期 == d], rec[(rec.日期 == d) & (rec.项目 == "实际持仓")]
        a, b = (h.iloc[0].A, h.iloc[0].参照) if len(h) else (None, None)
        out.append(S.judge(d, rows, [{"状态": word.get(k, "不明")} for k in o.模拟_状态], a, b, replay=True, versions=tuple(RULES), money=dict.fromkeys(RULES, MONEY)))
        nav.append({"日期": d} | {v: next((r["净值"] for r in reversed(rows) if r["版本"] == v), None) for v in RULES})
    if not out:
        return print("还没有要归类的日子")
    pd.DataFrame(out).to_csv(HERE / "days.csv", index=False)
    pd.DataFrame(nav).to_csv(HERE / "nav.csv", index=False)
    print(json.dumps(S.count(out), ensure_ascii=False))
    print("最近一天：", nav[-1], out[-1]["原因"] or "没有异常")
    live = pd.read_csv(P3 / "signals_live.csv").query("类别 == '日内判断' and 日期 == @days[-1]")  # 机器人自己日志里的判断，和 B 影子对一遍
    mine = {r["目标时刻"]: round(r["判断"], 2) for r in rows if r["版本"] == "B" and r["判断"] is not None}
    both = [(t, w) for t, w in zip(live.原文.str[:5], live.实时_目标) if t in mine]
    print(f"和机器人自己的判断对照 {len(both)} 次，不同 {sum(abs(mine[t] - w) > .006 for t, w in both)} 次")


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["sum"] else main()
