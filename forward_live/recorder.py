"""【第二版，用户 2026-12-23 同意启用；原稿在 exec_review/forward】六本影子账的当场记录：和机器人同一时刻各自看行情、当场写判断和报价。只读行情，不下单，不碰 daybot.py。
B＝B+（2026-12-23 以前模拟盘跑的规则），C＝A2（目标和现仓差不到满仓四成就不动），D＝A2 但日内直接买卖 QQQ，E＝七成本金跑 A2、其余放短债（自己一套账，不是拿 A2 的收益乘 0.7），F＝QQQ 两份加 SGOV 一份、每月调一次，G＝A2 但每月最后 5 个交易日闲钱从短债换成 IEF、波段等到 15:59 和日内一起调；2026-12-28 起模拟盘机器人跑的就是 G。
比第一版多记：可借状态、购买力、保证金占用、报价年龄、配置指纹、每张影子单的终态、上一行的指纹（改过旧行能查出来）；故障分类另存 日期.events.jsonl。
当时查不到“容易借”就不许新开空，平仓照常。六本都从 START 那天的 10,000 美元起，成交价都用“单子到达时挂着的买一卖一”（只有 IEX 交易所的，比全市场略宽），所以能同日同口径比。
账就是存档：每行都带成交后的现金和持股，断了重开从最后一行接着来；错过的时刻不补，那天算故障日。
python3 recorder.py        跟到收盘
python3 recorder.py sum    按存档归类每一天，写 days.csv、nav.csv、reconcile_paper.csv、accept.json"""
import fcntl
import hashlib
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

START, MONEY, BOOKS, SYM = "2026-12-28", 10_000.0, HERE / "records", ("QQQ", "TQQQ", "QQQM", "SGOV", "IEF")
CAP, SWING = 1.9, 1.5
RULES = {"B": ("TQQQ", 3, 2, 0.0, 1.0), "C": ("TQQQ", 3, 2, 0.4, 1.0), "D": ("QQQ", 1, 1, 0.4, 1.0), "E": ("TQQQ", 3, 2, 0.4, 0.7), "F": None, "G": ("TQQQ", 3, 2, 0.4, 1.0)}  # 日内买什么、几倍、一块钱占几块额度、差多少不动、本金用几成
PARTS = {"QQQ": 2 / 3, "SGOV": 1 / 3}
PAPER = "G"  # 模拟盘跑的是哪一本，收盘后拿它和真实模拟成交逐单对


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
        s, times, marg, _, f = RULES[self.name]
        v = self.nav(px)
        E, a, b = f * v, self.have["QQQM"] * px["QQQM"], max(self.have["SGOV"] * px["SGOV"] + self.have["IEF"] * px["IEF"] - CAP * (1 - f) * v, 0)  # 没用的本金先装短债，装不下的才占额度
        self.full = min(min(E * size, max(CAP * E - a, 0)) / times, max(CAP * E - a - b, 0) / marg) / first

    def intraday(self, way, can_short=True):
        """该调几股（正买负卖）。can_short：当时查到能借。查不到就只平不开空。"""
        s, _, _, thr, _ = RULES[self.name]
        want = round(self.full * way)
        gap = want - self.have[s]
        if not can_short and want < min(self.have[s], 0) and not (thr and want and abs(gap) < thr * self.full - 1e-9):
            return min(self.have[s], 0) - self.have[s]
        return 0 if thr and want and abs(gap) < thr * self.full - 1e-9 else gap

    def rebalance(self, share, nxt, px, ask, bond=False):
        """波段和短债，先卖后买，留够明天日内的额度。bond：今晚闲钱放 IEF，不放 SGOV。"""
        park, out = ("IEF", "SGOV") if bond else ("SGOV", "IEF")
        s, times, marg, _, f = RULES[self.name]
        v = self.nav(px)
        E = f * v
        a, b, now = px["QQQM"], px[park], dict(self.have)
        want = {"QQQM": int(E * min(share, CAP) / a)}
        if abs(want["QQQM"] - now["QQQM"]) * a <= 0.1 * E:
            want["QQQM"] = now["QQQM"]
        sh = want["QQQM"] * a / v
        want[park] = int(v * max(min(0.98 - sh, CAP - sh - f * marg * min(nxt, max(CAP - want["QQQM"] * a / E, 0)) / times), 0) / b)
        if want[park] and abs(want[park] - now[park]) * b <= 0.05 * v:
            want[park] = now[park]
        want[out], old = 0, now[out] * px[out]  # 换品种那天，旧的按还占着额度算，和回测一致
        done = []
        for x in sorted(want, key=lambda x: want[x] - now[x]):
            gap = want[x] - now[x]
            if gap > 0:
                other = max((old or self.have[park] * b) - CAP * (1 - f) * v, 0) if x == "QQQM" else self.have["QQQM"] * a
                room = max(CAP * (E if x == "QQQM" else v) - abs(self.have[s]) * px[s] * marg - other, 0)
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


    def margin(self, px, rule):
        """按券商当时给的要求算初始保证金占净值几成；超过 1 真账户会拒单。rule：{代码: (多, 空)}，小数。"""
        return sum(abs(n) * px[s] * max(rule[s][n < 0], .5) for s, n in self.have.items() if n) / self.nav(px)


# ---------- 现场 ----------
def event(day, kind, text):
    """故障、停牌、半日市、断线、重复启动，各记一行，只追加。"""
    BOOKS.mkdir(parents=True, exist_ok=True)
    with open(BOOKS / f"{day}.events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"日期": day, "时间": datetime.now(bot.NY).isoformat(timespec="seconds"), "类": kind, "说明": str(text)[:300]}, ensure_ascii=False) + "\n")


def broker_says():
    """只读问券商：五只基金能不能借、保证金要求，账户购买力。问不到就写没拿到，不影响记账。"""
    try:
        a = {s: bot.call("GET", f"{bot.BROKER}/assets/{s}") for s in SYM}
        c = bot.call("GET", f"{bot.BROKER}/account")
        return {"可借": {s: {k: a[s].get(k) for k in ("shortable", "easy_to_borrow", "borrow_status", "tradable", "margin_requirement_long", "margin_requirement_short")} for s in SYM}, "机器人账户": {k: c.get(k) for k in ("equity", "buying_power", "initial_margin", "maintenance_margin", "multiplier", "shorting_enabled")}, "查询时间": datetime.now(bot.NY).isoformat(timespec="milliseconds")}
    except Exception as e:
        return {"没拿到": f"{type(e).__name__} {e}"[:200]}


def lendable(said, s):
    x = said.get("可借", {}).get(s)
    return bool(x and x["shortable"] and x["easy_to_borrow"])


def look():
    """五只基金此刻的最近成交价、买一卖一、今天开盘价。"""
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
    return sorted(p for p in BOOKS.glob("20*.jsonl") if "events" not in p.name)


def chain(path):
    """每行都带上一行的指纹。返回最后一行的指纹；中间有哪行被改过、删过，就报错。"""
    last = ""
    for x in (path.read_text(encoding="utf-8").splitlines() if path.exists() else []):
        r = json.loads(x)
        if r.get("上一行指纹", last) != last:
            raise S.Refuse(f"{path.name} 的 {r['版本']} {r['目标时刻']} 对不上上一行，存档被动过")
        last = hashlib.sha256(x.encode()).hexdigest()[:16]
    return last


def restore(today):
    """从存档接着来。返回各本账、上一次记账是哪天、今天已经记过的时刻、每本今天的满仓股数。"""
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
    f = BOOKS / f"{day}.jsonl"
    said = extra.pop("券商说", {"没拿到": "没问"})
    rule = {s: tuple(float(x[f"margin_requirement_{k}"] or 100) / 100 for k in ("long", "short")) for s, x in said.get("可借", {}).items()} or None
    names = [s for s, *_ in done] or ([RULES[book.name][0]] if RULES[book.name] else list(PARTS))
    S.record(f, {
        "版本": book.name, "规则版本": version, "日期": day, "目标时刻": slot, "记录时间": datetime.now(bot.NY).isoformat(timespec="milliseconds"), "数据来源": "15 分钟前用全市场，最近 15 分钟用 IEX",
        "行情时间戳": extra.pop("最后一根分钟线", None), "输入": extra, "判断": way, "判断前持仓": {s: n for s, n in before.items() if n}, "目标持仓": want, "净值": round(book.nav(px), 4),
        "看得到的报价": {s: seen[s] for s in names} if all(seen[s] for s in names) else None, "到达后首个报价": {s: landed[s] for s in names} if all(landed[s] for s in names) else None,
        "成交": [{"代码": s, "股数": n, "价": p} for s, n, p in done], "现金后": book.cash, "持股后": {s: n for s, n in book.have.items() if n}, "价": px, "判断完成": went,
        "配置指纹": CONFIG, "借券和购买力": said, "影子初始保证金占净值": round(book.margin(px, rule), 4) if rule else None, "报价来源": "IEX 一家的买一卖一", "报价年龄秒": {s: age(landed[s]) for s in names},
        "影子单": [{"代码": s, "股数": n, "价": p, "终态": "当场按报价成交（影子，没有发给券商）"} for s, n, p in done] or "这次不用动", "上一行指纹": chain(f)})


CONFIG = hashlib.sha256(json.dumps([START, MONEY, SYM, CAP, SWING, RULES, PARTS, sorted(S.TIMES)], default=str).encode()).hexdigest()[:12]


def age(q):
    """这条报价挂了几秒。"""
    try:
        return round((S.pd.Timestamp(datetime.now(bot.NY)) - S.pd.Timestamp(q["时刻"])).total_seconds(), 3)
    except (TypeError, ValueError):
        return None


def main():
    now = datetime.now(bot.NY)
    day = str(now.date())
    if day < START:
        sys.exit(f"{START} 才开始记")
    BOOKS.mkdir(parents=True, exist_ok=True)
    lock = open(BOOKS / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        event(day, "重复启动", "已经有一个在记，这个退出")
        sys.exit("已经有一个在记")
    cal = {d["date"]: d["close"] for d in bot.call("GET", f"{bot.BROKER}/calendar?start={now.date() - timedelta(days=40)}&end={now.date() + timedelta(days=31)}")}
    if cal.get(day) != "16:00":
        if cal.get(day):
            event(day, "半日市", f"{cal[day]} 收市，规则本来就不做")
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
    share, nxt, bond = None, None, bot.bond_night(day, cal)
    for m in sorted([*range(29, 385, 5), 380, 388]):
        at = open_ + timedelta(minutes=m + 1, seconds=3)
        slot = f"{at:%H:%M}"
        if (datetime.now(bot.NY) - at).total_seconds() > 45:
            if not any(r["目标时刻"] == slot for r in S.read(BOOKS / f"{day}.jsonl")):
                event(day, "漏记", f"{slot} 已经过了才启动或轮到，不补")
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
            said = broker_says()
            if halt := [s for s in SYM if said.get("可借", {}).get(s, {}).get("tradable") is False]:
                event(day, "停牌", f"{slot} {halt} 券商标着不能交易")
            went = datetime.now(bot.NY).isoformat(timespec="milliseconds")
            time.sleep(1)  # 单子送到交易所大约要的时间
            _, landed, _ = look()

            def ask(s, side):
                q = landed[s] or seen[s]
                if not q:
                    raise RuntimeError(f"{s} 没有可用报价，这次不成交")
                return q["卖一"] if side > 0 else q["买一"]
            first_time = m == 380 and not any(r["版本"] == "F" and r["目标时刻"] == "15:51" for f in files() if f.name.startswith(day[:7]) for r in S.read(f))
            for v, b in books.items():
                before, cash, done, want = dict(b.have), b.cash, [], None
                extra = {"最后一根分钟线": f"{open_ + timedelta(minutes=max(bars)):%H:%M}", "QQQ": bot.close_at(bars, m), "券商说": said}
                try:
                    if v == "F":
                        if first_time:
                            done = b.monthly(px, ask)
                    elif m == 380:
                        extra |= {"波段倍": share, "明天仓位倍": nxt}
                        done = [] if v == "G" else b.rebalance(share, nxt, px, ask)
                    elif m == 388:
                        done = b.fill(RULES[v][0], -b.have[RULES[v][0]], ask)
                        if share is not None:
                            done += b.rebalance(share, nxt, px, ask, v == "G" and bond)
                    else:
                        if b.full is None:
                            b.size(px, first[RULES[v][0]][0], size)
                        extra |= {"满仓股数": b.full, "仓位倍": size}
                        want = round(b.full * way)
                        done = b.fill(RULES[v][0], b.intraday(way, lendable(said, RULES[v][0])), ask)
                    note(b, day, slot, went, way, want if want is not None else {s: n for s, n in b.have.items() if n}, before, done, px, seen, landed, extra, version)
                except Exception as e:  # 没存进去就当没发生，账退回原样
                    b.cash, b.have = cash, before
                    event(day, "故障", f"{slot} {v} {type(e).__name__} {e}")
                    print(f"{slot} {v} 没记成：{e}", flush=True)
            print(f"{slot} " + "，".join(f"{v} {b.nav(px):,.0f}" for v, b in books.items()), flush=True)
        except Exception as e:
            event(day, "断线" if isinstance(e, OSError) else "故障", f"{slot} {type(e).__name__} {e}")
            print(f"{slot} 这次没记：{type(e).__name__} {e}", flush=True)
    print("记完了", flush=True)


def match(rows, orders):
    """影子账 PAPER 和模拟盘对：同一时刻、同一只、同一方向的股数和价。两本账起点和成交价略有不同，差 1 股或 2% 以内算一致（2026-12-28 开始记以前定的）。orders：第二阶段的 orders_A.csv 那天的行。"""
    out = []
    mine = {}
    for r in rows:
        if r["版本"] == PAPER:
            for x in r["成交"]:
                k = r["目标时刻"], x["代码"], x["股数"] > 0
                mine[k] = (mine.get(k, (0, 0))[0] + abs(x["股数"]), x["价"])
    real = {}
    for o in orders.to_dict("records"):
        k = str(o["信号产生时间"])[:5], o["代码"], o["买卖"] == "buy"
        q0, p0 = real.get(k, (0, 0))
        q = float(o["模拟_成交量"] or 0)
        real[k] = (q0 + q, (p0 * q0 + float(o["模拟_成交价"] or 0) * q) / (q0 + q) if q0 + q else 0)
    for k in sorted(set(mine) | set(real)):
        (a, pa), (b, pb) = mine.get(k, (0, 0)), real.get(k, (0, 0))
        out.append({"目标时刻": k[0], "代码": k[1], "买卖": "买" if k[2] else "卖", "影子股数": a, "模拟盘股数": b, "影子价": pa, "模拟盘价": pb, "差bp（正＝模拟盘更差）": (pb / pa - 1) * (1 if k[2] else -1) * 1e4 if a and b else None, "结论": "一致" if a and b and abs(a - b) <= max(1, .02 * a) else "只有影子" if not b else "只有模拟盘" if not a else "股数不同"})
    return out


def accept(days, pairs, need=20):
    """执行验收。days：judge 的结果；pairs：match 的结果。天数不够、有任何拦路问题，都不写通过；通过也只是执行合格，不是策略有效。"""
    block, n = [], len(days)
    good = sum(d["当场判断完整"] and d["各版本可配对"] and d["模拟成交可核对"] for d in days)
    if n < need:
        block.append(f"只有 {n} 个真实交易日，不够 {need} 天")
    if n and good / n < .95:
        block.append(f"完整的日子 {good}/{n}，不到 95%")
    if pairs and sum(p["结论"] == "一致" for p in pairs) / len(pairs) < .98:
        block.append(f"影子和模拟盘一致的单 {sum(p['结论'] == '一致' for p in pairs)}/{len(pairs)}，不到 98%")
    if n and not pairs:
        block.append("没有一张模拟盘的单可以对")
    return {"天数": n, "要求": need, "完整的天数": good, "拦路问题": block, "结论": "还不能判" if n < need else "没过" if block else "执行合格（不代表策略赚钱，还要人看）"}


def summary():
    """收盘后归类。券商订单和对账拿第二阶段那份记录，没有就按“没拿到”算故障，不会算通过。"""
    import pandas as pd
    P2 = ROOT / "strategy_research_phase2/Forward_Testing/records"
    orders, rec = pd.read_csv(P2 / "orders_A.csv"), pd.read_csv(P2 / "reconcile.csv")
    days = sorted(d for d in pd.read_csv(P2 / "days.csv").日期 if d >= START)
    word = {"filled": "全部成交", "canceled": "已撤", "rejected": "被拒", "expired": "过期"}
    out, nav, pairs = [], [], []
    for d in days:
        chain(BOOKS / f"{d}.jsonl")
        rows, o, h = S.read(BOOKS / f"{d}.jsonl"), orders[orders.日期 == d], rec[(rec.日期 == d) & (rec.项目 == "实际持仓")]
        ev = [f"{e['类']}：{e['说明']}" for e in S.read(BOOKS / f"{d}.events.jsonl")]
        a, b = (h.iloc[0].A, h.iloc[0].参照) if len(h) else (None, None)
        out.append(S.judge(d, rows, [{"状态": word.get(k, "不明")} for k in o.模拟_状态], a, b, faults=[e for e in ev if not e.startswith("重复启动")], replay=True, versions=tuple(RULES), money=dict.fromkeys(RULES, MONEY)) | {"事件": "；".join(ev)})
        pairs += [{"日期": d} | p for p in match(rows, o)]
        nav.append({"日期": d} | {v: next((r["净值"] for r in reversed(rows) if r["版本"] == v), None) for v in RULES})
    if not out:
        return print("还没有要归类的日子")
    pd.DataFrame(out).to_csv(HERE / "days.csv", index=False)
    pd.DataFrame(nav).to_csv(HERE / "nav.csv", index=False)
    pd.DataFrame(pairs).to_csv(HERE / "reconcile_paper.csv", index=False)
    (HERE / "accept.json").write_text(json.dumps({str(k): accept(out, pairs, k) for k in (20, 60)}, ensure_ascii=False, indent=1))
    print(json.dumps(S.count(out), ensure_ascii=False))
    print("最近一天：", nav[-1], out[-1]["原因"] or "没有异常")
    print(f"{PAPER} 影子和模拟盘：", pd.Series([p["结论"] for p in pairs if p["日期"] == days[-1]]).value_counts().to_dict())


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["sum"] else main()
