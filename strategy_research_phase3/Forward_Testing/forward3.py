"""第三阶段前向层：先原样跑第二阶段的 forward.py（A、B、C 三本旧账），再加四套成本口径、D/E/F 新影子账户、同日起步的配对账、实时信号存档、日周月报。
python3 forward3.py      收盘后（纽约 16:20 以后）跑一次；漏了几天、断网断电，再跑一次就补齐
只读行情和模拟盘的单子，不下单。旧账的文件一个字不改，这里的结果都写在自己的 records/ 和 reports/。"""
import copy
import fcntl
import functools
import glob
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHASE3, ROOT = HERE.parent, HERE.parents[1]
sys.path.insert(0, str(ROOT / "strategy_research_phase2/Forward_Testing"))
import forward as F  # noqa

ev = F.ev


def module(f, name):
    spec = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = module(F.__file__, "forward_store")  # 同一份代码再载入一次，只借它“只补缺行、坏了自动备份”的读写，指到自己的文件夹
G.OUT, G.STORE, REPORTS = HERE / "records", ev.US / "forward3", HERE / "reports"
G.KEYS = {"cost_used": ["日期", "代码", "时段"], "daily": ["日期", "组", "账户", "口径"], "trades": ["日期", "组", "账户", "分钟", "代码"], "signals_live": ["日期", "日志文件", "行号"], "signals_replay": ["日期", "分钟"],
          "fills_broker": ["日期", "订单号"], "anomalies": ["日期", "类别", "内容"], "signals_diff": None, "rolling": None, "checkpoints": None}
CFG = json.loads((HERE / "forward3_config.json").read_text())
COST, OLD = PHASE3 / "configs/cost_model.json", ev.RAW / "s1_quotes_bp.json"
ZERO, ONE, HIST, REAL = BASES = ("零滑点", "固定1bp", "历史报价估算", "当日真实报价")
P, BOOK = "PENDING", {}


def got(mod, name, cols):
    """读一张表；还没有内容时也带上要用的列。"""
    t = mod.read(name)
    return t if len(t) else t.reindex(columns=cols.split())


# ---------- 成本口径 ----------
def slot(m):
    return {ev.SW + 1: "swing_1551", 389: "flat_1559"}.get(int(m), "normal")


def price_list():
    """(每边 bp 表, {代码: 来源})。第三阶段的成本文件没有，或缺某只基金，就用第二阶段量的。"""
    bp = {s: {"normal": x} for s, x in json.loads(OLD.read_text()).items()}
    src = dict.fromkeys(bp, "第二阶段 s1_quotes_bp.json")
    bp["IEF"], src["IEF"] = {"normal": 0.7}, "旧文件没有 IEF，取第三阶段量到的最高一档"
    if COST.exists():
        raw = COST.read_bytes()
        for s, x in json.loads(raw)["bp"].items():
            bp[s], src[s] = {k: float(v) for k, v in x.items() if v is not None}, f"cost_model.json {hashlib.sha256(raw).hexdigest()[:10]}"
            assert "normal" in bp[s] and min(bp[s].values()) >= 0, f"cost_model.json 里 {s} 缺 normal 或有负数"
    return bp, src


def freeze_costs(days):
    """每天用哪张价目表，头一次记那天时就定死；成本文件以后换了，只影响还没记过的日子。"""
    old = got(G, "cost_used", "日期 当天条数")
    n = old.日期.value_counts()
    whole = {d for d, k in zip(old.日期, old.当天条数) if int(k) == n[d]}  # 文件写坏过、只剩半天的，要补
    if new := [d for d in days if d not in whole]:
        bp, src = price_list()
        G.put("cost_used", [{"日期": d, "代码": s, "时段": k, "bp": x, "来源": src[s], "当天条数": sum(len(bp[y]) for y in F.SYM)} for d in new for s in F.SYM for k, x in bp[s].items()])
    t = G.read("cost_used")
    return {(d, s, k): float(x) for d, s, k, x in zip(t.日期, t.代码, t.时段, t.bp)}, t.groupby("日期").来源.agg(lambda x: "；".join(sorted(set(x)))).to_dict()


def quote(d, s, m):
    """第 m 分钟开始后 5 秒的真实买一卖一（全市场）。没有、买卖倒挂、价差离谱或太久没更新都算没有。"""
    if d not in BOOK:
        BOOK[d] = G.load(f"quotes_{d}") or {}
    book, k = BOOK[d], f"{s}-{int(m)}"
    at = pd.Timestamp(d, tz=F.NY) + pd.Timedelta(minutes=570 + int(m), seconds=CFG["报价延后秒"])
    if k not in book:
        x = F.get(f"{F.DATA}/v2/stocks/{s}/quotes?{urlencode({'start': F.utc(at), 'limit': 1, 'feed': 'sip'})}")["quotes"]
        book[k] = {i: x[0][i] for i in ("t", "bp", "ap")} if x else None
        F.atomic(G.STORE / f"quotes_{d}.json", json.dumps(book))
    q = book[k]
    ok = q and 0 < q["bp"] <= q["ap"] < q["bp"] * 1.004 and (pd.Timestamp(q["t"]) - at).total_seconds() <= CFG["报价最多等秒"]
    return (q["bp"], q["ap"], q["t"]) if ok else None


class Cost:
    def __init__(self, W, table):
        self.W, self.table = W, table

    def hist(self, d, s, m, side=1):
        d = str(d)[:10]
        return self.table.get((d, s, slot(m)), self.table[d, s, "normal"])

    def real(self, d, s, m, side):
        """对手价比理论价（那一分钟开盘价）差多少 bp；没报价就退回历史估算。"""
        q = quote(str(d)[:10], s, m)
        return side * (q[side > 0] / self.W.D[s]["o"][self.W.at(d), int(m)] - 1) * 1e4 if q else self.hist(d, s, m)

    def of(self, basis):
        return {ZERO: 0.0, ONE: 1.0, HIST: self.hist, REAL: self.real}[basis]


# ---------- 影子账户 ----------
def simulate(W, kw, start, bp):
    """bp 是数字就直接交给引擎。是函数时：把每张单那一分钟的开盘价改成“开盘价加减成本”，零滑点重跑，直到单子不再变。返回每日账、订单（含理论价、滑点美元）。"""
    kw = kw | {"start": start, "end": str(W.D["days"][-1].date()), "money": F.CFG["起始资金"], "log": True}
    if not callable(bp):
        T, L = W.desk.run(**kw | {"bp": bp})
        return T, L.assign(理论价=L.价)
    desk, known, o = copy.copy(W.desk), {}, {}
    while True:
        desk.D = W.D | {s: W.D[s] | {"o": x} for s, x in o.items()}
        T, L = desk.run(**kw | {"bp": 0.0})
        new = [(d, int(m), s, int(np.sign(q))) for d, m, s, q in zip(L.日期, L.分钟, L.代码, L.股数) if known.get((d, m, s)) != np.sign(q)]
        if not new:
            break
        for d, m, s, side in new:
            o.setdefault(s, W.D[s]["o"].copy())[W.at(d), m] = W.D[s]["o"][W.at(d), m] * (1 + side * bp(d, s, m, side) * 1e-4)
            known[d, m, s] = side
    L["理论价"] = [W.D[s]["o"][W.at(d), int(m)] for d, m, s in zip(L.日期, L.分钟, L.代码)]
    L["滑点"] = L.股数 * (L.价 - L.理论价)
    leg = {kw.get("trade", "TQQQ"): "日内毛利", "QQQM": "波段毛利", "SGOV": "短债毛利"}
    for (d, s), x in L.groupby(["日期", "代码"]).滑点.sum().items():  # 滑点单列一项，不混在毛利里，和引擎的记法一样
        T.loc[d, ["滑点", leg[s]]] += x
    return T, L


def basket(W, start, bp, parts):
    """F：按固定份数拿着，每月第一个完整交易日 15:51 调一次，整股，不借钱。"""
    cash = nav = float(F.CFG["起始资金"])
    have, month, rows, log, fee = dict.fromkeys(parts, 0), None, {}, [], ev.CFG["costs"]["sell_fee"]
    for i in range(W.D["days"].searchsorted(pd.Timestamp(start)), len(W.D["days"])):
        d, m = W.D["days"][i], ev.SW + 1
        div = sum(n * W.D[s]["div"][i] for s, n in have.items())
        cash += div
        q, path, flow, slip, fees = {s: np.full(390, float(n)) for s, n in have.items()}, np.full(390, cash), dict.fromkeys(parts, 0.0), 0.0, 0.0
        old = {s: n * W.D[s]["close"][i - 1] for s, n in have.items()}
        if W.desk.s.full[i] and f"{d:%Y-%m}" != month:
            month = f"{d:%Y-%m}"
            px = {s: W.D[s]["c"][i, ev.SW] for s in parts}
            E = cash + sum(have[s] * px[s] for s in parts)
            want = {s: int(np.rint(E * k / sum(parts.values()) / px[s])) for s, k in parts.items()}
            for s in sorted(parts, key=lambda s: want[s] - have[s]):  # 先卖后买
                n, base = want[s] - have[s], W.D[s]["o"][i, m]
                if not n:
                    continue
                b = bp(d, s, m, int(np.sign(n))) if callable(bp) else bp
                p = base * (1 + np.sign(n) * b * 1e-4)
                n = min(n, int(cash / p))
                f = max(-n, 0) * p * fee
                cash, have[s] = cash - n * p - f, have[s] + n
                flow[s], slip, fees = flow[s] - n * base, slip + n * (p - base), fees + f
                q[s][m:], path[m:] = have[s], cash
                log.append({"日期": d, "分钟": m, "代码": s, "股数": n, "价": p, "滑点": n * (p - base), "规费": f, "现金后": cash, "持股后": have[s], "理论价": base})
        v = path + sum(q[s] * W.D[s]["c"][i] for s in parts)
        worth = {s: have[s] * W.D[s]["close"][i] for s in parts}
        last, nav = nav, cash + sum(worth.values())
        gain = {s: worth[s] - old[s] + flow[s] for s in parts}
        rows[d] = {"nav": nav, "r": nav / last - 1, "日内毛利": 0.0, "波段毛利": gain["QQQ"], "短债毛利": gain["SGOV"], "利息": 0.0, "分红": div, "滑点": slip, "规费": fees, "收盘波段倍": worth["QQQ"] / nav, "收盘短债倍": worth["SGOV"] / nav, "盘中最低": min(v.min(), nav), "盘中最高": max(v.max(), nav), "最大等效倍": float((q["QQQ"] * W.D["QQQ"]["c"][i] / v).max())}
    return pd.DataFrame.from_dict(rows, orient="index"), pd.DataFrame(log, columns=["日期", "分钟", "代码", "股数", "价", "滑点", "规费", "现金后", "持股后", "理论价"])


def many(c, start, end, basis, bps):
    """E：清单和权重交给配置里写的多资产引擎去算，这里只收净值。"""
    s, w = c["标的"], c["权重"]
    if len(s) != len(w) or len(set(s)) != len(s) or min(w) <= 0 or sum(w) > 1 + 1e-9:
        raise ValueError(f"E 的标的和权重对不上：{s} {w}（要一样长、不重复、都大于 0、合计不超过 1）")
    if not c["引擎"]:
        raise ValueError("E 填了标的，没填引擎")
    nav = module(ROOT / c["引擎"], "account_e").run(s, w, start, end, F.CFG["起始资金"], basis, bps).净值
    return pd.DataFrame({"nav": nav, "r": nav / nav.shift().fillna(F.CFG["起始资金"]) - 1})


def daily_rows(W, cost, T, L, tag, src):
    """一本账一种口径的每日行。钱都是美元；拿不到的留空。"""
    L, rows, prev = dict(list(L.groupby("日期"))) if L is not None else {}, [], F.CFG["起始资金"]
    peak = T.盘中最高.cummax().clip(lower=prev) if "盘中最高" in T else None
    real, have = tag["口径"] == REAL, {}
    for d, t in T.iterrows():
        x = {"日期": str(d.date()), **tag, "历史成本来源": src[str(d.date())] if tag["口径"] in (HIST, REAL) else "", "净值": t.nav, "日收益": t.r, "净收益": t.nav - prev}
        prev = t.nav
        if peak is not None:
            i, y = W.at(d), L.get(d, pd.DataFrame(columns=["代码", "分钟", "股数", "滑点", "理论价", "持股后", "价"]))
            z = [(q.股数, quote(str(d.date()), q.代码, q.分钟), q.理论价) for q in y.itertuples()] if real else []
            have |= dict(zip(y.代码, y.持股后))
            amount = (y.股数.abs() * y.理论价).astype(float)
            x |= {"毛收益": t.日内毛利 + t.波段毛利 + t.短债毛利, "日内毛利": t.日内毛利, "波段毛利": t.波段毛利, "短债毛利": t.短债毛利, "分红": t.分红, "利息": t.利息, "规费": t.规费, "滑点": t.滑点,
                  "滑点里的半价差": sum(abs(n) * (q[1] - q[0]) / 2 for n, q, _ in z if q) if real else None, "滑点里的延迟漂移": sum(n * ((q[0] + q[1]) / 2 - o) for n, q, o in z if q) if real else None,
                  "报价误差（真实减历史估算）": t.滑点 - sum(a * cost.hist(d, s, m) * 1e-4 for a, s, m in zip(amount, y.代码, y.分钟)) if real else None, "缺报价笔数": sum(q is None for _, q, _ in z) if real else None,
                  "估计市场冲击（没扣）": sum(a * W.bump(s, i, n) * 1e-4 for a, s, n in zip(amount, y.代码, y.股数)), "借券费": None, "当天做空过": bool((y.持股后 < 0).any()),
                  "成交笔数": len(y), "成交金额": amount.sum(), "收盘现金": t.nav * (1 - t.收盘波段倍 - t.收盘短债倍), "收盘持股": F.hold(have), "收盘敞口倍": t.收盘波段倍, "最大敞口倍": t.最大等效倍, "盘中最低": t.盘中最低, "盘中最高": t.盘中最高, "最大盘中回撤": max(1 - t.盘中最低 / peak[d], 0)}
        rows.append(x | {"是否已被研究看过": F.seen(d.date())})
    return rows


def trade_rows(W, cost, L, tag):
    """影子账户每张单：四种口径的成交价和真实报价并排放。股数取“当日真实报价”那本账的。"""
    out = []
    for r in L.itertuples():
        d, m, side = str(r.日期.date()), int(r.分钟), int(np.sign(r.股数))
        q, b = quote(d, r.代码, m), cost.hist(d, r.代码, m)
        mid = (q[0] + q[1]) / 2 if q else None
        real = cost.real(r.日期, r.代码, m, side)
        out.append({"日期": d, **tag, "分钟": f"{m:03d}", "代码": r.代码, "信号产生时间": F.clock(388 if m == 389 else m), "模型下单时间": F.clock(m), "股数": r.股数, "持股后": r.持股后, "行情来源": "全市场分钟线，收盘后取",
                    "报价_买一": q and q[0], "报价_卖一": q and q[1], "报价_时间": q[2] if q else "没有可用报价，按历史估算",
                    "成交价_零滑点": r.理论价, "成交价_固定1bp": r.理论价 * (1 + side * 1e-4), "成交价_历史报价估算": r.理论价 * (1 + side * b * 1e-4), "成交价_当日真实报价": r.价,
                    "历史估算bp": b, "真实成本bp": real if q else None, "半价差bp": (q[1] - q[0]) / 2 / mid * 1e4 if q else None, "延迟漂移bp": side * (mid / r.理论价 - 1) * 1e4 if q else None, "报价误差bp": real - b if q else None, "估计市场冲击bp（没扣）": W.bump(r.代码, W.at(r.日期), r.股数)})
    return out


def shadows(W, cost, src):
    """各组、各账户、各口径全部从头算一遍，记录里只补缺的。"""
    end, stale = str(W.D["days"][-1].date()), []
    groups = {"原账": {a: (F.CFG.get(a) or CFG[a])["冻结日"] for a in "BCDEF"}}
    cal = json.loads((F.STORE / "calendar.json").read_text())
    for g, x in CFG["配对"].items():
        frozen = max(groups["原账"][a] for a in x["账户"])
        first = next((d for d in sorted(cal) if d >= frozen and cal[d] == "16:00"), None)
        if first and x["起点"] != first:
            G.alarm(x["起点"], "配对起点不对", f"{g} 写的是 {x['起点']}，按交易日历第一个共同的完整交易日是 {first}；仍按配置算")
        groups[g] = dict.fromkeys(x["账户"], x["起点"])
    code = (ev.HERE / "scripts/ev.py").read_bytes() + (F.CAND.read_bytes() if F.CAND.exists() else b"") + (inspect.getsource(simulate) + inspect.getsource(basket)).encode()
    rows, lots = [], []
    for g, who in groups.items():
        for a, start in who.items():
            if not start or start > end or a == "E" and not CFG["E"]["标的"]:
                continue
            rule = F.CFG.get(a) or CFG[a]
            tag = {"组": g, "账户": a}
            for basis in BASES:
                try:
                    kw = rule.get("参数", {}) if a in "BEF" else F.candidate(W.desk) | rule.get("参数", {})
                    ver = hashlib.sha256(code + json.dumps(rule, sort_keys=True).encode()).hexdigest()[:10]
                    bp = cost.of(basis)
                    if a == "E":
                        T, L = many(CFG["E"], start, end, basis, cost.table), None
                    else:
                        T, L = basket(W, start, bp, rule["份数"]) if a == "F" else simulate(W, kw, start, bp)
                    new = daily_rows(W, cost, T, L, tag | {"口径": basis, "版本": ver}, src)
                    if basis == REAL and L is not None:
                        lots += trade_rows(W, cost, L, tag)
                    rows += new
                except Exception as e:  # 一本账出错不拖累别的；取不到报价的，下次再跑会补
                    if basis == REAL:
                        stale.append(a)
                    G.alarm(end, "报价待补" if isinstance(e, RuntimeError) and basis == REAL else "账户出错", f"{g} {a} {basis}：{type(e).__name__} {str(e)[:150]}")
    return rows, lots


def restate(W, cost, src):
    """A 真实下的单（股数、时刻不变），成交价换成各口径的，重算每日净值。“券商模拟成交”那一行用原价，必须和旧账 daily_A 一样。"""
    o, out = got(F, "orders_A", "日期 模拟_成交量"), []
    past = F.read("daily_A").set_index("日期")
    for basis in ("券商模拟成交", *BASES):
        cash, nav, have, last = float(F.CFG["起始资金"]), float(F.CFG["起始资金"]), dict.fromkeys(F.SYM, 0.0), None
        for d in [d for d in W.raws if d >= F.CFG["A"]["冻结日"]]:
            i = W.at(d)
            it = min(cash, 0) * F.LOAN / 360 * ((pd.Timestamp(d) - pd.Timestamp(last)).days if last else 0)
            div = sum(n * W.D[s]["div"][i] for s, n in have.items())
            cash, slip, fee, turn, miss, half, drift, plan = cash + it + div, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0
            for r in o[(o.日期 == d) & (pd.to_numeric(o.模拟_成交量) > 0)].itertuples():
                side, n, s = 1 if r.买卖 == "buy" else -1, float(r.模拟_成交量), r.代码
                h, mm = map(int, (r.信号产生时间 or r.模拟_提交时间)[:5].split(":"))
                m = min(max(h * 60 + mm - 570, 0), 389)
                base = float(r.模型_理论成交价 or W.D[s]["o"][i, m])
                bid, ask = (float(r.报价_买一), float(r.报价_卖一)) if r.报价_买一 and r.报价_卖一 else (None, None)
                quoted = ask if side > 0 else bid
                p = {"券商模拟成交": float(r.模拟_成交价), ZERO: base, ONE: base * (1 + side * 1e-4), HIST: base * (1 + side * cost.hist(d, s, m) * 1e-4)}
                p = p.get(basis) or quoted or p[HIST]
                miss += not quoted
                plan += n * base * cost.hist(d, s, m) * 1e-4
                if quoted:
                    half, drift = half + n * (ask - bid) / 2, drift + side * n * ((bid + ask) / 2 - base)
                f = n * p * F.FEE if side < 0 else 0.0
                cash, have[s] = cash - side * n * p - f, have[s] + side * n
                slip, fee, turn = slip + side * n * (p - base), fee + f, turn + n * base
            last, old, nav = d, nav, cash + sum(n * W.raws[d]["official"][s] for s, n in have.items() if n)
            out.append({"日期": d, "组": "原账", "账户": "A", "口径": basis, "版本": F.bot(d)[1], "历史成本来源": src[d] if basis in (HIST, REAL) else "", "净值": nav, "日收益": nav / old - 1, "净收益": nav - old, "毛收益": nav - old - it - div + slip + fee, "分红": div, "利息": it, "规费": fee, "滑点": slip, **({"滑点里的半价差": half, "滑点里的延迟漂移": drift, "报价误差（真实减历史估算）": slip - plan, "缺报价笔数": miss} if basis == REAL else {}), "成交笔数": int((o.日期[pd.to_numeric(o.模拟_成交量) > 0] == d).sum()), "估计市场冲击（没扣）": float(past.估计市场冲击[d]), "最大敞口倍": float(past.最大敞口倍[d]), "最大盘中回撤": float(past.最大盘中回撤[d]), "成交金额": turn, "收盘现金": cash, "收盘持股": F.hold(have), "是否已被研究看过": F.seen(d)})
    return out


# ---------- 实时信号、事后重放、券商成交：三份分开 ----------
def live(days):
    """机器人当天打印的原文：整份存进 records/live_logs，逐行记表。存过的不再改；后来变了只报警。"""
    files = {}
    for f in sorted({x for p in CFG["机器人日志"] for x in glob.glob(p if p.startswith("/") else str(ROOT / p))}):
        with open(f, errors="replace") as h:
            head = h.readline() or ""
            if m := re.match(r"(\d\d-\d\d) \d\d:\d\d 今天仓位", head):
                files[f] = m[1], head + h.read()
    rows = []
    for d in days:
        n = 0
        for f, (md, text) in files.items():
            f, named = Path(f), re.search(r"\d{4}-\d\d-\d\d", Path(f).name)
            year = named[0][:4] if named else str(pd.Timestamp(f.stat().st_mtime, unit="s", tz=F.NY).year)
            if f"{year}-{md}" != d:
                continue
            n, keep = n + 1, G.OUT / "live_logs" / f"{d}_{f.stem}.log"
            old = keep.read_text() if keep.exists() else ""
            if text != old:
                if not text.startswith(old):
                    G.alarm(d, "实时日志被改过", f"{f.name} 和当初存的不一样，仍用当初那份")
                    text = old
                else:
                    F.atomic(keep, text)
            now, sha = f"{F.datetime.now(F.NY):%Y-%m-%d %H:%M:%S}", hashlib.sha256(text.encode()).hexdigest()[:16]
            for k, line in enumerate(text.split("\n")[:-1], 1):  # 没写完的最后半行不要
                a, b = re.match(r"(\d\d):(\d\d) 价 ([\d.]+) 判断 (-?[\d.]+)$", line), re.match(r"(\d\d):(\d\d) 波段该拿 (\d+)%$", line)
                c = a or b
                kind = "日内判断" if a else "波段判断" if b else "调仓" if "调到" in line else "报错" if re.search("出错|没调成|没平掉|太旧|对不上", line) else "其他"
                rows.append({"日期": d, "日志文件": f.name, "行号": f"{k:04d}", "类别": kind, "分钟": f"{int(c[1]) * 60 + int(c[2]) - 571:03d}" if c else "", "实时_价": a and a[3], "实时_目标": a[4] if a else int(b[3]) / 100 if b else None, "原文": line, "行情来源": "最近 15 分钟只有 IEX 一家，更早的是全市场", "存档时间": now, "存档时日志指纹": sha})
        if not n:
            G.alarm(d, "没有实时信号", "找不到机器人这天的日志。实时信号事后补不出来，这天只能空着")
    G.put("signals_live", rows)


def signals(W):
    """收盘后用全市场行情重算的信号；再和实时的、券商成交的逐个时刻对。"""
    rows, s = [], W.desk.s
    for d in W.raws:
        i = W.at(d)
        if not s.full[i]:
            continue
        for k, m in enumerate([*map(int, ev.DEC), ev.SW]):
            old = bool(W.desk.stale[i, m])
            rows.append({"日期": d, "分钟": f"{m:03d}", "时刻": F.clock(m + 1), "类别": "波段判断" if m == ev.SW else "日内判断", "重放_价": W.raw["c"][i, m], "重放_目标": s.w[i] * 1.5 if m == ev.SW else None if old else W.desk.way[i, k], "行情时间戳": W.stamp(i, m), "行情来源": "全市场分钟线，收盘后取", "说明": "行情断了 5 分钟以上，不动" if old else ""})
    G.put("signals_replay", rows)
    a, b, o = G.read("signals_replay"), got(G, "signals_live", "日期 分钟 实时_价 实时_目标"), got(F, "orders_A", "日期 信号产生时间 模拟_成交量 买卖")
    b = b[b.实时_目标.astype(str).str.len() > 0].astype({"分钟": float}).drop_duplicates(["日期", "分钟"], keep="last")[["日期", "分钟", "实时_价", "实时_目标"]]
    if a.empty:
        return
    o = o.assign(股数=pd.to_numeric(o.模拟_成交量) * np.where(o.买卖 == "sell", -1, 1)).groupby(["日期", "信号产生时间"]).股数.sum().rename("券商_这一刻成交股数").reset_index().rename(columns={"信号产生时间": "时刻"})
    x = a.astype({"分钟": float}).merge(b, "left", ["日期", "分钟"]).merge(o, "left", ["日期", "时刻"])
    v = {k: pd.to_numeric(x[k], errors="coerce") for k in ("重放_价", "重放_目标", "实时_价", "实时_目标")}
    x["价差bp"] = (v["实时_价"] / v["重放_价"] - 1) * 1e4
    x["目标差"] = v["实时_目标"] - v["重放_目标"]
    x["结论"] = np.where(v["实时_目标"].isna(), "没有实时记录", np.where(x.目标差.abs() < .0051, "一致", "不一致"))  # 日志只打两位小数
    G.save("signals_diff", x.drop(columns=["行情来源", "说明"]))


def fills(W):
    o, held, rows = F.read("orders_A"), {}, []
    for r in o.itertuples():
        want, got, side = float(r.委托股数), float(r.模拟_成交量 or 0), 1 if r.买卖 == "buy" else -1
        key, before = (r.日期, r.代码, r.信号产生时间, r.买卖), held.get(r.代码, 0.0)
        # 多空过零本来就会同向连下两张，但第二张下单前仓位是 0；不是 0 又同向再来一张，才像重复
        again = key in held and before != 0 and bool(r.信号产生时间)
        held[r.代码], held[key] = before + side * got, True
        rows.append({"日期": r.日期, "订单号": r.订单号, "代码": r.代码, "买卖": r.买卖, "委托股数": want, "成交股数": got, "成交均价": r.模拟_成交价, "提交时间": r.模拟_提交时间, "接受时间": "", "成交时间": r.模拟_成交时间, "状态": r.模拟_状态, "归类": "没成交" if not got else "部分成交" if got < want else "疑似重复" if again else "全部成交", "成交后持股": held[r.代码], "提醒": F.WARN + "；接受时间接口不给"})
    G.put("fills_broker", rows)


# ---------- 窗口、检查点、报告 ----------
def num(df, *cols):
    return df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in cols})


def measure(r, rf):
    e, x = np.r_[1, (1 + r).cumprod()], r - rf.reindex(r.index)
    return {"累计收益": e[-1] - 1, "最大回撤": (1 - e / np.maximum.accumulate(e)).max(), "年化波动": r.std() * 252 ** .5 if len(r) >= 30 else P, "夏普": x.mean() / x.std() * 252 ** .5 if len(r) >= 30 and r.std() > 0 else P}


def series():
    t = num(G.read("daily"), "日收益")
    return {k: pd.Series(x.日收益.to_numpy(), pd.to_datetime(x.日期)).sort_index() for k, x in t.groupby(["组", "账户", "口径"])}


def windows(ret, rf):
    out = []
    for (g, a, basis), r in ret.items():
        for n in CFG["滚动"]:
            x, ok = r[-n:], len(r) >= n
            y = {"组": g, "账户": a, "口径": basis, "窗口": f"滚动{n}日", "状态": "已算" if ok else P, "已有天数": len(x), "需要天数": n}
            y |= measure(x, rf) if ok else dict.fromkeys(("累计收益", "最大回撤", "年化波动", "夏普"), P)
            b = ret.get((g, "B", basis), pd.Series(dtype=float)).reindex(x.index)
            y["比同组B多"] = "" if a == "B" or (g, "B", basis) not in ret else (1 + x).prod() - (1 + b).prod() if ok and b.notna().all() else P
            out.append(y | {"其中已用于研究的天数": sum(str(d.date()) <= F.CFG["已用于研究截至"] for d in x.index)})
    G.save("rolling", pd.DataFrame(out))


def checkpoints(W, ret, rf):
    """从第一组配对账起点数起，只数机器人正常交易的整天。没到的一律 PENDING。"""
    g, start = next((k, v["起点"]) for k, v in CFG["配对"].items())
    days = [d for d in W.raws if d >= start and W.desk.s.full[W.at(d)]]
    out = []
    for n, what in CFG["检查点"].items():
        n = int(n)
        x = {"检查点": f"{n} 个有效交易日", "看什么": what, "已有": min(len(days), n), "还差": max(n - len(days), 0), "状态": P, "数字": P}
        if len(days) >= n:
            k = days[:n]
            rec, sig, tr = got(F, "reconcile", "日期 结论"), got(G, "signals_diff", "日期 结论"), num(got(G, "trades", "日期 组 账户 真实成本bp 成交价_零滑点 股数"), "真实成本bp", "成交价_零滑点", "股数")
            rec, sig, tr = rec[rec.日期.isin(k) & (rec.结论 != "查不了")], sig[sig.日期.isin(k)], tr[tr.日期.isin(k) & (tr.组 == g) & (tr.账户 == "B") & tr.真实成本bp.notna()]
            has, w = sig[sig.结论 != "没有实时记录"], tr.股数.abs() * tr.成交价_零滑点
            say = [f"对账 {len(rec)} 项一致 {(rec.结论 == '一致').mean():.1%}", f"实时信号有 {len(has)}/{len(sig)} 次，一致 {(has.结论 == '一致').mean():.1%}" if len(has) else "没有实时信号", f"B 真实报价成本每边 {(tr.真实成本bp * w).sum() / w.sum():.2f}bp" if len(tr) else "B 没有可用报价"]
            for a in CFG["配对"][g]["账户"]:
                r = ret.get((g, a, REAL), pd.Series(dtype=float)).reindex(pd.to_datetime(k))
                if n >= 60 and r.notna().all():
                    q = measure(r, rf)
                    say.append(f"{a} 收益 {q['累计收益']:.2%} 回撤 {q['最大回撤']:.2%} 夏普 {q['夏普']:.2f}")
            x |= {"状态": "到点，等人评估", "数字": "；".join(say)}
        out.append(x | {"止于": days[n - 1] if len(days) >= n else "", "提醒": "到了天数不等于统计上显著，要多久见 Raw_Results/forward_power.csv"})
    G.save("checkpoints", pd.DataFrame(out))


def table(head, rows):
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)]) if rows else "（没有）"


def report(kind, label, days, need, ret):
    """days：这一期已记到的日子；need：这一期一共该有几个交易日。"""
    done, k = len(days) >= need, pd.to_datetime(days)
    t = num(G.read("daily"), "滑点", "规费", "分红", "利息", "滑点里的半价差", "滑点里的延迟漂移", "报价误差（真实减历史估算）", "估计市场冲击（没扣）", "成交金额", "成交笔数", "最大敞口倍", "最大盘中回撤", "缺报价笔数")
    t, text = t[t.日期.isin(days)], [f"# {kind} {label}", f"状态：{'完成' if done else P}（{len(days)}/{need} 个交易日）。A 是模拟盘，{F.WARN}；其余都是本地推算，没有下单。"]
    for g in ["原账", *CFG["配对"]]:
        rows = []
        for a in "ABCDEF":
            x = {b: ret[g, a, b].reindex(k).dropna() for b in ("券商模拟成交", *BASES) if (g, a, b) in ret}
            if any(len(r) for r in x.values()):
                rows.append([a, *[f"{(1 + x[b]).prod() - 1:+.2%}" if len(x.get(b, [])) else "—" for b in ("券商模拟成交", *BASES)]])
        text += [f"## {g}{'（各自从冻结日起，天数不同，不能互相比）' if g == '原账' else '（同一天、同样 1 万美元空仓起步，可以互相比）'}", table(["账户", "券商模拟成交", *BASES], rows)]
    y = t[(t.口径 == REAL)].groupby(["组", "账户"])
    text += ["## 花掉的钱和风险（当日真实报价口径，美元）", table(["组", "账户", "笔数", "成交额", "滑点", "其中半价差", "其中延迟", "比历史估算多", "估计冲击（没扣）", "规费", "分红", "利息", "缺报价", "最大敞口倍", "离高点最多"],
             [[*i, f"{x.成交笔数.sum():.0f}", *[f"{x[c].sum():,.2f}" for c in ("成交金额", "滑点", "滑点里的半价差", "滑点里的延迟漂移", "报价误差（真实减历史估算）", "估计市场冲击（没扣）", "规费", "分红", "利息")], f"{x.缺报价笔数.sum():.0f}", f"{x.最大敞口倍.max():.2f}", f"{x.最大盘中回撤.max():.2%}"] for i, x in y]), "借券费查不到：日内空仓当天平掉，一般不收，没有逐日费率可记。"]
    s = got(G, "signals_diff", "日期 结论")
    s = s[s.日期.isin(days)]
    if len(s):
        n = s.结论.value_counts()
        text += ["## 实时信号和收盘后重放", f"共 {len(s)} 次判断：一致 {n.get('一致', 0)}，不一致 {n.get('不一致', 0)}，没有实时记录 {n.get('没有实时记录', 0)}。实时价和全市场价平均差 {pd.to_numeric(s.价差bp, errors='coerce').abs().mean():.2f}bp。" if n.get("一致", 0) + n.get("不一致", 0) else f"共 {len(s)} 次判断，没有实时记录可比。",
                 "不一致的时刻：", table(["日期", "时刻", "实时目标", "重放目标", "实时价", "重放价"], s[s.结论 == "不一致"][["日期", "时刻", "实时_目标", "重放_目标", "实时_价", "重放_价"]].to_numpy().tolist()[:30])]
    f, rec = got(G, "fills_broker", "日期 归类"), got(F, "reconcile", "日期 结论")
    f, rec = f[f.日期.isin(days)], rec[rec.日期.isin(days)]
    text += ["## 券商单子和对账", "单子：" + ("，".join(f"{i} {n}" for i, n in f.归类.value_counts().items()) or "没有") + "。", "对账不一致：" + ("；".join(f"{r.日期} {r.项目}（差 {r.差}）" for r in rec[rec.结论 == "不一致"].itertuples()) or "没有") + "。"]
    bad = pd.concat([F.read("anomalies"), G.read("anomalies")])
    text += ["## 异常", "\n".join(f"- {r.日期} {r.类别}：{r.内容}" for r in bad[bad.日期.isin(days)].drop_duplicates(["日期", "类别", "内容"]).itertuples()) or "没有。"]
    c = G.read("checkpoints")
    text += ["## 检查点", table(["检查点", "已有", "状态"], c[["检查点", "已有", "状态"]].to_numpy().tolist())]
    F.atomic(REPORTS / f"{kind}_{label}.md", "\n\n".join(text) + "\n")


def reports(W, ret):
    cal = [d for d in json.loads((F.STORE / "calendar.json").read_text())]
    for kind, code, last in (("日报", "%Y-%m-%d", 10), ("周报", "%G-W%V", 2), ("月报", "%Y-%m", 2)):
        lab = lambda d: pd.Timestamp(d).strftime(code)
        labels = sorted({lab(d) for d in W.raws})
        for g in labels:  # 旧的写过就不动；最近几期重写，因为报价、天数可能刚补齐
            if g in labels[-last:] or not (REPORTS / f"{kind}_{g}.md").exists():
                report(kind, g, [d for d in W.raws if lab(d) == g], sum(lab(d) == g for d in cal), ret)


def main(now=None):
    F.main(now)
    known = F.read("days")
    raws = {d: x for d in known[known.get("状态", pd.Series(dtype=str)) == "已记录"].日期 if (x := F.load(d))} if len(known) else {}
    if not raws:
        return print("第三阶段：还没有记到的日子")
    G.OUT.mkdir(parents=True, exist_ok=True)
    G.STORE.mkdir(parents=True, exist_ok=True)
    lock = open(G.STORE / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    G.ALARM[:] = []
    BOOK.clear()
    try:
        live(list(raws))  # 最先存：这份丢了就补不回来
        W = F.World(raws)  # shortcut: 每次从第一天重算全部账户，一年约一分钟；嫌慢了再改成只算新的日子
        W.bump = functools.lru_cache(None)(W.bump)
        table_, src = freeze_costs(list(raws))
        cost = Cost(W, table_)
        rows, lots = shadows(W, cost, src)
        G.put("daily", rows + restate(W, cost, src), "净值")
        G.put("trades", lots)
        fills(W)
        signals(W)
        ret, rf = series(), W.desk.rf
        windows(ret, rf)
        checkpoints(W, ret, rf)
        G.put("anomalies", G.ALARM)
        reports(W, ret)
    except Exception as e:
        G.alarm(max(raws), "计算出错", f"{type(e).__name__}: {str(e)[:200]}")
        raise
    finally:
        G.put("anomalies", G.ALARM)
    late = sorted({x["内容"].split("：")[0] for x in G.ALARM if x["类别"] in ("报价待补", "账户出错")})
    print(f"第三阶段：记到 {max(raws)}，报告在 {REPORTS}" + (f"；没算完：{'、'.join(late)}" if late else ""))


if __name__ == "__main__":
    main()
