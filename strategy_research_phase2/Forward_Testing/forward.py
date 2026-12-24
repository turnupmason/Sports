"""前向测试：三条平行账户逐日记账、逐日对账。只读行情和模拟盘的单子，不下单。
python3 forward.py      收盘后（纽约 16:20 以后）跑一次；漏了几天、上次断网断电，再跑一次就会补齐
A 模拟盘实际；B 修正引擎用当天真实分钟行情重放 B+；C 第二阶段候选（scripts/candidate.py，没有就空着）。
做法：每天的原始数据先存一份在 cache/us/forward，三本账每次都从第一天重算，记录里只补缺的行、不改旧行。
所以中途断在哪一步都能接着补，重算和旧记录对不上时会写进异常日志。"""
import csv
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import fetch  # noqa  要在 ev 之前：ev 会把第一阶段同名的 fetch.py 排到前面
import ev  # noqa

NY = ZoneInfo("America/New_York")
OUT, STORE = HERE / "records", ev.US / "forward"
CAND, FROZEN = HERE.parent / "scripts/candidate.py", ev.ROOT / "strategy_validation/frozen_strategy"
CFG = json.loads((HERE / "forward_config.json").read_text())
BROKER, DATA = "https://paper-api.alpaca.markets/v2", "https://data.alpaca.markets"
SYM, TIMES, NAP = ("QQQ", "TQQQ", "QQQM", "SGOV", "IEF"), {"QQQ": 1, "TQQQ": 3, "QQQM": 1, "SGOV": 0, "IEF": 0}, 2.0
LOAN, FEE = ev.CFG["costs"]["loan_rate"], ev.CFG["costs"]["sell_fee"]
WARN = "模拟盘成交不能证明真实滑点"
KEYS = {"days": ["日期"], "daily_A": ["日期"], "daily_B": ["日期"], "daily_C": ["日期"], "orders_A": ["订单号"], "trades_model": ["账户", "日期", "分钟", "代码"], "reconcile": ["日期", "项目"], "anomalies": ["日期", "类别", "内容"], "monitor": None}
ALARM = []
_get, _last = fetch.get, [0.0]


# ---------- 取数 ----------
def get(url):
    """唯一的联网出口：只许读这两个地址，两次之间至少隔 2 秒。"""
    assert url.startswith((BROKER + "/", DATA + "/")), "不许访问别的地址"
    time.sleep(max(_last[0] + NAP - time.time(), 0))
    try:
        return _get(url, tries=3)
    finally:
        _last[0] = time.time()


def utc(t):
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def pages(url, q, key):
    out, tok = [], None
    while True:
        d = get(f"{url}?{urlencode(q | ({'page_token': tok} if tok else {}))}")
        out.append(d[key] or {})
        tok = d.get("next_page_token")
        if not tok:
            return out


def calendar(first, today):
    c = get(f"{BROKER}/calendar?start={first}&end={today + timedelta(days=35)}")
    return {d["date"]: d["close"] for d in c}


def pull(d, close, today, quoted):
    """一个交易日的全部原始数据。quoted：已经记过买一卖一的订单号，不再问。中间任何一步失败就整天算没取到。"""
    day = pd.Timestamp(d, tz=NY)
    last = int(close[:2]) * 60 + int(close[3:]) - 570
    a, b = day + pd.Timedelta(minutes=570), day + pd.Timedelta(minutes=570 + last, seconds=-1)
    q = {"symbols": ",".join(SYM), "adjustment": "raw", "feed": "sip", "limit": 10000}
    bars, official = {s: [] for s in SYM}, {}
    for p in pages(f"{DATA}/v2/stocks/bars", q | {"timeframe": "1Min", "start": utc(a), "end": utc(b)}, "bars"):
        for s, x in p.items():
            for r in x:
                t = pd.Timestamp(r["t"]).tz_convert(NY)
                bars[s].append([t.hour * 60 + t.minute - 570, *(float(r[k]) for k in "ohlcv")])
    for p in pages(f"{DATA}/v2/stocks/bars", q | {"timeframe": "1Day", "start": utc(day), "end": utc(b)}, "bars"):
        official |= {s: float(x[-1]["c"]) for s, x in p.items()}
    acts = []
    for p in pages(f"{DATA}/v1/corporate-actions", {"symbols": ",".join(SYM), "types": "cash_dividend,forward_split,reverse_split", "start": pd.Timestamp(ev.END).date() + timedelta(days=1), "end": d, "limit": 1000}, "corporate_actions"):
        acts += [{"kind": k, "symbol": x["symbol"], "ex_date": x["ex_date"], "rate": float(x.get("rate", 0))} for k, v in p.items() for x in v]
    nxt, after, orders = utc(day + pd.DateOffset(days=1)), utc(day), []
    while True:
        p = get(f"{BROKER}/orders?{urlencode({'status': 'all', 'symbols': ','.join(SYM), 'direction': 'asc', 'limit': 500, 'after': after, 'until': nxt})}")
        orders += [{k: o[k] for k in ("id", "client_order_id", "symbol", "side", "qty", "filled_qty", "filled_avg_price", "submitted_at", "filled_at", "status")} for o in p]
        if len(p) < 500:
            break
        after = p[-1]["submitted_at"]
    fills, tok = [], None
    while orders:
        p = get(f"{BROKER}/account/activities/FILL?{urlencode({'after': utc(day), 'until': nxt, 'direction': 'asc', 'page_size': 100} | ({'page_token': tok} if tok else {}))}")
        fills += [{k: x[k] for k in ("order_id", "symbol", "side", "qty", "price")} for x in p]
        if len(p) < 100:
            break
        tok = p[-1]["id"]
    quotes = {}
    for o in orders:
        if ours(o) and o["id"] not in quoted:
            x = get(f"{DATA}/v2/stocks/{o['symbol']}/quotes?{urlencode({'start': o['submitted_at'], 'limit': 1, 'feed': 'sip'})}")["quotes"]
            quotes[o["id"]] = {k: x[0][k] for k in ("t", "bp", "ap")} if x else None
    # 持仓接口只给“现在”的，过了当天就不能拿来对那天的账
    held = {p["symbol"]: float(p["qty"]) for p in get(f"{BROKER}/positions") if p["symbol"] in SYM} if d == today else None
    return {"日期": str(d), "收盘": close, "分钟数": last, "取于": str(datetime.now(NY))[:19], "bars": bars, "official": official, "acts": acts, "orders": orders, "fills": fills, "quotes": quotes, "positions": held}


def ours(o):
    return o["client_order_id"].startswith("ea-")


def classify(raw, later):
    """(分类, 数据够不够, 说明)。空档里别的基金也没成交、而且前后都有成交，才算熔断或停牌。
    空档顶着开盘或收盘时，当天分不清是停牌还是数据没到齐：当天先待补，隔天再取还是这样才认。"""
    n, has = raw["分钟数"], {s: {r[0] for r in raw["bars"][s]} for s in SYM if s in raw["bars"]}  # 换版后才加的基金，以前存的那几天没有
    lost = [s for s in has if not has[s] or not raw["official"].get(s)]
    if lost:
        return "行情缺失", False, f"{'、'.join(lost)} 没有分钟线或收盘价"
    kind, ok, text = "提前收盘" if n < 390 else "正常", True, [f"{raw['收盘']} 收盘"] if n < 390 else []
    for s in ("QQQ", "TQQQ"):
        others, run = set().union(*(has[x] for x in has if x != s)), []
        for m in range(n + 1):
            if m < n and m not in has[s]:
                run.append(m)
                continue
            if len(run) >= CFG["空档分钟"]:
                quiet, inside = not others & set(run), run[0] > 0 and run[-1] < n - 1
                halt = quiet and (inside or later)
                kind = "熔断或停牌" if halt and kind != "行情缺失" else "行情缺失"
                ok &= halt or later
                text.append(f"{s} {clock(run[0])}–{clock(run[-1])} 没有成交{'，全市场都停' if quiet else '，但别的基金有成交'}")
            run = []
    return kind, ok, "；".join(text)


# ---------- 稳当的读写 ----------
def atomic(f, text):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as h:
        h.write(text)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp, f)


def spoil(f, why):
    k = 0
    while (b := f.with_name(f"{f.name}{k or ''}.bad")).exists():
        k += 1
    b.write_bytes(f.read_bytes())
    alarm("", "文件损坏", f"{f.name} {why}，原样备份成 {b.name}，缺的从头补")


def read(name):
    """读一张表，全当文字。坏了的先备份，留下完整的行，缺的由后面的重算补上。"""
    f = OUT / f"{name}.csv"
    raw = f.read_bytes() if f.exists() else b""
    if not raw.strip():
        return pd.DataFrame(columns=KEYS[name] or [])
    lines = list(csv.reader(io.StringIO(raw.replace(b"\0", b"").decode("utf-8-sig", "replace")))) or [[]]
    head = lines[0]
    whole = raw.endswith(b"\n")  # 没有换行收尾，最后一行可能只写了一半（哪怕列数够）
    good = [x for x in lines[1:len(lines) if whole else -1] if len(x) == len(head) and "\ufffd" not in "".join(x)] if len(lines) > 1 else []
    if not set(KEYS[name] or []) <= set(head):
        good, head = [], KEYS[name]
    if b"\0" in raw or not whole or len(good) != len(lines) - 1 or head != lines[0]:
        spoil(f, "写坏了或没写完")
    return pd.DataFrame(good, columns=head, dtype=str)


def save(name, df):
    atomic(OUT / f"{name}.csv", "\ufeff" + df.to_csv(index=False, lineterminator="\n"))


def put(name, rows, check=None):
    """只补缺的行，不改旧行；check 这列重算和旧记录对不上就报。"""
    old, key = read(name), KEYS[name]
    new = pd.DataFrame(rows)
    if new.empty:
        return old
    at = dict(zip(map(tuple, old[key].astype(str).to_numpy()), old.index))
    ids = list(map(tuple, new[key].astype(str).to_numpy()))
    if check:
        for i, k in enumerate(ids):
            if k in at and abs(float(old[check][at[k]]) - new[check].iloc[i]) > .01:
                alarm(k[0], "重算和旧记录不同", f"{name} {check} 旧 {float(old[check][at[k]]):.2f}，现在重算 {new[check].iloc[i]:.2f}（行情、分红订正过，或引擎、候选代码变了）。旧记录不改")
    fresh = new[[k not in at for k in ids]].drop_duplicates(key)
    if len(fresh):
        old = pd.concat([old, fresh.astype(object)], ignore_index=True) if len(old) else fresh
        save(name, old if name == "orders_A" else old.sort_values(key, key=lambda x: x.astype(str), kind="stable"))
    return read(name)


def alarm(day, kind, text):
    ALARM.append({"记录时间": f"{datetime.now(NY):%Y-%m-%d %H:%M:%S}", "日期": str(day), "类别": kind, "内容": text})


def load(d):
    f = STORE / f"{d}.json"
    try:
        return json.loads(f.read_text())
    except FileNotFoundError:
        return None
    except ValueError:
        spoil(f, "写坏了")
        f.unlink()


def clock(m):
    return f"{(570 + m) // 60}:{(570 + m) % 60:02d}"


# ---------- 把新行情接到历史后面 ----------
def base():
    z = np.load(ev.ROOT / "strategy_research_phase3/checkpoints/px_IEF.npz")  # 2026-12-28 起机器人月末拿 IEF
    ief = {k: z[k] for k in ("o", "c", "v", "close", "div")} | {"bars": (z["v"] > 0).sum(1)}
    return ev.data() | {"IEF": ief}, pd.read_pickle(ev.V1.CKPT / "market_QQQ.pkl")


class World:
    """历史＋前向各天，喂给事件引擎。原来的缓存文件不动，只在内存里往后接。"""
    def __init__(self, raws):
        D0, r0 = base()
        new = pd.DatetimeIndex(sorted(raws)).as_unit(D0["days"].unit)
        k = np.asarray(D0["days"] < new[0])
        self.first, self.raws = int(k.sum()), {str(d.date()): raws[str(d.date())] for d in new}
        rs = list(self.raws.values())
        half = np.array([False] + [r["分钟数"] < 390 for r in rs])
        ix = D0["days"][k][-1:].append(new)
        self.acts = rs[-1]["acts"]
        cut = [a for a in self.acts if a["kind"] != "cash_dividends"]
        # shortcut: 前向期间遇到拆股不会自动换算，要先人工处理价格和股数再往下记
        if any(a["symbol"] != "TQQQ" for a in cut):
            raise RuntimeError(f"有拆股，要人工处理：{cut}")
        D = {"days": D0["days"][k].append(new), "half": np.r_[D0["half"][k], half[1:]]}
        for s in SYM:
            x = pd.DataFrame([(*b, r["日期"]) for r in rs for b in r["bars"].get(s, [])], columns=[*"mohlcv", "d"])
            seed = float(D0[s]["c"][k][-1, 389])  # 第一天开盘头几分钟没成交时，要用上一天最后的价
            x = pd.concat([pd.DataFrame([[389, *[seed] * 4, 1.0, str(ix[0].date())]], columns=x.columns), *([x] if len(x) else [])])
            x.index = pd.to_datetime(x.d).dt.tz_localize(NY) + pd.to_timedelta(570 + x.m, unit="m")
            o, c, v, n = (y[1:] for y in ev.grid(x, ix, half))
            div = [sum(a["rate"] for a in self.acts if a["symbol"] == s and a["ex_date"] == r["日期"] and a["kind"] == "cash_dividends") for r in rs]
            add = {"o": o, "c": c, "v": v, "bars": n, "close": [r["official"].get(s, seed) for r in rs], "div": div, "split": np.ones(len(rs))}
            D[s] = {f: np.concatenate([y[k], add[f]]) if isinstance(y, np.ndarray) else y for f, y in D0[s].items()}
            if s == "QQQ":
                prev = np.c_[c[:, :1], c[:, :-1]]
                add |= {f: np.where(np.isnan(w := pd.Series(x[f].to_numpy(), [ev.V1.naive(x.index), x.m]).unstack().reindex(index=new, columns=range(390)).to_numpy()), prev, w) for f in "hl"}
                raw = {f: np.concatenate([r0[f][k], add[f]]) for f in "ohlcv"} | {"bars": np.r_[r0["bars"][k], n], "days": D["days"], "half": D["half"]}
        self.D, self.raw = D, raw
        self.desk = ev.Desk(ev.Sig(raw, D["QQQ"]["close"]), D)

    def at(self, d):
        return self.D["days"].get_loc(pd.Timestamp(d))

    def bump(self, s, i, q):
        """估计市场冲击（bp）＝日波动×√(股数÷当天成交量)。只作参考，不从净值里扣。"""
        r = pd.Series(self.D[s]["close"][max(i - 21, 0):i]).pct_change().std()
        return 1e4 * r * (abs(q) / max(self.D[s]["v"][i].sum(), 1)) ** .5

    def stamp(self, i, m):
        """第 m 分钟走完时，QQQ 最后一根真有成交的分钟线。"""
        x = np.flatnonzero(self.raw["v"][i, :m + 1] > 0)
        return clock(int(x[-1])) if len(x) else ""


# ---------- 三本账 ----------
def seen(d):
    return "已用于研究，不算独立证据" if str(d) <= CFG["已用于研究截至"] else "没看过"


def hold(q):
    return "；".join(f"{s} {n:.0f} 股" for s, n in q.items() if n) or "空"


def shadow(W, name, kw, version):
    """影子账户：从冻结日一口气重放到最新一天。返回每日行、成交行、引擎原表。"""
    T, L = W.desk.run(**kw | {"start": CFG[name]["冻结日"], "end": str(W.D["days"][-1].date()), "money": CFG["起始资金"], "log": True})
    peak = T.盘中最高.cummax().clip(lower=CFG["起始资金"])
    vote, mult = kw.get("w", W.desk.s.w), kw.get("mult", 1.5)
    trades, have, bump = [], dict.fromkeys(SYM, 0.0), dict.fromkeys(T.index, 0.0)
    ends = {}
    for r in L.itertuples():
        i, m = W.at(r.日期), int(r.分钟)
        b = W.bump(r.代码, i, r.股数)
        have[r.代码] = r.持股后
        ends[r.日期] = dict(have)
        bump[r.日期] += abs(r.股数) * r.价 * b / 1e4
        sig = 388 if m == 389 else m - 1 - int(kw.get("delay", 0))
        trades.append({"日期": str(r.日期.date()), "账户": name, "类别": "模型推算", "分钟": f"{m:03d}", "代码": r.代码, "信号产生时间": clock(sig + 1), "行情时间戳": W.stamp(i, sig), "信号用的数据": "QQQ 全市场分钟线（事后取）", "模型_成交时间": clock(m), "模型_股数": r.股数, "模型_理论成交价": r.价, "模型_成交金额": abs(r.股数) * r.价, "模型_滑点": r.滑点, "模型_规费": r.规费, "模型_冲击bp": b, "模型_成交后现金": r.现金后, "模型_成交后持股": r.持股后})
    ends, rows, prev = pd.Series(ends, dtype=object).reindex(T.index).ffill(), [], CFG["起始资金"]
    for d, t in T.iterrows():
        i, gross = W.at(d), t.日内毛利 + t.波段毛利 + t.短债毛利
        rows.append({"日期": str(d.date()), "账户": name, "类别": "模型推算", "版本": version, "净值": t.nav, "日收益": t.r, "毛收益": gross, "净收益": t.nav - prev, "日内毛利": t.日内毛利, "波段毛利": t.波段毛利, "短债毛利": t.短债毛利, "利息": t.利息, "分红": t.分红, "滑点": t.滑点, "规费": t.规费, "估计市场冲击": bump[d], "成交金额": t.日内成交额 + t.波段成交额 + t.短债成交额, "收盘现金": t.nav * (1 - t.收盘波段倍 - t.收盘短债倍), "目标仓位": f"日内满仓 {t.日内满仓等效倍:.2f} 倍；波段 {vote[i] * mult:.2f} 倍" if W.desk.s.full[i] else "半天市不调", "实际仓位": hold(ends[d]) if isinstance(ends[d], dict) else "空", "收盘敞口倍": t.收盘波段倍, "最大敞口倍": t.最大等效倍, "盘中最低": t.盘中最低, "盘中最高": t.盘中最高, "最大盘中回撤": max(1 - t.盘中最低 / peak[d], 0), "是否已被研究看过": seen(d.date())})
        prev = t.nav
    return rows, trades, T


def bot(d):
    f = [v for k, v in sorted(CFG["A"]["冻结版本"].items()) if k <= d][-1]
    spec = importlib.util.spec_from_file_location("frozen_bot", FROZEN / f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.print = lambda *a, **k: None
    return m, f


def replay(W, d, cash, have):
    """当天该怎么做：冻结的机器人原代码，从 A 当天开盘时的真实现金和持股出发，对着分钟行情走一遍。
    只把它的联网函数换成假券商，规则一行不重写。返回每次判断的 (分钟, 日内方向, 波段票)、下的单、每个时刻后的目标持股、日内用哪只、照规则走收盘值多少钱。"""
    mod, _ = bot(d)
    i, have, made, now = W.at(d), dict(have), {}, [0]
    r, main = W.raw, getattr(mod, "TRADE", mod.SYMBOL)

    def call(method, url, body=None):
        nonlocal cash
        if method == "POST":
            s, q = body["symbol"], int(body["qty"]) * (1 if body["side"] == "buy" else -1)
            have[s] += q
            cash -= q * W.D[s]["c"][i, now[0]]
            made[s, now[0]] = made.get((s, now[0]), 0) + q
        elif url.endswith("/account"):
            return {"multiplier": "4"}
        elif url.endswith("/positions"):
            return [{"symbol": s, "qty": str(int(q))} for s, q in have.items()]
        else:
            s = url.split("/snapshot")[0].split("/")[-1]
            return {"latestTrade": {"p": W.D[s]["c"][i, now[0]]}, "dailyBar": {"o": W.D[s]["o"][i, 0]}}

    mod.call, mod.ledger = call, lambda: (cash, have)
    dic = lambda j: {m: tuple(float(r[f][j, m]) for f in "ohlcv") for m in range(390) if r["v"][j, m] > 0}
    today = dic(i)
    past = [dic(j) for j in W.desk.s.mk.ix[W.desk.s.mk.ix < i][-15:]]
    closes = W.D["QQQ"]["close"][max(i - 756, 0):i].tolist()  # 要纯数字：numpy 的真假值相加是“或”，会把票数算少
    size, full, share, looks, goal = mod.leverage(past), None, None, [], {}
    late = (mod.bond_night(d, json.loads((STORE / "calendar.json").read_text())),) if hasattr(mod, "bond_night") else ()  # v4：波段等到 15:59，月末闲钱换国债
    for m in sorted([*ev.DEC, ev.SW, ev.FLAT]):
        now[0] = m = int(m)
        day = {j: b for j, b in today.items() if j <= m}
        if m == ev.FLAT:
            mod.move(0)
            if share is not None:
                mod.rebalance(share, *extra, mod.equity(), *late)
        elif 0 not in day or max(day) < m - 5:  # 机器人原话：行情太旧，这次不动
            continue
        elif m == ev.SW:
            vote = mod.vote(closes + [mod.close_at(day, m)])
            share, extra = vote * mod.SWING_CAP, (mod.leverage([*past, day]),) if hasattr(mod, "BILLS") else ()
            looks.append((m, vote))
            if not late:
                mod.rebalance(share, *extra, mod.equity())
        else:
            if full is None:
                full = mod.full_size(mod.equity(), size) if hasattr(mod, "full_size") else min(mod.equity() * size, mod.room(mod.equity(), mod.SWING)) / day[0][0]
            looks.append((m, mod.target(day, past, m)))
            mod.follow(full, looks[-1][1]) if late else mod.move(round(full * looks[-1][1]))
        goal[m] = dict(have)
    return looks, {k: q for k, q in made.items() if q}, goal, main, cash + sum(q * W.D[s]["close"][i] for s, q in have.items())


def paper(W):
    """A：只按自己下的单（ea- 开头）记账，规则和机器人 ledger() 一样：欠款计息、除息日前拿着的算分红、卖出扣规费。"""
    cash, have, nav, peak, last = float(CFG["起始资金"]), dict.fromkeys(SYM, 0), float(CFG["起始资金"]), float(CFG["起始资金"]), None
    rows, orders, info = [], [], {}
    seven, day_ok, order_ok = read("reconcile").日期.value_counts(), set(read("daily_A").日期), set(read("orders_A").订单号)
    for d, raw in W.raws.items():
        if d < CFG["A"]["冻结日"]:
            continue
        i, (_, version) = W.at(d), bot(d)
        px, close = {s: W.D[s]["c"][i] for s in SYM}, {s: float(W.D[s]["close"][i]) for s in SYM}
        old = {s: float(W.D[s]["close"][i - 1]) for s in SYM}
        it = min(cash, 0) * LOAN / 360 * ((pd.Timestamp(d) - pd.Timestamp(last)).days if last else 0)
        div = sum(have[s] * W.D[s]["div"][i] for s in SYM)
        cash += it + div
        first, look = dict(have), W.desk.s.full[i]
        mine = [o for o in raw["orders"] if ours(o)]
        # 三张表都记全了的旧日子不再重放机器人（最费时间的一步），账照样从头推
        new = seven.get(d, 0) < 7 or d not in day_ok or not {o["id"] for o in mine} <= order_ok
        looks, want, goal, main, model = replay(W, d, cash, have) if look and new else ([], {}, {}, "TQQQ", None if look else cash + sum(have[s] * close[s] for s in SYM))  # 半天市机器人不动，参照就是原样拿着
        path, q, flow, fee, turn, bump, real = np.full(390, cash), {s: np.full(390, float(have[s])) for s in SYM}, dict.fromkeys(SYM, 0.0), 0.0, 0.0, 0.0, {}
        slip = []  # (成交金额, 偏差bp)
        if len(mine) < len(raw["orders"]):
            alarm(d, "别的单子", f"账户里有 {len(raw['orders']) - len(mine)} 张不是机器人下的单，动了同样的基金")
        for o in sorted(mine, key=lambda o: o["filled_at"] or o["submitted_at"]):
            s, side, n = o["symbol"], 1 if o["side"] == "buy" else -1, float(o["filled_qty"] or 0)
            sub = pd.Timestamp(o["submitted_at"]).tz_convert(NY)
            done = pd.Timestamp(o["filled_at"]).tz_convert(NY) if o["filled_at"] else None
            m = sub.hour * 60 + sub.minute - 570
            k = max((x for x in ([*ev.DEC, ev.FLAT] if s == main else [ev.SW, ev.FLAT]) if m - 6 <= x < m), default=None)
            p = float(o["filled_avg_price"]) if n else None
            if n:
                j = int(np.clip(done.hour * 60 + done.minute - 570, 0, 389))
                f = n * p * FEE if side < 0 else 0.0
                cash -= side * n * p + f
                flow[s] -= side * n * p
                fee, turn, have[s] = fee + f, turn + n * p, have[s] + side * n
                path[j:], q[s][j:] = cash, have[s]
                bump += n * p * W.bump(s, i, n) / 1e4
                real[s, k] = real.get((s, k), 0) + side * n
            x = raw["quotes"].get(o["id"]) or {}
            bid, ask = x.get("bp") or None, x.get("ap") or None
            mid = (bid + ask) / 2 if bid and ask else None
            ideal = float(W.D[s]["o"][i, min(k + 1, 389)]) if k is not None else None
            gap = side * (p / mid - 1) * 1e4 if p and mid else None
            if gap is not None:
                slip.append((n * p, gap))
                if abs(gap) > CFG["容差"]["单笔偏差bp"]:
                    alarm(d, "成交偏差大", f"{s} {o['side']} {n:.0f} 股偏差 {gap:.1f}bp")
            if n < float(o["qty"]):
                alarm(d, "没全成交", f"{s} {o['side']} {o['qty']} 股只成交 {n:.0f}，状态 {o['status']}，订单 {o['id']}")
            orders.append({"日期": d, "账户": "A", "版本": version, "订单号": o["id"], "代码": s, "买卖": o["side"], "委托股数": float(o["qty"]),
                           "信号产生时间": clock(k + 1) if k is not None else "", "行情时间戳": W.stamp(i, k) if k is not None else "", "信号用的数据": "QQQ 分钟线；机器人当时最近 15 分钟只有 IEX 的，这里按事后全市场的核",
                           "报价_买一": bid, "报价_卖一": ask, "报价_时间": x.get("t"), "报价_价差bp": (ask - bid) / mid * 1e4 if mid else None,
                           "模拟_提交时间": f"{sub:%H:%M:%S.%f}"[:12], "模拟_成交时间": f"{done:%H:%M:%S.%f}"[:12] if done is not None else "", "模拟_等待秒": (done - sub).total_seconds() if done is not None else None, "模拟_成交价": p, "模拟_成交量": n, "模拟_成交金额": n * p if n else 0.0, "模拟_成交后持股": have[s], "模拟_状态": o["status"],
                           "模型_理论成交价": ideal, "模型_目标持股": goal.get(k, {}).get(s), "模型_规费": n * p * FEE if n and side < 0 else 0.0, "模型_冲击bp": W.bump(s, i, n),
                           "偏差_模拟成交对真实报价中间bp": gap, "偏差_模拟成交对理论价bp": side * (p / ideal - 1) * 1e4 if p and ideal else None, "提醒": WARN})
        v = path + sum(q[s] * px[s] for s in SYM)
        end = cash + sum(have[s] * close[s] for s in SYM)
        lo, hi = min(v.min(), end), max(v.max(), end)
        peak = max(peak, hi)
        pnl = {s: have[s] * close[s] - first[s] * old[s] + flow[s] for s in SYM}
        sig = W.desk.s
        rows.append({"日期": d, "账户": "A", "类别": f"券商模拟成交＋补记的利息规费分红（{WARN}）", "版本": version, "净值": end, "日收益": end / nav - 1, "毛收益": sum(pnl.values()), "净收益": end - nav, "日内毛利": pnl["QQQ"] + pnl["TQQQ"], "波段毛利": pnl["QQQM"], "短债毛利": pnl["SGOV"] + pnl["IEF"], "利息": it, "分红": div, "滑点": "已含在成交价里", "规费": fee, "估计市场冲击": bump, "成交金额": turn, "收盘现金": cash,
                     "目标仓位": (f"日内 {sig.size[i]:.2f} 倍；波段 {sig.w[i] * 1.5:.2f} 倍；收盘 {hold(goal.get(ev.FLAT, have))}" if look else "半天市不调"), "实际仓位": hold(have), "收盘敞口倍": sum(abs(have[s]) * close[s] * TIMES[s] for s in SYM) / end, "最大敞口倍": float((sum(np.abs(q[s]) * px[s] * TIMES[s] for s in SYM) / v).max()), "盘中最低": lo, "盘中最高": hi, "最大盘中回撤": 1 - lo / peak, "是否已被研究看过": seen(d)})
        if have["TQQQ"] or have["QQQ"]:
            alarm(d, "日内没平", f"收盘还剩 {hold({s: have[s] for s in ('QQQ', 'TQQQ')})}")
        if new:
            info[d] = {"looks": looks, "want": want, "real": real, "goal": goal.get(ev.FLAT, first), "have": dict(have), "flow": sum(flow.values()), "slip": slip, "fee": fee, "turn": turn, "r": end / nav - 1, "ref": model / nav - 1 if version >= "daybot_v4" and model else None}
        nav, last = end, d
    return rows, orders, info


def reconcile(W, info, TB):
    """每天七项：一致 / 不一致 / 查不了，差多少。"""
    tol, out = CFG["容差"], []
    for d, x in info.items():
        raw, i, sig = W.raws[d], W.at(d), W.desk.s
        def add(item, left, right, gap, ok, note):
            out.append({"日期": d, "项目": item, "结论": "查不了" if ok is None else "一致" if ok else "不一致", "A": left, "参照": right, "差": gap, "说明": note, "是否已被研究看过": seen(d)})
        ref = {**dict(zip(map(int, ev.DEC), W.desk.way[i])), ev.SW: sig.w[i]}
        bad = [clock(m + 1) for m, y in x["looks"] if abs(y - ref[m]) > 1e-9]
        add("信号", len(x["looks"]), len(ref) if sig.full[i] else 0, len(bad), not bad, "冻结机器人原代码和修正引擎用同一份行情各算一遍，差＝不同的次数" + (f"：{'、'.join(bad[:5])}" if bad else "") + "。机器人当时看到的是 IEX 近况，接口查不到")
        keys = sorted({*x["want"], *x["real"]}, key=str)
        off = [(s, m, x["real"].get((s, m), 0) - x["want"].get((s, m), 0)) for s, m in keys]
        off = [y for y in off if abs(y[2]) > tol["股数"]]
        add("订单", len(x["real"]), len(x["want"]), len(off), not off, "每次判断后该买卖几股和实际成交几股，差＝对不上的次数" + "".join(f"；{s} {clock(m + 1) if m is not None else '不在判断时刻'} 差 {q:+.0f} 股" for s, m, q in off[:6]))
        gap = {s: x["have"][s] - x["goal"][s] for s in SYM}
        add("目标持仓", hold(x["have"]), hold(x["goal"]), sum(map(abs, gap.values())), max(map(abs, gap.values())) <= tol["股数"], "实际收盘持股和冻结规则推出的收盘持股，差＝股数")
        p = raw["positions"]
        gap = None if p is None else sum(abs(p.get(s, 0) - x["have"][s]) for s in SYM)
        add("实际持仓", hold(x["have"]), "" if p is None else hold(p), gap, None if p is None else gap == 0, "按成交推出的持股和券商报的持仓" + ("；持仓接口只给现在的，隔天补记查不了" if p is None else ""))
        mine = {o["id"] for o in raw["orders"] if ours(o)}
        money = sum((-1 if f["side"] == "buy" else 1) * float(f["qty"]) * float(f["price"]) for f in raw["fills"] if f["order_id"] in mine)
        add("资金", x["flow"], money, x["flow"] - money, abs(x["flow"] - money) <= tol["资金美元"], "订单均价算出的当日现金进出和券商逐笔成交流水")
        b = x["ref"] if x["ref"] is not None else TB.r.get(pd.Timestamp(d)) if TB is not None else None  # v4 起和“冻结代码照当天规则走”比，不再和 B+ 比
        add("收益", x["r"], b, None if b is None else x["r"] - b, None if b is None else abs(x["r"] - b) <= tol["单日收益差"], "A 和参照的当日净收益率；参照：12-28 以前是 B，之后是冻结机器人代码按当天行情走出来的（没扣滑点）")
        s = sum(a * g for a, g in x["slip"]) / sum(a for a, _ in x["slip"]) if x["slip"] else None
        plan = ev.CFG["costs"]["bp"]["TQQQ"]
        add("成本", s, plan, None if s is None else s - plan, True if not x["turn"] else None if s is None else abs(s - plan) <= tol["每边成本差bp"], f"每边偏差 bp（模拟成交对当时真实买卖中间价）和引擎假设；{WARN}" + ("" if x["turn"] else "；没有成交"))
        for r in out[-7:]:
            if r["结论"] == "不一致":
                alarm(d, "对账不一致", f"{r['项目']}：差 {r['差']}" + (f"（已知：{CFG['已知原因'][d]}）" if d in CFG["已知原因"] else ""))
    return out


def candidate(desk):
    """C 的参数；没有候选文件或没填冻结日就返回 None。"""
    if not (CFG["C"]["冻结日"] and CAND.exists()):
        return None
    spec = importlib.util.spec_from_file_location("candidate", CAND)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.candidate(desk) | CFG["C"]["参数"]


# ---------- 监控窗口 ----------
def monitor(cal, rf):
    """天数不够的一律 PENDING。周、月要这个周、月的每个交易日都记到了才算。"""
    out, P = [], "PENDING"
    tab = {a: read(f"daily_{a}") for a in "ABC"}
    ret = {a: pd.Series(pd.to_numeric(t.日收益).to_numpy(), pd.to_datetime(t.日期)).sort_index() if len(t) else pd.Series(dtype=float) for a, t in tab.items()}
    days = pd.DatetimeIndex(sorted(cal))
    def row(a, win, need, r, ok, label=""):
        x = {"账户": a, "窗口": win, "期间": label, "状态": "已算" if ok else P, "已有天数": len(r), "需要天数": need, "起": r.index[0].date() if len(r) else "", "止": r.index[-1].date() if len(r) else ""}
        e = np.r_[1, (1 + r).cumprod()]
        long = ok and len(r) >= 30
        other = ret["B"].reindex(r.index)
        x |= {"累计收益": e[-1] - 1 if ok else P, "最大回撤": (1 - e / np.maximum.accumulate(e)).max() if ok else P, "年化波动": r.std() * 252 ** .5 if long else P, "夏普": (y := r - rf.reindex(r.index)).mean() / y.std() * 252 ** .5 if long and r.std() > 0 else P,
              "比B多": e[-1] - (1 + other).prod() if ok and a != "B" and other.notna().all() else P if a != "B" else ""}
        x["其中已用于研究的天数"] = sum(str(d.date()) <= CFG["已用于研究截至"] for d in r.index)
        out.append(x)
    for a, r in ret.items():
        note = "还没有候选" if a == "C" and not (CFG["C"]["冻结日"] and CAND.exists()) else ""
        row(a, "每日", 1, r[-1:], len(r) > 0, note)
        for win, code in (("每周", lambda t: t.strftime("%G-W%V")), ("每月", lambda t: t.strftime("%Y-%m"))):
            for g in sorted({code(t) for t in r.index}) or [""]:
                whole = days[[code(t) == g for t in days]]
                got = r[[code(t) == g for t in r.index]]
                row(a, win, len(whole), got, bool(len(whole)) and whole.isin(got.index).all(), g or note)
        for n in (30, 60, 120, 252):
            row(a, f"滚动{n}日", n, r[-n:], len(r) >= n, note)
    save("monitor", pd.DataFrame(out))
    return pd.DataFrame(out)


# ---------- 每天跑一次 ----------
def main(now=None):
    now, ALARM[:] = now or datetime.now(NY), []
    today, first = now.date(), pd.Timestamp(ev.END).date() + timedelta(days=1)
    last = today if now.hour * 60 + now.minute >= 16 * 60 + 20 else today - timedelta(days=1)
    if last < first:
        return print("还没有可以记的日子：当天的要等纽约时间 16:20 以后")
    OUT.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    lock = open(STORE / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 两个程序同时写会互相盖掉
    known, marks, raws, cal = read("days"), [], {}, None
    done = dict(zip(known.日期, known.get("状态", [])))
    def mark(d, kind, state, text):
        marks.append({"日期": str(d), "分类": kind, "状态": state, "说明": text, "记录时间": f"{datetime.now(NY):%Y-%m-%d %H:%M:%S}", "是否已被研究看过": seen(d)})
        if kind != "正常":
            alarm(d, kind, text + (f"（{now:%m-%d %H:%M} 这次没补上）" if state == "待补" else ""))
    todo = [d.date() for d in pd.bdate_range(first, last)]
    try:
        cal = calendar(first, today)
        atomic(STORE / "calendar.json", json.dumps(cal))
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:
        d = next((x for x in todo if done.get(str(x)) != "已记录"), last)
        mark(d, "网络故障", "待补", f"交易日历取不到：{str(e)[:120]}")
        todo = []
    quoted = set(read("orders_A").get("订单号", []))
    for d in todo:
        if str(d) not in cal:
            mark(d, "休市", "已记录", "交易所休市")
            continue
        raw, fresh = load(d), False
        if raw is None:
            fresh = True
            try:
                raw = pull(d, cal[str(d)], today, quoted)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:
                mark(d, "网络故障", "待补", f"取数失败，后面的日子等它补上再记：{str(e)[:120]}")
                break
        kind, ok, text = classify(raw, raw["取于"][:10] > str(d))
        if not ok:
            mark(d, kind, "待补", text)
            break
        if fresh:
            atomic(STORE / f"{d}.json", json.dumps(raw, ensure_ascii=False))
        raws[str(d)] = raw
        mark(d, kind, "已记录", text)
    if raws:
        try:
            W, lots, TB = World(raws), [], None
            for a, kw in (("B", CFG["B"]["参数"]), ("C", None)):
                try:
                    kw = candidate(W.desk) if a == "C" else kw
                    if kw is None or CFG[a]["冻结日"] > max(raws):
                        continue
                    src = b"".join(f.read_bytes() for f in ([ev.HERE / "scripts/ev.py"] + ([CAND] if a == "C" else []))) + json.dumps(CFG[a]["参数"]).encode()
                    rows, trades, T = shadow(W, a, kw, hashlib.sha256(src).hexdigest()[:10])
                    TB = T if a == "B" else TB
                    put(f"daily_{a}", rows, "净值")
                    lots += trades
                except Exception as e:  # 候选出错不能拖累 A、B
                    if a == "B":
                        raise
                    alarm(max(raws), "候选出错", f"{type(e).__name__}: {str(e)[:150]}")
            put("trades_model", lots)
            rows, orders, info = paper(W)
            put("orders_A", orders)
            put("daily_A", rows, "净值")
            put("reconcile", reconcile(W, info, TB))
        except Exception as e:
            alarm(max(raws), "计算出错", f"{type(e).__name__}: {str(e)[:200]}")
            put("anomalies", ALARM)
            raise
    # 最后才写“已记录”：断在前面，下次照样全部重算补齐
    keep = known[known.get("状态", pd.Series(dtype=str)) == "已记录"] if len(known) else known
    more = [m for m in marks if m["日期"] not in set(keep.日期)]
    if more:
        save("days", pd.concat([keep, pd.DataFrame(more)], ignore_index=True).sort_values("日期"))
    if cal and raws:
        m = monitor(cal, W.desk.rf)
        print(m[m.窗口.isin(["每日", "滚动30日"])].to_string(index=False))
    put("anomalies", ALARM)
    wait = [m for m in marks if m["状态"] == "待补"]
    print(f"已记到 {max(raws, default='（无）')}" + "".join(f"；{m['日期']} 待补：{m['分类']} {m['说明']}" for m in wait))


if __name__ == "__main__":
    main()
