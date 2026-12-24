"""影子账和回测引擎用同一份历史逐单对，再试断电重开。python3 -m pytest forward_live"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recorder as R  # noqa

sys.path.insert(0, str(R.ROOT / "strategy_research_phase2/scripts"))
import ev  # noqa

DESK = ev.Desk()
R.pd_time = lambda x: R.S.pd.Timestamp(x, tz="America/New_York").to_pydatetime()
if "IEF" in R.SYM:  # 第二版多一只国债，行情从第五阶段的引擎拿
    sys.path.insert(0, str(R.ROOT / "strategy_research_phase5/scripts"))
    import acct  # noqa
    o_, c_, _, cl_, dv_, _ = (x[0] for x in acct.E.block(("IEF",)))
    DESK.D["IEF"] = {"o": o_, "c": c_, "close": cl_, "div": dv_}
BP, A, Z = 1.5, "2024-01-02", "2026-12-22"


def replay(name, a=A, z=Z):
    D, s, b, out, navs = DESK.D, DESK.s, R.Book(name), [], []
    k = np.flatnonzero((DESK.days >= a) & (DESK.days <= z))
    for n, i in enumerate(k):
        if n:
            b.night(int(DESK.gap[i]), {x: D[x]["div"][i] for x in ("QQQM", "SGOV")})
        if s.full[i]:
            for m in sorted([*ev.DEC, 380, 388]):
                px = {x: D[x]["c"][i, m] for x in R.SYM}
                ask = lambda x, side: D[x]["o"][i, m + 1] * (1 + side * BP * 1e-4)
                if m == 380:
                    share, nxt = s.w[i] * R.SWING, s.nxt[i]
                    done = b.rebalance(share, nxt, px, ask)
                elif m == 388:
                    done = b.fill(R.RULES[name][0], -b.have[R.RULES[name][0]], ask) + b.rebalance(share, nxt, px, ask)
                else:
                    if b.full is None:
                        b.size(px, D[R.RULES[name][0]]["o"][i, 0], s.size[i])
                    if DESK.stale[i, m]:
                        continue
                    done = b.fill(R.RULES[name][0], b.intraday(DESK.way[i, (m - 29) // 5]), ask)
                out += [(i, m + 1, x, q) for x, q, _ in done]
        navs.append(b.nav({x: D[x]["close"][i] for x in R.SYM}))
    return out, navs


@pytest.mark.parametrize("name,kw", [("B", {}), ("C", {"thr": .4}), ("D", {"thr": .4, "trade": "QQQ"})])
def test_same_orders_and_money_as_engine(name, kw):
    T, L = DESK.run(**kw, bp=BP, start=A, end=Z, money=R.MONEY, log=True)
    want = [(DESK.days.get_loc(d), int(m), s, int(q)) for d, m, s, q in zip(L.日期, L.分钟, L.代码, L.股数)]
    got, navs = replay(name)
    assert len(got) > 500 and got == want
    assert np.abs(np.array(navs) / T.nav.to_numpy() - 1).max() < 1e-5  # 只差在规费按含滑点的价收


def test_never_places_orders():
    src = Path(R.__file__).read_text()
    assert '"POST"' not in src and '"DELETE"' not in src and "bot.order" not in src and "bot.move" not in src


def test_restart_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "BOOKS", tmp_path)
    now = R.datetime.now(R.bot.NY)
    slot = f"{now:%H:%M}"
    q = {s: {"买一": 9.99, "卖一": 10.0, "时刻": "x"} for s in R.SYM}
    b = R.Book("B")
    b.full = 100.0
    done = b.fill("TQQQ", 50, lambda s, side: 10.0)
    R.note(b, str(now.date()), slot, "x", .5, 50, {}, done, dict.fromkeys(R.SYM, 10.0), q, q, {"满仓股数": 100.0}, "v")
    books, last = R.restore(str(now.date()))
    assert (books["B"].cash, books["B"].have["TQQQ"], books["B"].full, last) == (9500.0, 50, 100.0, str(now.date()))
    assert books["C"].cash == R.MONEY
    with pytest.raises(R.S.Refuse):  # 同一时刻不能记两次
        R.note(b, str(now.date()), slot, "x", .5, 50, {}, done, dict.fromkeys(R.SYM, 10.0), q, q, {}, "v")


def test_monthly_two_to_one_without_borrowing():
    b = R.Book("F")
    b.monthly({"QQQ": 678.0, "SGOV": 100.33}, lambda s, side: {"QQQ": 678.1, "SGOV": 100.34}[s])
    assert b.have["QQQ"] == 10 and b.have["SGOV"] in (32, 33) and b.cash >= 0


def fake_day(monkeypatch, tmp_path, day, start, crash=None):
    """用假时钟把 main() 整天跑一遍，行情是历史的。crash：到这一刻就断。"""
    raw = ev.pickle.loads((ev.V1.CKPT / "market_QQQ.pkl").read_bytes())
    i, D = DESK.days.get_loc(day), DESK.D
    clock = [R.pd_time(f"{day} {start}")]

    class Clock(R.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]

    def sleep(s):
        clock[0] += R.timedelta(seconds=s)
        if crash and f"{clock[0]:%H:%M}" >= crash:
            raise KeyboardInterrupt

    def bars(j, upto=389):
        return {m: tuple(float(raw[k][j, m]) for k in "ohlcv") for m in range(upto + 1) if raw["v"][j, m] > 0}

    def look():
        m = min((clock[0].hour * 60 + clock[0].minute) - 570, 389)
        px = {s: float(D[s]["c"][i, m - 1]) for s in R.SYM}
        return px, {s: {"买一": float(D[s]["o"][i, m]), "卖一": float(D[s]["o"][i, m]), "时刻": "x"} for s in R.SYM}, {s: (float(D[s]["o"][i, 0]), day) for s in R.SYM}
    monkeypatch.setattr(R, "datetime", Clock)
    monkeypatch.setattr(R.time, "sleep", sleep)
    monkeypatch.setattr(R, "look", look)
    monkeypatch.setattr(R, "START", "2026-12-15")
    monkeypatch.setattr(R, "BOOKS", tmp_path)
    monkeypatch.setattr(R, "pays", lambda d: {})
    monkeypatch.setattr(R.bot, "call", lambda m, u: [{"date": str(d.date()), "close": "16:00" if DESK.s.full[DESK.days.get_loc(d)] else "13:00"} for d in DESK.days[i - 28:i + 1]])
    monkeypatch.setattr(R.bot, "bars", lambda a, b, feed: {DESK.days[j].date(): bars(j) for j in range(i - 27, i)})
    monkeypatch.setattr(R.bot, "today_bars", lambda o, n: bars(i, (n.hour * 60 + n.minute) - 571))
    monkeypatch.setattr(R.bot, "closes", lambda n: [float(x) for x in DESK.D["QQQ"]["close"][i - 750:i]])
    try:
        R.main()
    except KeyboardInterrupt:
        pass
    return R.S.read(tmp_path / f"{day}.jsonl")


def test_whole_days_with_a_crash_match_engine(tmp_path, monkeypatch):
    fake_day(monkeypatch, tmp_path, "2026-12-15", "09:24")
    fake_day(monkeypatch, tmp_path, "2026-12-16", "09:24", crash="13:07")
    rows = fake_day(monkeypatch, tmp_path, "2026-12-16", "13:08")
    assert len(rows) == len(R.RULES) * 74
    j = R.S.judge("2026-12-16", rows, [], "空", "空", versions=tuple(R.RULES), money=dict.fromkeys(R.RULES, 1e4))
    assert j["当场判断完整"] and j["各版本可配对"] and not j["故障或缺数据"], j["原因"]
    for v, kw in {"B": {}, "C": {"thr": .4}, "D": {"thr": .4, "trade": "QQQ"}}.items():
        T = DESK.run(**kw, bp=0, start="2026-12-15", end="2026-12-16", money=1e4)
        x = [r for r in rows if r["版本"] == v][-1]
        book = R.Book(v, x["现金后"], x["持股后"])
        assert abs(book.nav({s: DESK.D[s]["close"][DESK.days.get_loc("2026-12-16")] for s in R.SYM}) - T.nav.iloc[-1]) < 5, v  # 一天两单的零头：报价取整、判断时的价
    f = [r for r in R.S.read(tmp_path / "2026-12-15.jsonl") + rows if r["版本"] == "F" and r["成交"]]
    assert len(f) == 1 and f[0]["目标时刻"] == "15:51"
