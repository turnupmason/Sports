"""对账程序（strategy_research_phase2/Forward_Testing/forward.py）的两处毛病，2026-12-24 在副本里查出、修好、测过，还没放进正式目录：
① 12-23 的存档没有后来才加的 IEF，一读就报错，换新组合以后头一份日报（12-28 收盘后）会断在这里；
② 半天市机器人不动，收益的参照却拿 B 的，会误报。
python3 fix_forward.py <目录>；改完把 phase3_review/config/approved_changes.json 里两个文件的指纹一起换掉（脚本会做）。"""
import hashlib
import json
import sys
from pathlib import Path
R = Path(sys.argv[1]).resolve()


def edit(f, *pairs):
    p = R / f; t = p.read_text()
    for a, b in pairs:
        assert t.count(a) == 1, (f, t.count(a), a[:90]); t = t.replace(a, b)
    p.write_text(t)


edit("strategy_research_phase2/Forward_Testing/forward.py",
     ('has = raw["分钟数"], {s: {r[0] for r in raw["bars"][s]} for s in SYM}\n    lost = [s for s in SYM if', 'has = raw["分钟数"], {s: {r[0] for r in raw["bars"][s]} for s in SYM if s in raw["bars"]}  # 换版后才加的基金，以前存的那几天没有\n    lost = [s for s in has if'),
     ('set().union(*(has[x] for x in SYM if x != s))', 'set().union(*(has[x] for x in has if x != s))'),
     ('columns=x.columns), x])\n', 'columns=x.columns), *([x] if len(x) else [])])\n'),
     ('        px, close = {s: W.D[s]["c"][i] for s in SYM}, raw["official"]\n', '        px, close = {s: W.D[s]["c"][i] for s in SYM}, {s: float(W.D[s]["close"][i]) for s in SYM}\n'),
     ('if look and new else ([], {}, {}, "TQQQ", None)\n', 'if look and new else ([], {}, {}, "TQQQ", None if look else cash + sum(have[s] * close[s] for s in SYM))  # 半天市机器人不动，参照就是原样拿着\n'))
edit("strategy_research_phase2/Tests/test_forward.py",
     ('def test_crash_leaves_a_note(world, monkeypatch):', '''def test_old_day_without_a_fund_added_later(world):
    """换版以前存的那天没有后来才加的基金（2026-12-23 就没有 IEF）：照样读得出来、接着记，账不变。"""
    world.asked.clear()
    go(world, DAYS[0])
    f = F.STORE / f"{DAYS[0]}.json"
    raw = json.loads(f.read_text())
    before = F.read("daily_A").净值[0]
    for k in ("bars", "official"):
        del raw[k]["IEF"]
    f.write_text(json.dumps(raw))
    go(world, DAYS[1])
    r = F.read("daily_A")
    assert list(r.日期) == DAYS[:2] and r.净值[0] == before and not F.read("anomalies").类别.isin(["计算出错", "重算和旧记录不同"]).any()


def test_half_day_reference_is_just_holding(world):
    """半天市机器人不动：收益的参照是原样拿着，不是 B 的收益。"""
    F.CFG["A"]["冻结版本"] = {DAYS[0]: "daybot_v4.py"}
    world.orders = [order(DAYS[0], 389, "QQQM", 30, world.close["QQQM"][pd.Timestamp(DAYS[0])])]
    for d in DAYS[:2]:
        go(world, d)
    r = F.read("reconcile").set_index(["日期", "项目"]).loc[(DAYS[1], "收益")]
    assert r.结论 == "一致" and float(r.A) and abs(float(r.A) - float(r.参照)) < 1e-12


def test_crash_leaves_a_note(world, monkeypatch):'''))
f = R / "phase3_review/config/approved_changes.json"
j = json.loads(f.read_text())
j["为什么"] += "。2026-12-24 修对账程序：读得了换版以前的存档；半天市参照改成原样拿着"
for x in ("strategy_research_phase2/Forward_Testing/forward.py", "strategy_research_phase2/Tests/test_forward.py"):
    j["文件"][x] = hashlib.sha256((R / x).read_bytes()).hexdigest()
f.write_text(json.dumps(j, ensure_ascii=False, indent=1) + "\n")
