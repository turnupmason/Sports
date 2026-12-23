"""第 9 项（二）：判断当刻存档，和“每天算哪一类”。只是离线工具，没有接到正在跑的模拟盘上。
存档一行＝一次判断，当场写，只许追加；补写、重复、缺字段都直接报错。收盘后的重放放在另一个文件，永远不能顶替当场的记录。
python3 forward_status.py   按现有记录数一遍，写 results/forward_days.csv、forward_day_counts.csv"""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

NEED = ("版本", "规则版本", "日期", "目标时刻", "记录时间", "数据来源", "行情时间戳", "输入", "判断", "判断前持仓", "目标持仓", "净值", "看得到的报价", "到达后首个报价")
TIMES = [f"{(599 + 5 * i + 1) // 60:02d}:{(599 + 5 * i + 1) % 60:02d}" for i in range(72)] + ["15:51", "15:59"]
LATE = 120  # 秒。超过就不算当场


class Refuse(ValueError):
    pass


def record(path, row):
    """当场存一次判断。报价可以是 None（没有就写没有），字段不能少。"""
    if lack := [k for k in NEED if k not in row]:
        raise Refuse(f"缺字段 {lack}")
    at = pd.Timestamp(f"{row['日期']} {row['目标时刻']}", tz="America/New_York")
    wait = (pd.Timestamp(row["记录时间"]) - at).total_seconds()
    if not 0 <= wait <= LATE:
        raise Refuse(f"{row['目标时刻']} 的判断晚了 {wait:.0f} 秒才写，不算当场")
    if any((r["版本"], r["日期"], r["目标时刻"]) == (row["版本"], row["日期"], row["目标时刻"]) for r in read(path)):
        raise Refuse(f"{row['版本']} {row['日期']} {row['目标时刻']} 已经记过，是不是开了两个")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "来源": "当场"}, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x] if p.exists() else []


def judge(day, rows, orders=None, broker=None, book=None, faults=(), replay=False, versions=("B", "C", "D", "F"), money=None):
    """一个交易日归类。rows：当场存档；orders：券商订单 [{"状态":…}]，None＝没拿到；broker、book：券商持仓、账本持仓，None＝没拿到；replay：有没有收盘后重放。
    重放只记“有”，不改变其他任何一格。没有数据一律是 False 加原因，不会算通过。"""
    mine = [r for r in rows if r["日期"] == day and r.get("来源") == "当场"]
    why = list(faults)
    done = {}
    for v in versions:
        got = {r["目标时刻"] for r in mine if r["版本"] == v}
        done[v] = got >= set(TIMES)
        if not done[v]:
            why.append(f"{v} 当场记录 {len(got & set(TIMES))}/{len(TIMES)}")
    quote = bool(mine) and all(r["看得到的报价"] and r["到达后首个报价"] for r in mine)
    if not quote:
        why.append("有判断没存到报价" if mine else "没有当场报价")
    same = money is not None and len({round(money.get(v, float("nan")), 2) for v in versions}) == 1
    end = {"全部成交", "已撤", "被拒", "过期"}
    fills = orders is not None and all(o["状态"] in end for o in orders)
    if orders is None:
        why.append("没拿到券商订单")
    elif not fills:
        why.append("有单子不知道最后怎样")
    match = broker is not None and broker == book
    if not match:
        why.append("对账没拿到数据" if broker is None or book is None else "券商持仓和账本对不上")
    whole = all(done.values())
    bad = bool(faults) or not whole or not quote or not fills or not match
    return {"日期": day, "市场交易日": True, "当场判断完整": whole, "各版本可配对": whole and same, "模拟成交可核对": fills and match, "故障或缺数据": bad, "只有事后重算": bool(replay) and not mine, "有事后重算": bool(replay), "原因": "；".join(why)}


def count(days):
    """六类分开数。故障日留在分母里。"""
    t = pd.DataFrame(days)
    n = len(t)
    c = {k: int(t[k].sum()) for k in ("市场交易日", "当场判断完整", "各版本可配对", "模拟成交可核对", "故障或缺数据", "只有事后重算")}
    return c | {"故障率": c["故障或缺数据"] / n, "故障率分母": n}


def nav(days, real):
    """连续净值：每个市场交易日都在。real：{日期: 券商净值}。故障日有真实净值就用真实的；没有就写缺，不许拿重放顶上，也不许跳过这天。"""
    return pd.DataFrame([{"日期": d["日期"], "净值": real.get(d["日期"]), "备注": ("故障日，照样算进来" if d["故障或缺数据"] else "") if d["日期"] in real else "缺真实净值，待补"} for d in days])


def rule_version(*files):
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()[:12]


if __name__ == "__main__":
    import boot
    P2, P3 = boot.ROOT / "strategy_research_phase2/Forward_Testing/records", boot.P3 / "Forward_Testing/records"
    o = pd.read_csv(P2 / "orders_A.csv")
    sig = pd.read_csv(P3 / "signals_diff.csv")
    rec = pd.read_csv(P2 / "reconcile.csv")
    out = []
    for d in sorted(set(o.日期) | set(sig.日期)):
        x, s = o[o.日期 == d], sig[sig.日期 == d]
        hold = rec[(rec.日期 == d) & (rec.项目 == "实际持仓")].iloc[0]
        r = judge(d, [], [{"状态": {"filled": "全部成交", "canceled": "已撤", "rejected": "被拒", "expired": "过期"}.get(k, "不明")} for k in x.模拟_状态], hold.A, hold.参照,
                  faults=[f"旧机器人日志里有 {int(s.实时_目标.notna().sum())} 次当时判断，但没存输入、报价、净值", "当天重启过 3 次", f"信号和重放不同 {int((s.结论 != '一致').sum())} 次（同一件事）"], replay=True)
        out.append(r | {"说明": "正式配对从 2026-12-28 起，这天不算"})
    boot.save(pd.DataFrame(out), "forward_days")
    c = count(out)
    print(boot.save(pd.DataFrame([c | {"正式配对日（2026-12-28 起）": 0, "说明": "只有 2026-12-23 一天；2026-12-24 是半天市，不做"}]), "forward_day_counts").T.to_string())
    print(pd.DataFrame(out).T.to_string())
