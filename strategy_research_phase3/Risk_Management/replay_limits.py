"""13 条限制放进历史回放：各触发多少次、真拦下来要付出多少、敞口降多少。写 ../Raw_Results/risk_limits.csv（13 条逐项）和 risk_limits_replay.csv（每次回放的原始数）。
引擎用第二阶段冻结的 ev.py，一行不改：在内存里取出 walk() 的源码，只在“成交之前”插一段检查。全部不拦时必须和原引擎逐分钱相同（有断言）。
python3 replay_limits.py   约 1 分钟，单核"""
import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import json  # noqa

import numpy as np  # noqa
import pandas as pd  # noqa

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Raw_Results"
P2 = HERE.parents[1] / "strategy_research_phase2"
sys.path.insert(0, str(P2 / "scripts"))
import ev  # noqa

BP = json.loads((P2 / "Raw_Results/s1_quotes_bp.json").read_text())
CFG = json.loads((P2 / "Risk_Management/risk_config.json").read_text())["limits"]
REC = json.loads((HERE / "recommended_risk_config.json").read_text())["limits"]
NAMES = ["max_order_equity", "max_orders_per_day", "max_exposure", "margin_use", "buying_power", "day_loss", "day_gain", "bars_behind_minutes", "bars_missing_minutes", "quote_age_seconds"]

# 只拦开仓、加仓、反手的后一半；减仓和平仓不进这段。和 daybot_v3.gate() 用同样的算式，价格用下单那一刻看得到的（上一分钟收盘）
GATE = """
                    if abs(d) > 1e-9:
                        p0, p1, p2 = cI[i, m - 1], cS[i, m - 1], cB[i, m - 1]
                        M = cash + qI * p0 + qS * p1 + qB * p2
                        pp = p0 if sym == 0 else p1 if sym == 1 else p2
                        flip = tgt * now < 0
                        base = 0.0 if flip else now  # 机器人反手分两张单，先过零
                        cnt[i] += 1.0 if flip else 0.0
                        opening = not (abs(tgt) < abs(now) and tgt * now >= 0)
                        if opening:
                            up = 1.03 if tgt < 0 else 1.0
                            a0, a1, a2 = (tgt if sym == 0 else qI), (tgt if sym == 1 else qS), (tgt if sym == 2 else qB)
                            r0 = .75 if a0 > 0 else .9
                            use = (abs(a0) * p0 * (up if sym == 0 else 1.0) * r0 + .5 * a1 * p1 + .5 * a2 * p2) / M
                            held_ = ((0.0 if flip and sym == 0 else abs(qI)) * p0 * (.75 if qI > 0 else .9) + .5 * qS * p1 + .5 * qB * p2) / M
                            step_ = abs(tgt - base) * pp * up * (r0 if sym == 0 else .5) / M
                            x = (abs(tgt - base) * pp * up / M, cnt[i] + 1, (abs(a0) * p0 * times + a1 * p1) / M, use, step_ / max(1 - held_, 1e-9), 1 - M / nav, M / nav - 1, bad[0, sym, i, m], bad[1, sym, i, m], bad[2, sym, i, m])
                            block = False
                            for q in range(10):
                                most_[q] = max(most_[q], x[q])
                                if x[q] > lim[q]:
                                    hit[q, i] += 1
                                    block = block or on[q] > 0
                            opens[i] += 1
                            if block:
                                stopped[i] += 1
                                tgt = base if not flip else 0.0
                                d = tgt - now
                        if abs(d) > 1e-9 and not (flip and tgt == 0.0):
                            cnt[i] += 1.0
"""
src = inspect.getsource(ev.walk)
for a, b in ((", nlog):\n", ", nlog, lim, on, bad, cnt, hit, opens, stopped, most_):\n"),
             ("                    if abs(d) < 1e-9:\n                        continue\n", GATE + "                    if abs(d) < 1e-9:\n                        continue\n")):
    assert src.count(a) == 1, a
    src = src.replace(a, b)
space = {"np": np, "nb": ev.nb}
exec(src.replace("cache=True", ""), space)
walk = space["walk"]


def masks(D, k):
    """下单那一刻（第 m 分钟过 3 秒）往回看：QQQ 晚几分钟、缺几根，要买的那只整整几秒没成交（只有成交，没有报价，所以是上限）。"""
    past = lambda v: np.arange(390) - 1 - np.c_[np.full(len(v), -1), np.maximum.accumulate(np.where(v > 0, np.arange(390), -1), 1)[:, :-1]]
    q = D["QQQ"]["v"][k]
    miss = np.c_[np.zeros(len(q)), np.cumsum(q <= 0, 1)[:, :-1]]
    out = np.zeros((3, 3, len(q), 390))
    out[0], out[1] = past(q), miss
    for j, s in enumerate(("TQQQ", "QQQM", "SGOV")):
        out[2, j] = past(D[s]["v"][k]) * 60 / CFG["quote_age_seconds"]["value"][s]  # 1 = 正好到阈值
        out[2, j][: D[s].get("first", 0) - int(np.argmax(k)) if "first" in D[s] else 0] = 0  # 上市前是代理价，不算
    return out


desk = ev.Desk()
K = np.asarray((desk.days >= ev.START) & (desk.days <= ev.END))
BAD = masks(desk.D, K)
FULL = desk.s.full[K]
original = ev.walk


def full_margin():
    """TQQQ 按 100% 保证金算的 walk()。"""
    s = src
    for a, b in (("r0 = .75 if a0 > 0 else .9", "r0 = 1.0"), ("(.75 if qI > 0 else .9)", "1.0")):
        assert s.count(a) == 1
        s = s.replace(a, b)
    box = {"np": np, "nb": ev.nb}
    exec(s.replace("cache=True", ""), box)
    return box["walk"]


def play(thr, on=(), walk=walk, **limits):
    """返回（每日账、每条限制每天触发几次、开仓次数、被拦次数、每个量的历史最大值）"""
    n = int(K.sum())
    lim = np.array([limits.get(k, 1.0 if k == "quote_age_seconds" else CFG[k]["value"]) for k in NAMES], float)
    lim[1] += 1e-9  # 已有 45 单时拦第 46 单
    cnt, hit, opens, stopped, top = np.zeros(n), np.zeros((10, n)), np.zeros(n), np.zeros(n), np.zeros(10)
    ev.walk = lambda *a: walk(*a, lim, np.array([float(k in on) for k in NAMES]), BAD, cnt, hit, opens, stopped, top)
    try:
        T = desk.run(thr=thr, bp=BP)
    finally:
        ev.walk = original
    return T, pd.DataFrame(hit.T, T.index, NAMES), opens, stopped, top, cnt


def line(T, base=None):
    s = ev.stats(T.r, desk.rf, T)
    return {"年化%": s["年化"] * 100, "回撤%": s["回撤"] * 100, "夏普": s["夏普"], "最差一天%": T.r.min() * 100, "最高等效敞口": T.最大等效倍.max(), "超1.9倍天数": int((T.最大等效倍 > 1.9).sum()), "超2倍天数": int((T.最大等效倍 > 2).sum()), "超2.2倍天数": int((T.最大等效倍 > 2.2).sum()), "收盘最高": T.收盘波段倍.max()}


NO = "算不了"
# 每条：误触发怎么看、启用后的好处、什么时候要人工
WORDS = {
    "clock_skew_seconds": ("算不了：没有本机钟和券商钟的历史记录。安全版已扣掉查询耗时，网慢不会误报", "历史量化不了。防两件事：用到没走完的那根线；误了 15:59 平仓", "报一次就校时；差 30 秒以上当天别跑"),
    "bars_behind_minutes": ("全市场历史行情里 0 天；实盘用的 IEX 会不会晚，没有数据", "历史 0。防照旧价开仓", "连续 3 个判断点触发，或 15:30 后还没好，人工决定要不要先平"),
    "bars_missing_minutes": ("{fb}：触发的 4 天里 3 天是 2020 年 3 月真熔断，1 天（2016-02-02）是数据源缺 9 分钟", "没有：拦掉的都是能做的单", "没停牌却缺 5 根以上，核对行情源"),
    "daily_bars_missing_days": ("0/{n} 天，95% 上限约 {ub:.2%}。取日线的接口含不含昨天没证实，若不含会天天触发", "历史 0。防波段投票少看一天", "触发就人工核对昨天收盘价"),
    "quote_age_seconds": ("{fq} 天，全是 SGOV 上市头一年多成交稀（2020-09 至 2022-01），不是停牌。按成交算，没算报价，是上限", "没有：拦掉的只是买短债", "TQQQ 触发就去看是不是停牌；15:50 后停牌要人工盯到收盘"),
    "asset_status": ("算不了：没有逐日可借记录", "历史量化不了。少一次拒单；券商本来也会拒", "TQQQ 变成难借：日内做空那一半做不了，要决定停不停"),
    "max_order_equity": ("0/{n} 天，95% 上限约 {ub:.2%}", "历史 0。防股数算错", "触发就停，一定是哪里算错了"),
    "max_orders_per_day": ("0/{n} 天，95% 上限约 {ub:.2%}。模拟盘约一成单子部分成交会多出单数，没算进去", "历史 0。防反复下单", "触发就停，看订单流水"),
    "max_exposure": ("原值 2.45：0 天。建议值 1.95：B+ {e0} 天、A2 {e1} 天（约 3.5%），都是真超，不算误报", "最高敞口 B+ {m0:.2f}→{r0:.2f}、A2 {m1:.2f}→{r1:.2f}；超 2 倍的日子 {t0}→{u0}、{t1}→{u1}。回撤没变（{d0:.2f}%→{v0:.2f}%）", "收盘后敞口仍超 2 倍要人工减（这条只管下单，管不了涨出来的）"),
    "margin_use": ("0/{n} 天，95% 上限约 {ub:.2%}。若 TQQQ 收 100% 保证金，B+ 会有 {h0} 天、A2 {h1} 天", "历史 0。防拒单和追缴", "触发就核对 /v2/assets 的保证金比例"),
    "buying_power": ("近似 0/{n} 天：券商购买力没有历史，用“净值减已占保证金”代替", "历史 0。券商本来也会拒，先拦少一次拒单", "触发就核对账户里是不是有别的持仓或挂单"),
    "day_loss": ("0/{n} 天，95% 上限约 {ub:.2%}", "历史 0。防真崩盘时继续加仓、防账算错；坏处是大跌日的空单也会被拦", "触发当天就要人工看账，决定第二天跑不跑"),
    "day_gain": ("0/{n} 天，95% 上限约 {ub:.2%}。但历史最高 12.9%，离原值 13% 太近", "历史 0。防拆股没换算这类账算错把仓位放大", "触发就核对持仓、拆股、分红"),
}


def table(got):
    """13 条逐项。能回放的填真数，不能的写明为什么。"""
    b, a, n = got["B+"], got["A2"], int(FULL.sum())
    x = "只开 max_exposure=1.95"
    f = dict(n=n, ub=1 - .05 ** (1 / n), fb=f"1/{n} 天", fq=f"{int((b['hit'].quote_age_seconds > 0).sum())}/{n}", e0=b[x]["被拦天数"], e1=a[x]["被拦天数"], m0=b["base"]["最高等效敞口"], m1=a["base"]["最高等效敞口"], r0=b[x]["最高等效敞口"], r1=a[x]["最高等效敞口"],
             t0=b["base"]["超2倍天数"], t1=a["base"]["超2倍天数"], u0=b[x]["超2倍天数"], u1=a[x]["超2倍天数"], d0=b["base"]["回撤%"], v0=b[x]["回撤%"], h0=b["h100"], h1=a["h100"])
    out = []
    for k, c in CFG.items():
        r, (wrong, good, man) = REC[k], WORDS[k]
        row = {"限制": k, "当前阈值": json.dumps(c["value"]), "当前启用": "否", "阈值依据（第二阶段原文）": c["why"]}
        for tag, g in (("B+", b), ("A2", a)):
            if k in NAMES:
                h = g["hit"][k]
                row |= {f"{tag} 历史触发": f"{int(h.sum())} 单／{int((h > 0).sum())} 天", f"{tag} 历史最大值": round(g["top"][k], 3)}
                off = 0.0 if not h.sum() else -g[f"只开 {k}"]["年化差百分点"]
                row |= {f"{tag} 按当前阈值启用的年化损失（百分点）": round(off, 3) + 0.0}
            else:
                zero = k == "daily_bars_missing_days"
                row |= {f"{tag} 历史触发": "0 天（日线一天不缺）" if zero else NO, f"{tag} 历史最大值": 0 if zero else NO, f"{tag} 按当前阈值启用的年化损失（百分点）": 0.0 if zero else NO}
        row |= {"正常情况误触发": wrong.format(**f), "启用后风险改善": good.format(**f)}
        bars = k.startswith(("bars", "daily"))
        row |= {"会不会挡住必要平仓": ("第二阶段原版：会，启用后那次看盘整个跳过，减仓也不做；安全版：不会" if bars else "不会") + "（测试见 risk_tests.csv）",
                "建议值": json.dumps(r["value"]), "建议": "拦开仓，减仓平仓放行" if r["enabled"] else "只报警", "按建议的年化变化": "", "需要人工": man}
        if k == "max_exposure":
            row["按建议的年化变化"] = f"B+ {b[x]['年化差百分点']:+.2f}、A2 {a[x]['年化差百分点']:+.2f} 百分点，当 0 看"
        elif not r["enabled"]:
            row["按建议的年化变化"] = "0（不拦）"
        else:
            row["按建议的年化变化"] = "0（历史没触发）" if k in NAMES or k.startswith("daily") else NO
        out.append(row)
    pd.DataFrame(out).to_csv(OUT / "risk_limits.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    rows, got = [], {}
    for tag, thr in (("B+", 0.0), ("A2", .4)):
        T, hit, opens, _, top, cnt = play(thr)
        assert (T.nav == desk.run(thr=thr, bp=BP).nav).all(), "全部不拦时和原引擎不一样"
        rows.append({"版本": tag, "情形": "原样"} | line(T) | {"开仓次数": int(opens.sum())})
        print(tag, {k: round(v, 4) for k, v in line(T).items()}, "开仓", int(opens.sum()), "完整交易日", int(FULL.sum()))
        for j, k in enumerate(NAMES):
            print(f"  {k:22s} 触发 {int(hit[k].sum()):5d} 单 / {int((hit[k] > 0).sum()):4d} 天，最大值 {top[j]:.3f}", list(map(str, hit.index[hit[k] > 0].date))[:6])
            rows.append({"版本": tag, "情形": f"触发统计 {k}={CFG[k]['value'] if k != 'quote_age_seconds' else 'TQQQ120/QQQM900/SGOV900'}", "触发单数": int(hit[k].sum()), "触发天数": int((hit[k] > 0).sum()), "历史最大值": top[j]})
        H100 = play(thr, walk=full_margin())
        rows.append({"版本": tag, "情形": "触发统计 margin_use=1.0，假设 TQQQ 收 100% 保证金", "触发单数": int(H100[1].margin_use.sum()), "触发天数": int((H100[1].margin_use > 0).sum()), "历史最大值": H100[4][3]})
        got[tag] = {"hit": hit, "top": dict(zip(NAMES, top)), "base": line(T), "h100": int((H100[1].margin_use > 0).sum())}
        print("  每天单数 99.9% 分位", np.quantile(cnt[FULL], .999), "最多", cnt.max())
        tries = [("13 条里能回放的 10 条按原阈值全开", NAMES, {}), *[(f"只开 {k}", [k], {}) for k in NAMES if hit[k].sum()]]
        tries += [(f"只开 max_exposure={x}", ["max_exposure"], {"max_exposure": x}) for x in (1.9, 1.95, 2.0, 2.05, 2.1, 2.2)]
        tries += [(f"只开 day_loss={x}", ["day_loss"], {"day_loss": x}) for x in (.02, .03, .04, .05)]
        tries += [(f"只开 day_gain={x}", ["day_gain"], {"day_gain": x}) for x in (.08, .10)]
        tries += [("推荐配置", [k for k in NAMES if REC[k]["enabled"]], {k: REC[k]["value"] for k in NAMES if k != "quote_age_seconds"})]
        tries += [(f"只开 max_order_equity={x}", ["max_order_equity"], {"max_order_equity": x}) for x in (1.0, 1.2)]
        for name, on, kw in tries:
            U, h, _, stop, _, _ = play(thr, on, **kw)
            rows.append({"版本": tag, "情形": name, "被拦单数": int(stop.sum()), "被拦天数": int((stop > 0).sum())} | line(U) | {"年化差百分点": (line(U)["年化%"] - line(T)["年化%"])})
            r = got[tag][name] = rows[-1]
            print(f"  {name:36s} 拦 {r['被拦单数']:5d} 单 {r['被拦天数']:4d} 天 年化差 {r['年化差百分点']:+.3f} 回撤 {r['回撤%']:.2f} 夏普 {r['夏普']:.3f} 最高敞口 {r['最高等效敞口']:.3f} >1.9 {r['超1.9倍天数']} >2 {r['超2倍天数']}")
    pd.DataFrame(rows).round(4).to_csv(OUT / "risk_limits_replay.csv", index=False, encoding="utf-8-sig")
    table(got)
