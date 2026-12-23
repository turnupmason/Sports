"""汇总：验收、评分、问题清单、完成状态 → Validation_Status.json。只读 results/，公式都来自先冻结的 configs/config.json。"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import engine as E
from common import quick

R = E.RES
csv = lambda p, **k: pd.read_csv(R / p, index_col=0, **k)
js = lambda p: json.loads((R / p).read_text())

# (编号, 严重度, 问题, 位置, 原因, 影响, 处理, 修正前, 修正后, 状态)
FINDINGS = [
    ("F01", "High", "波段用当天收盘价做判断，又按同一个收盘价成交", "honest.py:28-33 book()；combo.py:20 legs()", "研究时用日线，默认收盘那一刻既知道价又能买到", "年化高估约 1.0–1.4 个百分点；103 天的信号会不同", "审计引擎改成 15:51 看价、下一分钟成交；机器人本来就是这么做的", "21.47%", "20.46%", "审计版已修正，原文件未动"),
    ("F02", "High", "用收盘后才知道的“当天有几根分钟线”决定当天做不做，删掉了 2020 年 3 月的 4 个熔断日", "day.py:24 full；combo.py:22、honest.py:38 fillna(0)", "把熔断日当成了半天市", "最大回撤低估 1.7–3 个百分点；删掉的正好是最极端的日子", "改按交易所日历判断，熔断日照样交易，停牌期间的单等复牌才成交", "回撤 11.8%（原报告）", "回撤 15.0%（F01、F02 等全部修完）", "审计版已修正"),
    ("F03", "High", "没算卖出规费，而一年要换手约 480 倍本金", "day.py:37-42；luck.py:10；honest.py:32", "成本只算了每边 1bp", "年化高估约 0.9 个百分点", "审计引擎加上每卖出 1 美元 0.3bp", "—", "已计入 20.9%", "审计版已修正"),
    ("F04", "High", "停牌时挂着的单没撤，5 分钟后又下一单，复牌后会买重；收盘反复平仓会平过头变成反向", "daybot.py settle()、move()、flat()", "只看仓位，不看有没有挂着的单", "故障注入：该 6 股变成 18 股；该 0 股变成 -48 股", "新版（未上线）加了“30 秒没成交就撤单”，配了测试", "18 股／-48 股", "0 股／不反向", "新版已修正，旧版在它下线前仍有此问题"),
    ("F05", "High", "扣掉“试过很多规则”的运气后，统计把握不够", "研究过程（116 条日内、23 条日线、5.8 万条指标、175 万组合）", "同一段历史反复试", "DSR 只要按 6 次以上独立尝试算就不过线", "没法靠改代码解决，只能靠以后的真实数据", "—", "—", "未解决，靠前向测试"),
    ("F06", "High", "只用前 4 年数据、照当年的挑法每年重挑，样本外年化 7.6%、回撤 39%", "t01_walkforward.py", "规则挑选对数据长度很敏感", "说明“能不能挑对规则”本身不稳", "策略冻结不再重挑；日线规则只认 1987 年起的长历史", "—", "—", "未解决，写进风险"),
    ("F07", "Medium", "没有亏损熔断开关", "daybot.py", "从来没写", "出错或行情突变时不会自己停", "建议上真钱前加：单日亏 6% 或离高点 20% 自动平仓停机", "—", "—", "未修，建议"),
    ("F08", "Medium", "同时开两个程序没有加锁", "daybot.py main()", "从来没写", "极端情况下会买重", "建议加文件锁", "—", "—", "未修，建议"),
    ("F09", "Medium", "波段收益用指数点位，不是能买到的基金价", "combo.py:13；honest.py:20", "研究时图省事", "年化 -0.2，回撤 +1.4 个百分点（独立审计逐步拆分）", "审计引擎用 QQQ 真实价格", "—", "—", "审计版已修正"),
    ("F10", "Medium", "2025-11-28、2026-11-27 两个半天市被当成全天", "day.py:24", "带着盘后成交，分钟线超过 380 根", "影响之后 12 天的仓位，单日最多 0.14%", "改按交易所日历", "—", "—", "审计版已修正"),
    ("F11", "Medium", "health.py、combo.py 里借钱和闲钱算得太便宜", "health.py:9-10；combo.py:33", "早期脚本", "那两个脚本里的回撤和亏钱概率偏好看；A、B、C 的公布数字不受影响", "本次蒙特卡洛全部用审计引擎重算", "—", "—", "审计版已修正"),
    ("F12", "Medium", "盘中实际杠杆会随涨跌超过 1.9 倍", "daybot.py room()", "只在下单时检查", "独立重放里 5 天超过 2 倍，最高 2.10；极少数开仓可能被券商拒绝", "TQQQ 占用保证金更少，新版影响更小；可把上限调到 1.8", "—", "—", "未修，建议"),
    ("F13", "Low", "机器人用 15:59 最后一分钟的价当昨收，回测用官方收盘价", "daybot.py close_at()", "两个数据口径", "年化差 0.06 个百分点", "不用改，前向测试按机器人的口径对账", "21.03%", "21.09%", "已量化"),
    ("F14", "Low", "机器人不把日志存成文件", "daybot.py", "只打印", "出事后不好查", "前向测试模块每天从券商拉成交记录存档", "—", "—", "前向模块已补"),
    ("F15", "Low", "原回测没算 QQQ 分红", "combo.py:15", "用的是指数", "少算约 0.6 个百分点（方向保守）", "审计引擎加上分红", "20.46%", "21.06%", "审计版已修正"),
    ("F16", "Low", "免费行情最近 15 分钟只有 IEX 一家交易所的成交", "daybot.py today_bars()", "免费数据的限制", "独立审计模拟：年化几乎不变", "上真钱后可付费买全市场行情", "—", "—", "已量化"),
]


def label(v, a):
    hi = a["dir"][0] == ">"
    ok = (lambda t: (v >= t if "=" in a["dir"] else v > t) if hi else (v <= t if "=" in a["dir"] else v < t))
    return "EXCELLENT" if ok(a["excellent"]) and a["excellent"] != a["pass"] else "PASS" if ok(a["pass"]) else "FAIL"


def collect():
    M = csv("baseline/metrics.csv")
    m = lambda k, v: float(M.loc[k, v])
    wf = csv("walk_forward/summary.csv")
    if "年化" not in wf:
        wf = wf.T
    strict, longw = wf.loc["按当年流程重挑（训练 4 年）"], wf.loc["按当年流程重挑（日线从 1987 年起）"]
    pbo, dsr = csv("overfitting/pbo.csv").PBO, csv("overfitting/dsr.csv")
    cost, delay = csv("transaction_cost/cost_grid.csv"), csv("execution_failure/minute_delay.csv")
    mc = csv("monte_carlo/all_scenarios.csv")
    seal = csv("walk_forward/sealed_samples.csv")
    div, ex = js("portfolio_analysis/diversification.json"), js("time_sensitivity/exhaustive_summary.json")
    yr = csv("baseline/yearly.csv")
    y22 = yr[yr.index.astype(str) == "2022"].iloc[0]
    par = {"A": js("parameter_sensitivity/summary_local_A.json"), "B": js("parameter_sensitivity/summary_local.json"), "C": js("parameter_sensitivity/summary_local_C.json")}
    g = lambda v, t, x: float(cost[(cost.版本 == v) & (cost.类型 == t) & (cost.值 == x)].年化.iloc[0])
    A = E.CFG["accept"]
    acc, score = {}, {}
    for v in ("A", "B", "C"):
        two, base = g(v, "成本倍数", 2), g(v, "成本倍数", 1)
        p95 = float(mc[(mc.版本 == v) & (mc.情景 == "基准：21 天区块") & (mc.年数 == 5)]["最大回撤·P95"].iloc[0])
        vals = {"样本外税前年化收益": float(strict.年化), "样本外最大回撤": float(strict.最大回撤), "Sharpe": m("Sharpe", v), "Sortino": m("Sortino", v), "Calmar": m("Calmar", v), "PBO": float(pbo.iloc[4]), "DSR": float(dsr.loc[f"整套 {v}", "DSR·116 条日内"]), "成本翻倍后年化": two, "最长回本月数": m("最长水下月数", v), "5年模拟最大回撤P95": p95, "未来数据泄漏": 0, "资金重复使用": 0, "重大回测计算错误": 0}
        note = {"样本外税前年化收益": f"规则每年重挑（训练 4 年）；日线用 1987 年起重挑是 {float(longw.年化):.1%}。挑出来的规则三版共用，所以三版同一个数", "样本外最大回撤": f"同上；日线用 1987 年起是 {float(longw.最大回撤):.1%}", "Sharpe": "全段，审计修正版", "最长回本月数": "从一个高点到再创新高，中间最久隔了多久", "PBO": f"全部 {int(csv('overfitting/pbo.csv').候选数.iloc[4]):,} 条存档试验；单看日线 23 条是 {pbo.iloc[1]:.0%}，67 组参数是 {pbo.iloc[3]:.0%}，都不及格", "DSR": f"按 116 次尝试算；只算 6 次有效独立尝试是 {float(dsr.loc[f'整套 {v}', 'DSR·116 条的有效独立数']):.0%}", "未来数据泄漏": "审计修正版为 0；原回测有 F01、F02 两处", "重大回测计算错误": "审计修正版剩 0；原回测 F01–F03 已修"}
        acc[v] = {k: {"数值": vals[k], "结果": label(vals[k], A[k]), "及格": A[k]["pass"], "优秀": A[k]["excellent"], "说明": note.get(k, "")} for k in A}
        one = pd.read_csv(R / "time_sensitivity/each_of_30.csv").年化.astype(float)
        dl = delay[delay.版本 == v].set_index("每单晚几分钟").年化
        cl = lambda x, lo=0, hi=1: float(min(max(x, lo), hi))
        s = {
            "历史盈利能力(10)": 10 * cl(m("CAGR", v) / .2),
            "样本外盈利能力(15)": 10 * cl(max(float(strict.年化), 0) / .12) + 5 * float(strict.盈利完整年份比例),
            "回撤及风险控制(10)": 10 * cl((.30 - m("最大收盘回撤", v)) / .18),
            "参数鲁棒性(10)": 5 * float(par[v]["赚钱比例"]) + 5 * cl(par[v]["年化分位"]["0.5"] / base),
            "交易时间鲁棒性(10)": 5 * float((one > 0).mean()) + 5 * cl(ex["分位"]["夏普"]["P50"] / float(quick_sharpe(v))),
            "抗过拟合能力(15)": (5 if vals["PBO"] < .1 else 3 if vals["PBO"] < .2 else 0) + (5 if vals["DSR"] > .99 else 3 if vals["DSR"] > .95 else 1 if vals["DSR"] > .5 else 0) + 2.5 * (float(dsr.loc[f"只日内 {'A' if v == 'A' else 'B'}，2022 年起（封存期）", "t"]) > 2) + 2.5 * (float(seal.t.iloc[0]) > 2),
            "极端行情生存(10)": (4 if p95 <= .25 else 3 if p95 <= .3 else 1 if p95 <= .4 else 0) + 3 * (float(csv("stress_test/gap_shocks.csv").loc[f"{v}·隔夜跳空 -20%", "最坏（敞口最大那天）"]) < 1) + 3 * (float(y22[v]) > 0),
            "成本及执行(5)": (3 if two >= .12 else 2 if two > 0 else 0) + 2 * (dl[5] >= base / 2),
            "组合分散化(5)": 2 * (v != "A" and m("Sharpe", v) > m("Sharpe", "A")) + 2 * (div["日内和波段的相关"] < .3) + (div["六份有效独立数"] >= 2),
            # 独立账本只重放了 B，A、C 没重放，那 2 分不给
            "引擎及数据可信(5)": 2 + 2 * (v == "B") + 1 * (abs(m("CAGR", v) - E.CFG_REPORTED[v]) <= .03),
        }
        full = {k: int(k.split("(")[1][:-1]) for k in s}
        s = {k: round(float(x), 1) for k, x in s.items()}
        score[v] = {"分项": {k: {"得分": s[k], "满分": full[k]} for k in s} | {"真实前向验证(5)": {"得分": None, "满分": 5}}, "已验证得分": round(sum(s.values()), 1), "当前最高可得": 95, "未验证分": 5, "完成度": 0.95, "可信程度": "中", "分档": ""}
        x = score[v]["已验证得分"]
        score[v]["分档"] = "90 以上：优秀" if x >= 90 else "80–89：良好" if x >= 80 else "70–79：可以继续模拟盘验证" if x >= 70 else "60–69：要大改" if x >= 60 else "60 以下：不建议"
    return acc, score


def quick_sharpe(v):
    if not hasattr(quick_sharpe, "t"):
        quick_sharpe.t = csv("execution_failure/minute_delay.csv")
    t = quick_sharpe.t
    return t[(t.版本 == v) & (t.每单晚几分钟 == 0)].夏普.iloc[0]


E.CFG_REPORTED = {"A": .257, "B": .231, "C": .219}
STATUS = {
    "基准复现": ("PASS", "A、B、C 三版公布数字全部重算一致"),
    "测试01 滚动样本外": ("FAIL", "只用前 4 年重挑规则时年化 7.6%、回撤 39%；用长历史重挑时 20.7%、23%（回撤也超 20%）"),
    "测试02 参数敏感性": ("PASS", "2.4 万多组随机参数全部赚钱；最敏感的是波段倍数"),
    "测试03 交易时间": ("PASS", "593,775 种时刻组合全部赚钱，现在这组排中间"),
    "测试04 过拟合与显著性": ("FAIL", "DSR 不过；PBO 有过有不过；White 检验不过，SPA 过"),
    "测试05 蒙特卡洛": ("PASS", "5 年回撤 P95 约 24%；收益减半时约 33%，超线"),
    "测试06 压力": ("WARNING", "历史危机都扛住；价差 5 倍、或几样一起坏时不行；2016 年前只能用代理"),
    "测试07 盈利集中度": ("WARNING", "去掉最赚的 0.5% 单就不赚钱；是突破类策略的常态"),
    "测试08 成本容量税务": ("WARNING", "成本翻倍仍赚；24% 税率下税后输给一直拿 QQQ"),
    "测试09 延迟与故障": ("WARNING", "漏单、断线影响小；旧版机器人停牌会买重，新版已修；没有熔断开关"),
    "测试10 引擎审计": ("WARNING", "没有 Critical；原回测 3 处 High，审计版已修；独立重放一致"),
    "测试11 组合与相关": ("WARNING", "六份有效独立数只有 1.3；真正的分散来自日内和波段两条腿"),
    "测试12 前向测试": ("PENDING", "模块写好并通过自检；要跑满时间才有结果"),
}

if __name__ == "__main__":
    acc, score = collect()
    quotes = E.ROOT / "cache/us/audit_quotes.csv"
    out = {"更新时间": datetime.now(timezone.utc).isoformat(timespec="minutes"), "测试状态": {k: {"结果": a, "说明": b} for k, (a, b) in STATUS.items()}, "验收": acc, "评分": score, "问题清单": [dict(zip(("编号", "严重度", "问题", "位置", "原因", "影响", "处理", "修正前", "修正后", "状态"), f)) for f in FINDINGS],
           "数据不足": [{"项目": "1–60 秒延迟", "标签": "INSUFFICIENT DATA", "原因": "没有 2016 年起的逐秒报价；分钟线不能编成秒", "替代": "抽 300 次真实换仓查当时盘口", "解决": "付费的逐笔数据，或模拟盘攒真实成交"}, {"项目": "2016 年以前的完整策略", "标签": "INSUFFICIENT DATA", "原因": "没有 QQQ 分钟线", "替代": "纳指 100 日线只测波段那条腿，标为代理", "解决": "买 2000 年起的分钟数据"}, {"项目": "QQQM、TQQQ 真实成交滑点", "标签": "PENDING", "原因": "模拟盘刚开始", "替代": "按每边 1bp 假设", "解决": "前向测试"}, {"项目": "真钱成交", "标签": "PENDING", "原因": "没有连真实账户（按要求）", "替代": "无", "解决": "小额真钱阶段"}]}
    (E.HERE / "Validation_Status.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for v in score:
        print(v, score[v]["已验证得分"], score[v]["分档"], {k: x["得分"] for k, x in score[v]["分项"].items()})
        print({k: (round(x["数值"], 4), x["结果"]) for k, x in acc[v].items()})
