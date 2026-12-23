"""登记全部第三阶段实验。只在开跑前运行一次；已经有登记表就拒绝覆盖。"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REG = HERE / "Experiment_Registry_Phase3.csv"
U = json.loads((HERE / "configs/universe.json").read_text())["groups"]
T = {"T01": "长期持有", "T02": "长期持有加短债（同波动）", "T03": "半点整日内突破", "T04": "六份日内", "T05": "A2 日内", "T06": "六份日内只做多", "T07": "六份日内只做空", "T08": "波段四条", "T09": "RSI2 单独", "T10": "连跌三天单独", "T11": "MACD 单独", "T12": "50 日线单独",
     "T13": "六份日内＋波段", "T14": "A2 日内＋波段", "T15": "六份日内＋波段＋短债", "T16": "A2 日内＋波段＋短债"}
P = {"P02": "QQQ SPY", "P03": "QQQ IWM", "P04": "QQQ SPY IWM", "P05": "QQQ SMH", "P06": "QQQ XLK XLF XLE", "P07": "QQQ GLD", "P08": "QQQ TLT", "P09": "QQQ GLD TLT", "P10": "QQQ SPY IWM GLD TLT", "P11": "QQQ SPY DIA IWM VTI MDY", "P12": " ".join(U["行业"]),
     "P13": "QQQ SPY IWM EFA EEM GLD TLT IEF XLP XLU", "P14": "全部合格普通 ETF", "P15": "每年初用过去 252 天策略收益聚成 6 类，每类取夏普最高的一只", "P16": "每年初取过去 504 天策略夏普>0.5 且两半都为正的标的", "P17": "全部非科技标的"}
CPT = ["等权", "等风险（ERC）", "反波动", "风险平价（只看波动和相关，按类别）", "HRP", "有上限的最小方差", "固定类别风险预算", "聚类后等风险"]
rows = []
add = lambda i, fam, kind, what, crit, seen="标的没试过这套规则；同一段历史的 QQQ 看过": rows.append({"编号": i, "组": fam, "性质": kind, "内容": what, "主要指标和标准": crit, "数据用过没": seen})
for g, ss in U.items():
    for s in ss:
        for t, n in T.items():
            add(f"{t}-{s}", "一", "正式（汇总成 G1–G3）" if t in ("T04", "T08", "T15") else "描述", f"{s}（{g}）{n}，参数全冻结", "扣实测成本后的夏普、阿尔法")
        for k in (.25, .4, .6, .75, .95):
            add(f"S{int(k * 100)}-{s}", "二", "正式（A2G）" if k == .4 else "敏感性", f"{s} 整套，仓位差不到满仓 {k:.0%} 不动", "对六份的夏普差")
for p, m in P.items():
    add(p, "三", "正式", f"组合 {m}；A2 整套、ERC、月调、合计 1 倍", "对 P01 的夏普差，组内 Holm")
    for v in ("六份整套", "只日内", "只日内A2", "只波段"):
        add(f"{p}-{v}", "三", "探索", f"组合 {m}；{v}", "夏普、回撤")
    for c in CPT:
        for f in ("周", "月", "季"):
            if (c, f) != ("等风险（ERC）", "月"):
                add(f"{p}-{c}-{f}", "三", "探索", f"组合 {m}；{c}，每{f}调", "夏普、回撤离散程度")
for i, w in {"X1": "A2 配 QQQ 直接成交", "X2": "B+（TQQQ）对 B（QQQ＋短债）"}.items():
    add(i, "三", "正式", w, "夏普差，组内 Holm", "QQQ 历史看过；A2 配 QQQ 没跑过")
for a, bb in {"SPY": "SSO UPRO", "IWM": "UWM TNA", "SOXX": "USD SOXL", "QQQ": "QLD TQQQ SQQQ PSQ"}.items():
    for b in bb.split():
        add(f"X-{a}-{b}", "三", "描述", f"{a} 的日内信号改用 {b} 成交，等效敞口相同", "扣各自实测成本的净收益差")
for i, w in {"R0": "冻结版", "R1": "等效总敞口严守 1.9", "R2": "严守 1.75", "R3": "严守 1.5", "R4": "15:51 先算剩余额度，15:59 平完日内再补波段", "R5a": "波段全部挪到 15:59、日内平掉之后", "R5b": "日内提前到 15:51 平掉，再调波段"}.items():
    for v in ("B+", "A2"):
        add(f"{i}-{v}", "风控", "风控", f"{v}：{w}", "代价和超限时间", "QQQ 历史看过")
t = pd.DataFrame(rows)
t.insert(1, "登记时间", "2026-12-23")
t["失败标准"] = "不满足 configs/acceptance.json 对应条"
t["状态"] = "已登记"
assert t.编号.is_unique
if REG.exists() and "--force" not in sys.argv:
    sys.exit("登记表已存在，不覆盖")
t.to_csv(REG, index=False, encoding="utf-8-sig")
print(len(t), t.groupby(["组", "性质"]).size().to_string())
