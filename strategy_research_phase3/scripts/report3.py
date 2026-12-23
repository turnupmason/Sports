"""从 Raw_Results 生成中文报告（MD、PDF）、摘要、A2 专项、复现说明。数字都现取，不手填。"""
import json
import re
import subprocess
import sys
from pathlib import Path

import markdown
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RAW = HERE / "Raw_Results"
sys.path.insert(0, str(HERE / "Engine"))
import market as M  # noqa

CSS = re.search(r'CSS = """(.*?)"""', (HERE.parent / "strategy_validation/scripts/report.py").read_text(), re.S)[1]
csv = lambda f, **k: pd.read_csv(RAW / f, **k)
p1 = lambda x, d=1: "—" if pd.isna(x) else re.sub(r"^-(0\.?0*%)$", r"\1", f"{float(x):.{d}%}")
n2 = lambda x, d=2: "—" if pd.isna(x) else f"{float(x):.{d}f}"
sg = lambda x, d=2: f"{float(x):+.{d}f}"
pp = lambda x, d=1: f"{float(x) * 100:+.{d}f}"
usd = lambda x: f"${float(x):,.0f}"
pv = lambda x: "<0.0001" if x < 1e-4 else f"{x:.4f}" if x < .01 else f"{x:.2f}"

V = csv("versions.csv", index_col=0)
B, BP, A2, A2Q, S19, S15, A70 = [next(k for k in V.index if k.startswith(s)) for s in ("B（", "B+（", "A2（", "A2 配", "A2 严守1.9", "A2 严守1.5", "A2 只用七成")]
HQ, HS, MIX = "一直拿 QQQ", "一直拿 SPY", "三分之二 QQQ＋短债"
P07, P09, P10, P13, P14 = [next(k for k in V.index if k.startswith(p)) for p in ("P07", "P09", "P10", "P13", "P14")]
v = lambda k, c="年化": float(V.loc[k, c])
P = lambda k, c="年化": p1(v(k, c))
TR = csv("c2_transfer.csv")
TM = TR[TR.成本 == "主"].set_index(["版本", "标的"])
t_ = lambda ver, s, c="年化": float(TM.loc[(ver, s), c])
C3 = csv("c3_tests.csv")
g_ = lambda test, rng="正式：不含 QQQ", blk=21, cost="实测": C3[C3.检验.str.startswith(test) & C3.范围.eq(rng) & C3.块.eq(blk) & C3.成本.eq(cost)].iloc[0]
SHR = csv("c3_share.csv").set_index("版本")
PF = csv("c6_portfolios.csv")
F = PF[(PF.逻辑 == "A2整套") & PF.口径.eq("正式")].set_index("编号")
SV = PF[(PF.逻辑 == "A2整套") & PF.口径.str.contains("同样波动")].set_index("编号")
X22 = csv("c8_2x2.csv").set_index(["逻辑", "日内成交", "短债", "成本"])
x_ = lambda l, t, c="年化", b="有", k="实测": float(X22.loc[(l, t, b, k), c])
XT = csv("c8_exec_tests.csv").set_index("编号")
TL, TK = csv("c8_tools.csv"), csv("c8_track.csv").set_index("工具")
RV = csv("p4_risk_versions.csv")
RV["k"] = RV.风控.str.split().str[0]
RV = RV.set_index(["版本", "k"]).sort_index(level=0, ascending=False, sort_remaining=False)
r_ = lambda a, k, c="年化": float(RV.loc[(a, k), c])
MC = csv("c10_mc.csv")
m_ = lambda a, s="历史收益维持", c="回撤P95", y=5, w="21天区块": float(MC[(MC.版本 == a) & (MC.年数 == y) & (MC.情景 == s) & (MC.办法 == w)][c].iloc[0])
TX = csv("tax_portfolios.csv").set_index(["策略", "联邦税率"])
x24 = lambda k, f=.24, c="税后年化": float(TX.loc[(k, f), c])
ROLL = csv("tax_rolling.csv").query("本金==10000 and 联邦税率==.24").set_index(["策略", "持有年"])
HI, DR, RR, SK = csv("c9_history.csv").set_index(["版本", "时段"]), csv("c9_drop.csv").set_index(["版本", "做法"]), csv("c9_rerun.csv").set_index(["组合", "情景"]), csv("c9_shock.csv").set_index(["组合", "情景"])
AP, PBO, DSR, SPA, HAC = csv("c11_all_p.csv").set_index("编号"), csv("c11_pbo.csv"), csv("c11_dsr.csv").set_index("版本"), csv("c11_spa.csv"), csv("c11_hac.csv").set_index("比什么")
HD = csv("c13_hold.csv").set_index("编号")
PCA, WHEN, PAIR, ADDS = csv("c5_pca.csv").set_index("看什么"), csv("c5_when.csv").set_index(["看什么", "什么时候"]), csv("c5_pairs.csv").set_index(["看什么", "标的"]), csv("c5_adding.csv").set_index("只数")
LK, WK = csv("c4_links.csv"), csv("c3_walk.csv")
CT, DLY = csv("p2_costs.csv"), csv("p2_delay.csv")
COST = json.loads((HERE / "configs/cost_model.json").read_text())
bp = lambda s, w="normal", k="bp": COST[k][s][w]
POW = csv("forward_power.csv").set_index(["比什么", "成本", "假定的真实优势"])
TH, MEC = csv("c12_thresholds.csv"), csv("c12_mechanism.csv").set_index("标的")
AL, SZ = pd.concat(csv(f"c6_alloc{i}.csv") for i in range(3)), csv("c6_size.csv")
OV, LIM, RT = csv("p4_over_reasons.csv").set_index("类"), csv("risk_limits.csv"), csv("risk_tests.csv")
Q = pd.read_csv(HERE / "Asset_Data_Quality.csv")
REG = pd.read_csv(HERE / "Experiment_Registry_Phase3.csv", low_memory=False)
A2T = csv("p1_a2_table.csv")
GRP = {g: [s for s in M.SYMS if M.GROUP[s] == g] for g in dict.fromkeys(M.GROUP[s] for s in M.SYMS)}
SH = {B: "B（QQQ 成交）", BP: "**B+**", A2: "**A2**", A2Q: "A2 用 QQQ 成交", S19: "A2 严守 1.9 倍", S15: "A2 严守 1.5 倍", A70: "A2 只用七成本金（事后探索）"}
nm = lambda k: SH.get(k, k)


def table(head, rows):
    return "\n".join(["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x).replace("|", "／") for x in r) + " |" for r in rows]) + "\n"


def pic(*no):
    out = ""
    for n in no:
        f = next((HERE / "Charts").glob(f"{n:02d}_*.png"))
        out += f"\n![图 {n}　{f.stem[3:]}](Charts/{f.name})\n\n*图 {n}　{f.stem[3:]}*\n"
    return out


N = 0


def ch(title, why, how, guess, res, trust, reason, flaw, todo):
    """每章固定八块：目的、方法、假设、结果、可信度、为什么、缺陷、建议。"""
    global N
    N += 1
    parts = [("目的", why), ("方法", how), ("事先的假设", guess), ("结果", res), ("有多可信", trust), ("为什么会这样", reason), ("缺陷", flaw), ("建议", todo)]
    cn = "一二三四五六七八九十"
    no = cn[N - 1] if N <= 10 else ("" if N < 20 else cn[N // 10 - 1]) + "十" + ("" if N % 10 == 0 else cn[N % 10 - 1])
    parts = [(a, b or FILL[title][a]) for a, b in parts]
    return f"## 第{no}章　{title}\n\n" + "\n\n".join(f"**{a}。**\n\n{b.strip()}" if b[:1] in "|\n" else f"**{a}。** {b}" for a, b in parts) + f"\n\n**依据。** {SRC[title]}\n"


VC = [("年化", p1), ("回撤", p1), ("夏普", n2), ("卡玛", n2), ("2018年", p1), ("2022年", p1), ("成本翻倍年化", p1), ("最差12月", p1)]
vt = lambda ks: table(["版本", "年化", "最大回撤", "夏普", "卡玛", "2018", "2022", "成本翻倍后年化", "最差 12 个月"], [[nm(k)] + [f(V.loc[k, c]) for c, f in VC] for k in ks])


def group(gs):
    rows = [[s, p1(t_("T01", s)), n2(t_("T01", s, "夏普")), p1(t_("T04", s)), p1(t_("T08", s)), n2(t_("T08", s, "夏普")), p1(t_("T16", s)), p1(t_("T16", s, "回撤")), n2(t_("T16", s, "夏普")), pp(t_("T16", s, "阿尔法"))] for g in gs for s in GRP[g]]
    return table(["ETF", "一直拿：年化", "夏普", "只日内：年化", "只波段：年化", "夏普", "整套 A2：年化", "最大回撤", "夏普", "阿尔法（点）"], rows)


pos = lambda ver, ss: sum(t_(ver, s) > 0 for s in ss)
win = lambda ver, ss: sum(t_(ver, s, "夏普") > t_("T01", s, "夏普") for s in ss)
med = lambda ver, ss, c="年化": float(np.median([t_(ver, s, c) for s in ss]))
OTH = [s for s in M.SYMS if s != "QQQ"]
TECH = [s for s in OTH if s in M.TECH]
NOT = [s for s in OTH if s not in M.TECH]
E0 = lambda s, c="年化": float(TR[(TR.标的 == s) & (TR.版本 == "T04") & (TR.成本 == "0bp")][c].iloc[0])
best4, best8 = [s for s in sorted(M.SYMS, key=lambda s: -t_("T04", s))[:6] if t_("T04", s) > 0], sorted(M.SYMS, key=lambda s: -t_("T08", s, "夏普"))[:6]
bad16 = sorted(M.SYMS, key=lambda s: t_("T16", s, "夏普"))[:8]
G1, G2, G3, A2G, A0 = g_("G1"), g_("G2"), g_("G3"), g_("A2G"), g_("A2G", cost="0bp")
top_alloc = AL.assign(法=AL.分配, 差=AL.夏普差).groupby("分配").夏普.agg(["mean", "min", "max"]).sort_values("mean", ascending=False)
exec(open(HERE / "scripts/report3_text.py").read())

if __name__ == "__main__":
    md = build()
    (HERE / "Phase3_Research_Report_CN.md").write_text(md)
    (HERE / "Phase3_Executive_Summary_CN.md").write_text(EXEC)
    (HERE / "A2_Validation_Report.md").write_text(A2DOC)
    (HERE / "Reproduction_Guide.md").write_text(GUIDE)
    t = HERE / "checkpoints/report.html"
    t.parent.mkdir(exist_ok=True)
    body = markdown.markdown(md, extensions=["tables", "sane_lists"])
    t.write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>第三阶段研究报告</title><style>{CSS}h2{{break-before:auto;margin-top:26px}}td,th{{font-size:8.6pt}}img{{max-height:225mm;object-fit:contain}}</style><body>{body}</body></html>'.replace('src="Charts/', f'src="file://{HERE}/Charts/'))
    subprocess.run(["node", str(HERE.parent / "strategy_validation/scripts/pdf.js"), str(t), str(HERE / "Phase3_Research_Report_CN.pdf")], check=True)
    print(len(md), "字")
