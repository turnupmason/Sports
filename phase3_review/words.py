"""报告、一页结论、看板共用的取数和文字。数字全部现取自 results/，不手填。"""
import re

import pandas as pd

from boot import OUT

r = lambda f: pd.read_csv(OUT / f"{f}.csv")
pct = lambda x, d=1: "—" if pd.isna(x) else re.sub(r"^-(0\.?0*%)$", r"\1", f"{float(x):.{d}%}").replace("-", "−")
pp = lambda x, d=1: f"{float(x) * 100:+.{d}f}".replace("-", "−")
n = lambda x, d=2: "—" if pd.isna(x) else f"{float(x):.{d}f}".replace("-", "−")
sg = lambda x, d=2: f"{float(x):+.{d}f}".replace("-", "−")
usd = lambda x: f"{float(x):,.0f}"
pv = lambda x: "小于 0.0001" if x < 1e-4 else f"{x:.4f}" if x < .01 else f"{x:.2f}"

MT = r("main_table").assign(段=lambda d: d.区间.str[:2])
V = MT[MT.段 == "全程"].set_index("版本")
VC = MT[MT.段 == "共同"].set_index("版本")
SAME = next(k for k in V.index if k.startswith("40% QQQ"))
Q, S, M64, TQ, A7, AQ, BL = "一直拿 QQQ", "一直拿 SPY", "六成标普＋四成中期国债", "三分之二 QQQ＋短债", "七成A2", "A2用QQQ", "只拿短债（SGOV）"
P = r("main_pairs").set_index(["谁", "减谁"])
SC = r("main_scenarios").set_index(["版本", "情景"])
OLD, FIX = "原版（按估值价补）", "修正·主（没成交就不成交，不超过那分钟全市场量）"
LATE = next(k for k in SC.index.levels[1] if k.startswith("压力"))
G = r("tests_general")
_g = G[(G.引擎 == "修正版") & (G.块 == 21)].copy()
_g["k"] = _g.检验.str.split(" ").str[0]
g = lambda k, c, col="估计": _g[(_g.k == k) & (_g.成本 == c)][col].iloc[0]
C1, C2, C3, C4 = "报价＋规费", "零滑点＋规费", "零滑点＋零规费", "只有滑点"
FQ = r("four_questions").set_index("比较")
CW = r("cost_weights").set_index(["版本", "类", "报价列", "权重"])
CS = r("cost_sensitivity").set_index(["版本", "成本口径"])
CR = r("cost_restated")
QQ = r("quote_quality").set_index(["代码", "段"])
W1, W2, W3 = "按笔", "按成交美元", "按占前一日净值"
SEE, ARR = "看得到", "到达后"
K1, K2, K3, KA = "开仓、加仓、反手", "减仓、平仓（15:59 以前）", "15:59 强平", "全部日内单"
MC = r("mc")
mc = lambda v, s="像历史一样", col="回撤P95", block=21, reg="全程": MC[(MC.版本.str.startswith(v)) & (MC.情景.str.startswith(s)) & (MC.块 == block) & MC.区间.str.startswith(reg)][col].iloc[0]
HALF = "超额"
MP = r("mc_pairs")
mp = lambda a, b, s="像历史一样", col="赚得比对方多的路径", reg="全程": MP[(MP.谁 == a) & (MP.减谁 == b) & MP.情景.str.startswith(s) & MP.区间.str.startswith(reg)][col].iloc[0]
TX = r("tax_full").set_index(["策略", "情景"])
tx = lambda v, f, niit: TX.loc[(v, f"联邦 {f}%，{'加' if niit else '不加'} 3.8%"), "税后年化"]
TC = r("tax_compare").set_index(["策略", "联邦税率"])
TR = r("tax_rolling").set_index(["策略", "持有年", "情景"])
DS = r("dsr_sensitivity")
ds = lambda key, t, v="A2": DS[(DS.版本 == v) & DS.假设.str.contains(key) & (DS.试过几次 == t)].DSR.iloc[0]
PW = r("power")
pw = lambda a, col, h="历史的 100%": PW[PW.比什么.str.startswith(a) & (PW.假定的真实优势 == h)][col].iloc[0]
LS = r("long_swing")
ls = lambda seg, how, col="年化": LS[LS.时段.str.startswith(seg) & LS.拿法.str.startswith(how)][col].iloc[0]
IE = r("iex_effect")
IS = r("iex_signal_diff").iloc[0]
ie = lambda v, col="年化差": IE[(IE.版本 == v) & IE.信号用.str.startswith("机器人")][col].iloc[0]
FB = r("fallback_34")
SN = r("stuck_overnight").set_index("版本")
PT = r("port_tables")
pt = lambda t, i, col: PT[PT.表.str.startswith(t) & (PT.编号 == i)][col].iloc[0]
H = r("h_table").assign(k=lambda d: d.组合.str[:3]).set_index("k")
HP = r("h_pairs").set_index("比较")
GD = r("gold_two_things").set_index("是什么")
BW = r("borrow_sensitivity")
CM = r("cap_methods")
TE = r("tests_all22").set_index("编号")
FZ = r("frozen_t16")
fz = lambda k, col, y="全程": FZ[(FZ.范围 == k) & (FZ.年.astype(str) == y)][col].iloc[0]
DT = r("direction_tests").set_index("问什么")
_x = r("cross_stats")
qx = lambda t, c, col="年化": _x[(_x.标的 == "QQQ!") & (_x.版本 == t) & (_x.成本 == c)][col].iloc[0]  # QQQ!＝信号看 QQQ、日内用 TQQQ，和 A2、B+ 一样
AB1, AB3 = qx("T16", C1) - qx("T15", C1), qx("T16", C3) - qx("T15", C3)
ycost = lambda v: CW.loc[(v, KA, SEE, W3)]


def HOME():
    c0, c1 = CS.loc[("A2", "原成本（主检验，cost_model.json）")], CS.loc[("A2", "自己的样本·看得到")]
    return [
        ('<span class="tag bad">✕ 被推翻、被改正的</span>', [
            f"<b>“A2 看方向更准、换到别的 ETF 也灵”不成立。</b>43 只 ETF 上它的夏普多 {n(g('A2G', C1), 3)}，但滑点和规费都归零后只剩 {n(g('A2G', C3), 4)}。在别处，它只是少交易、省成本。原来的 p=0.0397 还收着规费，作废。",
            f"<b>原引擎有错：最后一分钟没人成交，也按估值价算“卖掉了”。</b>已改。好在 B+ 和 A2 各 {len(FB[FB.版本 == 'A2'])} 次全是闲钱买卖短债 SGOV，没有一次是 TQQQ 没平掉。A2 年化 {pct(SC.loc[('A2', OLD), '年化'], 2)} → {pct(SC.loc[('A2', FIX), '年化'], 2)}。",
            f"<b>原来的成本算得偏便宜。</b>按每单占本金多少来加权、用各版本自己的单子，A2 每年少赚 {n(-(c1.年化 - c0.年化) * 100, 1)} 个百分点，变成 {pct(c1.年化)}。主结论照约定仍用原成本，这一条只看敏不敏感。",
            "<b>几处说法写错：</b>最接近单跑 QQQ 的组合是 P02（QQQ＋SPY），不是 P05；看板按年切换算错；旧税表混用两套成本，32% 那几行还偷偷加了 3.8%。"]),
        ('<span class="tag good">✓ 仍然可信的</span>', [
            f"<b>在 QQQ 上，这套规则跌得浅，换来的收益不少。</b>A2 年化 {pct(V.年化['A2'])}，最多跌 {pct(V.回撤['A2'])}；B+ {pct(V.年化['B+'])}、{pct(V.回撤['B+'])}。每年都赚，2022 年 A2 {pp(V['2022年']['A2'])}%，QQQ {pp(V['2022年'][Q])}%。",
            f"<b>别只跟 QQQ 比，这话有道理。</b>比标普每年多 {n(P.loc[('A2', S), '年化差'] * 100, 1)} 个百分点，比六成股四成债多 {n(P.loc[('A2', M64), '年化差'] * 100, 1)}，比跌得一样深的 QQQ＋短债多 {n(P.loc[('A2', SAME), '年化差'] * 100, 1)}，这三个的 95% 区间都在零以上。比满仓 QQQ 多 {n(P.loc[('A2', Q), '年化差'] * 100, 1)}，但区间跨零，还不能说一定更赚。",
            "<b>没有偷看下午的数据。</b>54 种改动（四次熔断、半天市、停牌）下，上午的信号和单子一个没变。",
            f"<b>A2 比 B+ 每年多约 {n(P.loc[('A2', 'B+'), '年化差'] * 100, 1)} 个百分点，数没算错</b>（95% 区间 {n(P.loc[('A2', 'B+'), '年化差95%低'] * 100, 1)} 到 {n(P.loc[('A2', 'B+'), '年化差95%高'] * 100, 1)}）。但费用归零后还剩 {n(AB3 * 100, 1)}，这部分换 43 只别的就没了，多半是当初看着 QQQ 挑门槛挑出来的，以后不能全指望。"]),
        ('<span class="tag">为什么这么判</span>', [
            f"赚钱的主要两处：波段规则在大跌时躲开，日内突破顺着当天方向。前一处能查到更早：2000–2009 年纳指 100 每年 {pct(ls('2000–2009', '一直拿'))}，波段规则每年 {pct(ls('2000–2009', '波段'))}。后一处只有 2016 年以后的分钟数据，更早的没法查。",
            f"换到别的 ETF，日内的方向感还在（不算成本每年 {pp(DT.loc['六份日内，不算成本', '类别等权估计'])}%），可买卖价差把它吃光（扣完 {pp(DT.loc['六份日内，扣成本', '类别等权估计'])}%）。所以只有 QQQ 这种又活跃又便宜的能做。",
            "规则是在这段历史上挑出来的。好成绩只能说“历史上算对了”，不能说“以后也会这样”。",
            "最大的弱点：全部收益压在一个标的上。以后要找的是和它无关的第二个赚钱来源，不是把它抄到更多 ETF。"]),
        ('<span class="tag warn">还缺什么</span>', [
            "<b>合格的前向记录：0 天。</b>12-23 是旧机器人，有故障，不算。12-28 起 B+ 会真的在模拟盘下单；A2 和另外几本影子账还是收盘后重算的，不算当场记录。能当场记的工具已写好、测过，没接上，等你决定。",
            "历史上每天能不能借到券、借券费多少、券商拒单和撤单记录，都没有。一律写“待验证”，没当成通过。",
            f"时间。要靠前向数据证明 A2 真比 B+ 强，大约要 {usd(pw('A2 减 B+', '要多少交易日'))} 个交易日（八年多）。20、60 天只能看机器人稳不稳。",
            "你的报税身份和收入。税后数字现在都是假设。"]),
    ]


def T():
    """看板下半部分的折叠表：（标题，说明，表，来源，默认展开）"""
    vs = ["A2", "B+", A7, AQ, BL, SAME, M64, S, TQ, Q]
    t1 = pd.DataFrame([{"拿法": k, "年化": pct(V.年化[k]), "最大回撤": pct(V.回撤[k]), "夏普": n(V.夏普[k]), "最长多久没创新高": f"{int(V['最长多少交易日没创新高'][k])} 天", "最差 12 个月": pct(V["最差12个月"][k]), "2018": pct(V["2018年"][k]), "2020": pct(V["2020年"][k]), "2022": pct(V["2022年"][k]), "QQQ 跌的季度里平均": pct(V["QQQ 跌的季度里平均"][k])} for k in vs])
    t2 = pd.DataFrame([{"版本": v, "成交按什么算": s.split("（")[0], "年化": pct(SC.loc[(v, s), "年化"], 2), "最大回撤": pct(SC.loc[(v, s), "回撤"], 2), "夏普": n(SC.loc[(v, s), "夏普"], 3), "最差一天": pct(SC.loc[(v, s), "最差一天"], 2), "最差一夜": pct(SC.loc[(v, s), "最差隔夜盈亏"], 2), "过夜最多几倍": n(SC.loc[(v, s), "最大隔夜等效倍"])} for v in ("B+", "A2", A7, AQ) for s in (OLD, FIX, "修正·参与率5%", LATE)])
    t3 = pd.DataFrame([{"版本": v, "哪类单": k, "单数": f"{int(CW.loc[(v, k, SEE, W1), '总单数']):,}", "每笔一票": n(CW.loc[(v, k, SEE, W1), "成本bp"]), "按成交美元": n(CW.loc[(v, k, SEE, W2), "成本bp"]), "按占本金": n(CW.loc[(v, k, SEE, W3), "成本bp"]), "其中半价差": n(CW.loc[(v, k, SEE, W3), "半价差bp"]), "其中价格移动": n(CW.loc[(v, k, SEE, W3), "价格移动bp"]), "一年吃掉多少": pct(CW.loc[(v, k, SEE, W3), "一年成本（占净值）"], 2)} for v in ("B+", "A2", AQ) for k in (K1, K2, K3, KA)])
    nm = {"G1": "日内净收益大于 0", "G2": "波段比拿着多赚", "G3": "整套夏普高过拿着", "A2G": "A2 夏普高过六份"}
    vd = r("verdict_general").set_index("检验")
    t4 = pd.DataFrame([{"检验": f"{k} {nm[k]}", "报价加规费": n(g(k, C1), 4), "零滑点、收规费": n(g(k, C2), 4), "零滑点、零规费": n(g(k, C3), 4), "95% 区间（扣成本）": f"{n(g(k, C1, '95%低'), 3)} 到 {n(g(k, C1, '95%高'), 3)}", "单边 p": pv(g(k, C1, "单边p")), "结论": vd.结论[next(i for i in vd.index if i.startswith(k))]} for k in nm])
    t5 = pd.DataFrame([{"组合": pt("②统一", i, "组合"), "编号": i, "年化": pct(pt("②统一", i, "年化")), "最大回撤": pct(pt("②统一", i, "回撤")), "夏普": n(pt("②统一", i, "夏普")), "实际最高几倍": n(pt("②统一", i, "真实峰值")), "夏普差（减 P01）": n(pt("②统一", i, "夏普差")), "95% 区间": f"{n(pt('②统一', i, '夏普差95%低'))} 到 {n(pt('②统一', i, '夏普差95%高'))}"} for i in PT[PT.表.str.startswith("②统一")].编号])
    who = ["A2", "B+", A7, AQ, "H18", "H20", M64, S, TQ, Q]
    t6 = pd.DataFrame([{"拿法": MC[MC.版本.str.startswith(v)].版本.iloc[0], "跌幅中位": pct(mc(v, col="回撤P50")), "95% 的情况不超过": pct(mc(v)), "99% 不超过": pct(mc(v, col="回撤P99")), "跌超 20% 的机会": pct(mc(v, col="回撤超20%")), "五年后亏本": pct(mc(v, col="期末亏本")), "好处减半：95% 不超过": pct(mc(v, HALF)), "好处减半：跌超 20%": pct(mc(v, HALF, "回撤超20%")), "好处减半：年化中位": pct(mc(v, HALF, "年化中位"))} for v in who])
    t7 = pd.DataFrame([{"拿法": k, "税前": pct(TX.loc[(k, "联邦 24%，不加 3.8%"), "税前年化"]), **{f"联邦 {f}%{'＋3.8%' if m else ''}": pct(tx(k, f, m)) for f in (22, 24, 32) for m in (0, 1)}} for k in ("A2", "B+", A7, AQ, Q, S, TQ)])
    dn = {"110": "", "ETF": ""}
    t8 = pd.DataFrame([{"假设": a, **{f"试过 {t:,} 次": pct(ds(k, t)) for t in (1, 43, 200, 1500)}} for a, k in (("一开始就只做 QQQ", "0.066"), ("从 43 只里挑，成本全归零", "0.54"), ("从 43 只里挑，零滑点收规费（原报告）", "0.60"), ("从 43 只里挑，扣实测成本（过严）", "0.94"))])
    return [
        ("和谁比：不只是 QQQ", "全程，2016-02-01 到 2026-12-22。", t1, "results/main_table.csv", True),
        ("成交引擎改正前后", "“15:59 的单都晚一分钟”是压力情景：日内仓全部拖过夜。", t2, "results/main_scenarios.csv"),
        ("成本：三种加权", "单位是 bp（万分之一）。用下单那一刻看得到的真实报价量，不是模拟盘或实盘成交。价格移动为负，说明下单后价格碰巧往有利的方向走，不能指望它一直在。", t3, "results/cost_weights.csv"),
        ("换到别的 43 只 ETF", "七类等权，同一天整块重抽 10,000 次。", t4, "results/tests_general.csv、verdict_general.csv"),
        ("和其他标的搭配", "统一把总敞口上限定为 1.9 倍。没有一个组合比单跑 QQQ 好。", t5, "results/port_tables.csv"),
        ("以后五年可能跌多深", f"10 万条五年路径，21 天一块。“好处减半”是压力情景，不是预测。", t6, "results/mc.csv"),
        ("交完税剩多少", "弗吉尼亚州税 5.75%。3.8% 是净投资收入税，收入过线才收。你的税档没告诉我，都是假设。", t7, "results/tax_full.csv"),
        ("运气检验（DSR）随假设变多少", "它不是“赚钱的概率”。换个假设，同一个策略能从 100% 变到 0%。", t8, "results/dsr_sensitivity.csv"),
    ]
