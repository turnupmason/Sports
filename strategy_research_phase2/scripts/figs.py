"""第二阶段的图。只读 Raw_Results，不重算。样式沿用第一阶段。"""
import sys

import numpy as np
import pandas as pd

import ev
from ev import HERE, RAW
import charts as P  # 第一阶段的画图工具
from charts import BLUE, DIV, GOOD, INK, P1, PCT, RED, SUB, bars, plt

P.OUT = HERE / "Charts"
P.OUT.mkdir(exist_ok=True)
C5 = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#8c8c8c"]
SPAN = "2016-02-01 至 2026-12-22，本金 1 万美元，修正引擎，每边 1bp，税前"
csv = lambda f, **k: pd.read_csv(RAW / f, index_col=0, **k)
pc = lambda x: f"{x:.1%}"
bp = lambda x: f"{x:.1f}"


def fig(title, sub=SPAN, size=(9, 5), n=(1, 1), **k):
    """标题、说明按英寸定位，图再矮也不重叠。"""
    f, ax = plt.subplots(*n, figsize=size, **k)
    f.suptitle(title, x=.012, y=1 - .1 / size[1], ha="left", va="top", fontsize=14, fontweight="bold")
    f.text(.012, 1 - .42 / size[1], sub, color=SUB, fontsize=9.3, ha="left", va="top")
    return f, ax


def out(f, no, name):
    P.out(f, no, name, 1 - .68 / f.get_figheight())


def lines(ax, D, cols, fmt=None, colors=C5, names=None):
    for c, k in zip(colors, cols):
        ax.plot(D.index, D[k], color=c, lw=1.7)
    P.N.update({k: (names or {}).get(k, k) for k in cols})
    if fmt:
        P.ends(ax, D.index[-1], [(k, float(D[k].dropna().iloc[-1])) for k in cols], fmt)


def group(ax, D, fmt=None, colors=C5, width=.8):
    n = D.shape[1]
    at = np.arange(len(D))
    for i, c in enumerate(D):
        ax.bar(at + (i - (n - 1) / 2) * width / n, D[c], width / n * .92, color=colors[i], label=c)
    ax.set_xticks(at, D.index)
    ax.axhline(0, color="#999", lw=.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.1), ncol=n, fontsize=9)
    if fmt:
        ax.yaxis.set_major_formatter(fmt)


def f1():
    b = pd.read_csv(RAW / "s1_bridge.csv", index_col=[0, 1]).loc["B+"]
    f, ax = fig("B+ 的年化：每修一处变多少", "几乎全部差别来自一处：第一阶段把 TQQQ 滑点按三倍名义金额收，多收了两倍。盘口实测成本见图 4", (9.4, 4.4))
    bars(ax, b.index, b.年化, [C5[4]] + [BLUE] * (len(b) - 1), pc)
    ax.xaxis.set_major_formatter(PCT)
    out(f, 1, "引擎逐项修复")


def f2():
    d = csv("s12_daily.csv", parse_dates=True)
    k = ["B+ 修正版", "省成本版 A2（三份同意才动）", "只有波段", "只有日内", "对照：一直拿 QQQ"]
    e = 1e4 * (1 + d[k]).cumprod()
    f, ax = fig("1 万美元的净值（对数刻度）", SPAN, (10, 5.4))
    lines(ax, e, k, lambda v: f"${v:,.0f}", names={"省成本版 A2（三份同意才动）": "省成本版 A2", "对照：一直拿 QQQ": "一直拿 QQQ"})
    ax.set_yscale("log")
    ax.set_yticks([1e4, 2e4, 4e4, 8e4, 16e4], ["$1万", "$2万", "$4万", "$8万", "$16万"])
    ax.minorticks_off()
    f.subplots_adjust(right=.8)
    ax.margins(x=.0)
    ax.set_xlim(e.index[0], e.index[-1] + pd.Timedelta(days=900))
    out(f, 2, "净值曲线")


def f3():
    d = csv("s12_daily.csv", parse_dates=True)
    k = ["B+ 修正版", "对照：三分之二 QQQ＋短债", "对照：一直拿 QQQ"]
    e = (1 + d[k]).cumprod()
    f, ax = fig("从最高点往下掉了多少", SPAN, (10, 4.2))
    for c, x in zip([C5[0], C5[1], C5[4]], k):
        ax.plot(e.index, e[x] / e[x].cummax() - 1, color=c, lw=1.3, label=x.replace("对照：", ""))
    ax.legend(loc="lower left", ncol=3)
    ax.yaxis.set_major_formatter(PCT)
    out(f, 3, "回撤对比")


def f4():
    q = pd.read_csv(RAW / "s1_quotes.csv").query("秒==5").set_index("代码")
    y = csv("s1_quotes_tqqq_year.csv")
    v = csv("s12_versions.csv").loc[["B+ 修正版", "B 六份", "省成本版 A2（三份同意才动）", "只有日内"]]
    f, ax = fig("真实买卖报价量出来的成本", "左：下单 5 秒后按对手价成交，比回测价贵多少；中：TQQQ 每年的半个价差；右：换成实测成本后的年化", (11.5, 4.2), (1, 3))
    x = pd.Series({"TQQQ": q.平均总成本bp["TQQQ"], "QQQM": q.平均总成本bp["QQQM"], "SGOV": q.平均总成本bp["SGOV"], "QQQ": .35})
    bars(ax[0], x.index, x, BLUE, lambda t: f"{t:.2f}bp")
    ax[0].axvline(1, color=RED, lw=1.2, ls="--")
    ax[0].text(1.02, 3.42, "回测假设 1bp", color=SUB, fontsize=8.5)
    ax[1].bar(y.index.astype(str), y["mean"], color=BLUE, width=.65)
    ax[1].tick_params(axis="x", rotation=60)
    ax[1].set_ylabel("bp")
    ax[1].grid(axis="x", visible=False)
    group(ax[2], pd.DataFrame({"每边 1bp": v.年化.to_numpy(), "盘口实测": v.盘口实测成本年化.to_numpy()}, ["B+", "B", "A2", "只有日内"]), PCT, [C5[4], BLUE])
    out(f, 4, "盘口实测成本")


def f5():
    d = csv("s2_cost_sensitivity.csv").T
    d.index = [0, .5, 1, 2, 3, 5]
    k = ["18 B+（修正版）", "17 B（QQQ 成交，无短债）", "08 日内多空（TQQQ 成交）", "05 日内（QQQ 成交，原始）", "09 波段四条"]
    f, ax = fig("每边滑点从 0 到 5bp，年化怎么变", "滑点按实际成交金额收。QQQ 版一年要换手约 486 倍，对成本敏感得多；但 QQQ 的真实成本只有约 0.35bp", (9.6, 5))
    lines(ax, d, k, pc, names={"18 B+（修正版）": "B+", "17 B（QQQ 成交，无短债）": "B", "08 日内多空（TQQQ 成交）": "日内 TQQQ", "05 日内（QQQ 成交，原始）": "日内 QQQ", "09 波段四条": "波段"})
    ax.axhline(0, color="#999", lw=.8)
    ax.set_xlabel("每边滑点（bp）")
    ax.set_xlim(0, 6)
    ax.yaxis.set_major_formatter(PCT)
    out(f, 5, "成本敏感度")


def f6():
    a = csv("s2_attribution.csv")
    a = a[a.index != "日内·取整差"]
    f, ax = fig("B+ 每年赚的钱从哪来（算术年收益，全部加起来正好等于总收益）", "“市场上涨”＝波段的平均仓位乘 QQQ 涨跌；“择时”＝四条规则挑日子多赚的部分", (11, 4.6), (1, 2), gridspec_kw={"width_ratios": [1.5, 1]})
    bars(ax[0], a.index, a.算术年贡献, [GOOD if v > 0 else RED for v in a.算术年贡献], pc)
    ax[0].set_xticks([-.05, 0, .05, .1, .15])
    ax[0].xaxis.set_major_formatter(PCT)
    r = a.风险贡献占比[abs(a.风险贡献占比) > .01]
    bars(ax[1], [x.split("（")[0] for x in r.index], r, BLUE, lambda v: f"{v:.0%}")
    ax[1].set_title("占组合波动的比例", fontsize=10.5)
    ax[1].xaxis.set_major_formatter(PCT)
    out(f, 6, "盈利来源拆解")


def f7():
    b = csv("s2_bear.csv")
    y = b.loc[[str(k) for k in range(2016, 2027)], ["QQQ", "日内净", "波段毛"]]
    y.columns = ["QQQ", "日内（扣成本）", "波段"]
    f, ax = fig("逐年：日内在 2018、2022 顶住，波段在牛市赚钱", "2016 年从 2 月起，2026 年到 12 月 22 日", (11, 4.6))
    group(ax, y, PCT, [C5[4], C5[0], C5[1]])
    out(f, 7, "逐年两条腿")


def f8():
    b = csv("s2_bear.csv")
    k = [x for x in b.index if "天，日均" in x]
    y = b.loc[k, ["日内净", "波段毛"]] * 1e4
    y.index = [x.split("（")[0].replace("QQQ 当天", "") + "\n" + x.split("（")[1].split("，")[0] for x in k]
    y.columns = ["日内（扣成本）", "波段"]
    f, ax = fig("QQQ 当天涨跌多少时，两条腿平均赚赔多少（占净值，bp）", "日内在大跌大涨日都赚，在小涨小跌的平静日赔：它赚的是“走得远”，不是方向", (10, 4.4))
    group(ax, y, None, [C5[0], C5[1]])
    out(f, 8, "大跌日保护")


def f9():
    c = csv("s2_concentration.csv")
    k = {"原测法：日内每份、波段每条规则混在一起取前 0.5%": "第一阶段测法：混在一起取前 0.5%（70 笔，64 笔是波段）", "日内每份：删最赚的 0.5%": "日内每份，前 0.5%", "日内六份合并成一笔持仓：删最赚的 0.5%": "日内六份合并成一笔，前 0.5%", "波段每条规则：删最赚的 0.5%": "波段每条规则，前 0.5%", "波段四条合并成一笔持仓：删最赚的 5.0%": "波段四条合并成一笔，前 5%（5 笔）", "按交易日：删组合最赚的 0.5% 天": "按交易日，前 0.5%", "按交易日：删组合最赚的 1.0% 天": "按交易日，前 1%", "对照：QQQ 自己删最赚的 1.0% 天": "对照：QQQ 自己删最赚的 1% 天"}
    v = c.删后组合年化[list(k)]
    f, ax = fig("删掉最赚的单子后，组合年化还剩多少", f"原来 {c.原组合年化.iloc[0]:.1%}。混在一起删，删掉的几乎全是波段的大单，所以看着像“全靠运气”；分开删就不是", (10, 4.6))
    bars(ax, list(k.values()), v, [RED] + [BLUE] * 6 + [C5[4]], pc)
    ax.xaxis.set_major_formatter(PCT)
    out(f, 9, "盈利集中度")


def f10():
    g = pd.read_csv(RAW / "s3_groups.csv", index_col=[0, 1])
    f, ax = fig("日内每笔净赚多少（bp，占成交金额），前后两段分开", "没有一组能提前认出来、又两段都亏：所以没有可以直接砍掉的“废单”", (11.5, 4.4), (1, 3))
    for a, (k, t) in zip(ax, (("交易时间", "开仓时间"), ("突破幅度（bp）", "突破幅度"), ("已穿越均价线次数", "当天已穿越均价线几次"))):
        x = g.loc[k, ["前半段每笔净bp", "后半段每笔净bp"]]
        if k == "已穿越均价线次数":
            x = x.loc[["0–3", "4–7", "8–11", "12–19", "20 次以上"]]
        if k == "交易时间":
            x = x.loc[["9:59–10:28"] + [i for i in x.index if i != "9:59–10:28"]]
        x.columns = ["2016–20", "2021–26"]
        x.index = [i.replace("（最小）", "\n最小").replace("（最大）", "\n最大").replace("–", "–\n") for i in x.index]
        group(a, x, None, [C5[4], BLUE])
        a.set_title(t, fontsize=10.5, pad=22)
        a.tick_params(axis="x", labelsize=7.5)
    out(f, 10, "日内分组")


def f11():
    k = csv("s3_frontier.csv")
    f, ax = fig("省换手的效率前沿：33 个登记过的办法", "横轴＝换手少了多少；纵轴＝夏普变化。右上角才是好办法。换手减少 30% 以上还不掉夏普的只有 S2", (10, 5))
    ax.scatter(k.换手减少, k.夏普变化, s=46, color=[GOOD if i == "A2" else C5[1] if i == "S2" else "#9db8d9" for i in k.index], edgecolor="white", zorder=3)
    for i in k.index:
        ax.annotate(i, (k.换手减少[i], k.夏普变化[i]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK if i in ("A2", "S2") else SUB, fontweight="bold" if i in ("A2", "S2") else "normal")
    ax.axhline(0, color="#999", lw=.8)
    ax.axvline(.3, color=RED, lw=1, ls="--")
    ax.text(.303, .075, "目标：少 30%", color=SUB, fontsize=9)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("换手减少"); ax.set_ylabel("夏普变化")
    out(f, 11, "效率前沿")


def f12():
    t = pd.concat([csv(f"exp_{k}.csv") for k in ("3", "4", "5", "5b", "6", "7")])
    t = t[(t.index != "对照") & (t.index != "E1")].sort_values("夏普差")
    f, ax = fig("全部 74 个整套改法：夏普比 B+ 高还是低（90% 区间）", "绿＝按登记标准算“可靠改进”，橙＝“有研究价值”，其余没通过。编号对照见实验登记表", (10, 13))
    at = np.arange(len(t))
    c = [GOOD if v == "可靠改进" else C5[1] if v == "有研究价值" else "#9db8d9" for v in t.结论]
    ax.hlines(at, t["差5%"], t["差95%"], color=c, lw=2)
    ax.scatter(t.夏普差, at, color=c, s=22, zorder=3)
    ax.set_yticks(at, [f"{i} {str(s_)[:22]}" for i, s_ in zip(t.index, t.设置)], fontsize=7.6)
    ax.axvline(0, color="#777", lw=1)
    ax.set_ylim(-1, len(t))
    ax.grid(axis="y", visible=False)
    out(f, 12, "全部实验")


def f13():
    f, ax = fig("日内单独的滚动夏普", "窗口越长越稳：24、36 个月窗口从来没有低于 0；3 个月窗口有四分之一时间是负的", (10, 4.6))
    for c, m in zip([C5[4], C5[1], C5[0]], (6, 12, 36)):
        o = pd.read_parquet(RAW / f"s4_rolling_{m}m.parquet")
        ax.plot(o.index, o.夏普, color=c, lw=1.4, label=f"{m} 个月")
    ax.axhline(0, color="#777", lw=1)
    ax.legend(ncol=3)
    out(f, 13, "日内滚动夏普")


def f14():
    a = csv("s4_questions.csv")
    k = [i for i in a.index if "开收涨跌幅" in i]
    f, ax = fig("日内赚的钱全在趋势最强的那五分之一天", "按当天开盘到收盘走了多远分五档（事后才知道，不能拿来做单），柱高＝对年收益的贡献（百分点）", (9, 4))
    v = a.loc[k, "算术年净%"]
    ax.bar(["最平静 1/5", "第 2 档", "第 3 档", "第 4 档", "趋势最强 1/5"], v, color=[RED if x < 0 else GOOD for x in v], width=.6)
    for i, x in enumerate(v):
        ax.text(i, x + (1 if x > 0 else -3), f"{x:+.1f}", ha="center", fontsize=10)
    ax.set_ylim(-14, 43)
    ax.axhline(0, color="#999", lw=.8)
    ax.grid(axis="x", visible=False)
    out(f, 14, "日内靠趋势日")


def f15():
    u = csv("s5_univariate.csv").sort_values("高半−低半（按天t）")
    f, ax = fig("18 类实时特征能不能分出好坏单子", "点＝特征高的一半减低的一半（按天 t 值）。绝对值要过 3 左右，20 个一起看才不算巧合；没有一个到", (9.6, 6.2))
    at = np.arange(len(u))
    ax.axvspan(-3, 3, color="#f4f6f9", zorder=0)
    ax.hlines(at, u["2016-20 t"], u["2021-26 t"], color="#d5dbe3", lw=2)
    ax.scatter(u["2016-20 t"], at, color=C5[4], s=30, label="2016–20", zorder=3)
    ax.scatter(u["2021-26 t"], at, color=C5[1], s=30, label="2021–26", zorder=3)
    ax.scatter(u["高半−低半（按天t）"], at, color=BLUE, s=48, label="全部", zorder=4)
    ax.set_yticks(at, u.index, fontsize=9)
    ax.axvline(0, color="#777", lw=1)
    ax.set_xlim(-4, 4)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    out(f, 15, "特征单变量")


def f16():
    r = csv("s5_regimes.csv")[["2016-20每笔", "2021-26每笔"]]
    r.columns = ["2016–20", "2021–26"]
    r.index = [i.replace("（", "\n（") for i in r.index]
    f, ax = fig("六种行情下，日内每笔净赚多少（占净值，bp）", "行情按判断那一刻已知的数据归类。“极端风险”和“高波动震荡”差一些，但没有哪种稳定亏", (11, 4.4))
    group(ax, r, None, [C5[4], BLUE])
    ax.tick_params(axis="x", labelsize=8)
    out(f, 16, "六种行情")


def f17():
    a = pd.read_csv(RAW / "s5_models_auc.csv", index_col=0)
    f, ax = fig("机器学习：训练时像会，第二年就不会了", "AUC 0.5＝瞎猜。逐年往前滚，只用以前的数据训练。实线＝第二年真实表现，虚线＝训练时", (9.6, 4.4))
    for c, m in ((C5[0], "逻辑回归"), (C5[1], "树模型")):
        ax.plot(a.index, a[f"{m} 训练AUC"], color=c, lw=1.4, ls="--", label=f"{m}·训练")
        ax.plot(a.index, a[f"{m} 第二年AUC"], color=c, lw=2, label=f"{m}·第二年")
    ax.axhline(.5, color="#777", lw=1)
    ax.set_ylim(.48, .72)
    ax.legend(ncol=2)
    out(f, 17, "机器学习")


def f18():
    c = pd.read_csv(RAW / "s6_corr.csv", index_col=[0, 1]).loc["日收益相关"]
    r = csv("s6_rules.csv").astype(float)
    f, ax = fig("四条波段规则", "左：日收益相关。MACD 和 50 日线几乎是同一条规则。右：各在什么市场里赚钱（日均 bp，1 倍仓位）", (11.5, 4.6), (1, 2), gridspec_kw={"width_ratios": [1, 1.5]})
    ax[0].imshow(c, cmap=DIV, vmin=-1, vmax=1)
    ax[0].set_xticks(range(4), c.columns, fontsize=8.5); ax[0].set_yticks(range(4), c.index, fontsize=8.5)
    ax[0].grid(False)
    for i in range(4):
        for j in range(4):
            ax[0].text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", color="white" if c.iloc[i, j] > .7 else INK)
    x = r.loc[[i for i in r.index if "日均bp" in i]].T
    x.columns = [i.split("（")[0] for i in x.columns]
    group(ax[1], x[["熊市", "震荡", "牛市"]], None, [C5[1], C5[4], C5[2]])
    out(f, 18, "波段四条规则")


def f19():
    c = csv("s7_caps.csv")
    f, ax = fig("总敞口上限从 1.0 到 2.0 倍", "放大上限，收益和夏普一起涨，回撤没有跟着变大：上限主要是在给日内留额度", (10, 3.9), (1, 3))
    for a, (k, t, m) in zip(ax, (("年化", "年化", PCT), ("夏普", "夏普", None), ("回撤", "最大回撤", PCT))):
        a.plot(c.index, c[k], color=BLUE, lw=2, marker="o")
        a.axvline(1.9, color=SUB, lw=1, ls="--")
        a.set_title(t, fontsize=10.5)
        if m:
            a.yaxis.set_major_formatter(m)
    ax[2].set_ylim(.1, .18)
    out(f, 19, "敞口上限")


def f20():
    t = csv("s8_third.csv")
    f, ax = fig("第三种来源：17 个登记设置，没有一个合格", "合格区＝和 B+ 相关低于 0.3、单独的夏普够高（t 过 2，约 0.61）。黄金最接近，但 t 只有 1.8", (10, 5))
    ax.axhspan(.61, 1, xmin=0, xmax=(.3 + .12) / .67, color="#e9f7ee", zorder=0)
    fam = {"日内均值回归": C5[1], "跳空回补": C5[2], "隔夜收益": C5[3], "资产间强弱": C5[0], "防守资产": C5[4]}
    for k, c in fam.items():
        g = t[t.方向 == k]
        ax.scatter(g["和B+相关"], g.夏普, color=c, s=55, label=k, edgecolor="white", zorder=3)
        for i in g.index:
            ax.annotate(i, (g["和B+相关"][i], g.夏普[i]), xytext=(6, 3), textcoords="offset points", fontsize=8.5)
    ax.axhline(0, color="#777", lw=1)
    ax.set_xlim(-.12, .55); ax.set_ylim(-1.15, .85)
    ax.set_xlabel("和 B+ 的日相关"); ax.set_ylabel("单独做的夏普（扣成本）")
    ax.legend(loc="lower right")
    out(f, 20, "第三种来源")


def f21():
    w = pd.read_csv(RAW / "s8_mr_why.csv", index_col=[0, 1])
    k = "反着做、拿30分钟 毛bp"
    x = pd.DataFrame({"还在噪音区里（均值回归想做的地方）": w.loc["噪音区里面、全部", k].to_numpy(), "其中：震荡日": w.loc["噪音区里面、震荡（穿越4次以上且效率低）", k].to_numpy(), "已走出噪音区（突破策略做的地方）": w.loc["噪音区外面（突破那边）", k].to_numpy()}, ["0–¼", "¼–½", "½–¾", "¾–1", "1 以上"])
    f, ax = fig("日内均值回归为什么不赚：价格离均价线再远，也不怎么回来", "横轴＝离均价线几个噪音宽；柱高＝反着做拿 30 分钟的平均毛利（QQQ，bp）。红线＝QQQ 来回真实成本约 0.7bp", (10.5, 4.6))
    group(ax, x, None, [C5[1], C5[4], C5[0]])
    ax.axhline(.7, color=RED, lw=1.2, ls="--")
    out(f, 21, "均值回归归因")


def f22():
    p = pd.read_csv(RAW / "s11_nested_picks.csv", index_col=0)
    f, ax = fig("每年只用过去的数据挑“最好的改法”，第二年真比 B+ 好吗", "柱子＝第二年的夏普。标签是当年挑中的改法编号", (10, 4.2))
    group(ax, p[["这一年夏普", "这一年 B+ 夏普"]].rename(columns={"这一年夏普": "挑中的改法", "这一年 B+ 夏普": "一直用 B+"}), None, [C5[1], BLUE])
    ax.set_xticks(range(len(p)), [f"{y}\n{c}" for y, c in zip(p.index, p.挑中)])
    out(f, 22, "嵌套往前滚")


def f23():
    c = csv("s12_A2_checks.csv")
    k = [i for i in c.index if "同时改主意" in i]
    d = c.loc[[i for i in c.index if i in ("原样", "晚 1 分钟", "晚 3 分钟", "每边 2bp", "每边 3bp", "盘口实测成本", "零成本")], ["B+ 年化", "A2 年化"]]
    d.columns = ["B+", "A2"]
    f, ax = fig("候选 A2 结实不结实", "左：六份里要几份同时改主意才动单（1＝现在的 B+，3＝A2）。4 份时又变差，说明有运气成分。右：换条件后的年化", (11, 4.3), (1, 2))
    ax[0].plot(range(1, 7), c.夏普[k], color=BLUE, lw=2, marker="o")
    ax[0].scatter([3], [c.夏普[k].iloc[2]], color=GOOD, s=90, zorder=4)
    ax[0].set_ylabel("夏普"); ax[0].set_xlabel("至少几份同意")
    group(ax[1], d, PCT, [C5[4], GOOD])
    ax[1].tick_params(axis="x", labelsize=8)
    out(f, 23, "候选A2检查")


def f24():
    v = csv("s12_versions.csv")
    k = [i for i in v.index if "旧引擎" not in i]
    x = v.loc[k, ["模拟5年回撤中位", "模拟5年回撤P95", "模拟5年回撤P99"]].astype(float)
    x.index = [i.split("（")[0].replace("对照：", "") for i in k]
    x.columns = ["一半机会不超过", "95% 机会不超过", "99% 机会不超过"]
    f, ax = fig("往后 5 年可能碰到的最大回撤（打乱历史重排 5,000 次）", "把历史每 21 天一块重新拼。真实未来可能比历史更差", (12, 4.8))
    group(ax, x, PCT, ["#a9cbf4", BLUE, "#0d3a70"])
    ax.set_xticks(range(len(x)), [i.replace("版 ", "版\n").replace("三分之二 QQQ＋短债", "2/3 QQQ\n＋短债") for i in x.index], fontsize=8)
    out(f, 24, "模拟回撤")


if __name__ == "__main__":
    want = sys.argv[1:]
    for k, g in list(globals().items()):
        if k[0] == "f" and k[1:].isdigit() and (not want or k[1:] in want):
            g()
    print(len(P.MADE), "张")
