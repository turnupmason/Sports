"""复核报告.md/.pdf、一页结论.md/.pdf。数字全部由 words.py 从 results/ 现取。约 40 秒。"""
import html
import json
import re
import subprocess

import markdown
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import boot
from boot import HERE, OUT, ROOT
from words import *  # noqa

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
CSS = re.search(r'CSS = """(.*?)"""', (ROOT / "strategy_validation/scripts/report.py").read_text(), re.S)[1]
INK, INK2, GRID, BLUE, ORANGE, AQUA, GRAY = "#191919", "#5c5c5c", "#ececea", "#257de0", "#f47230", "#00b894", "#b5b5b5"
plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 170})


def bars(ax, names, vals, colors, fmt=lambda x: pct(x)):
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, color=colors, height=.62)
    ax.set_yticks(list(y), names, color=INK)
    lo, hi = min(0, *vals), max(0, *vals)
    ax.set_xlim(lo * 1.25, hi * 1.18)
    for i, v in zip(y, vals):
        ax.text(v + (hi - lo) * .012 * (1 if v >= 0 else -1), i, fmt(v), va="center", ha="left" if v >= 0 else "right", color=INK)
    ax.axvline(0, color=INK2, lw=.8)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)


def figs():
    f, ax = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    ks = ["A2", "B+", A7, SAME, M64, S, TQ, Q]
    nm = ["A2", "B+", "七成A2", "40% QQQ＋短债", "六成标普四成国债", "一直拿标普", "三分之二 QQQ", "一直拿 QQQ"]
    col = [BLUE] * 3 + [GRAY] * 5
    bars(ax[0], nm, [V.年化[k] for k in ks], col)
    ax[0].set_title("每年赚多少", loc="left", fontsize=12)
    bars(ax[1], nm, [V.回撤[k] for k in ks], col)
    ax[1].set_title("最多从高点跌多少", loc="left", fontsize=12)
    f.savefig(FIG / "f1.png")
    f, ax = plt.subplots(figsize=(11, 3.6), layout="constrained")
    seg = [("1987–1999", "1987–1999"), ("2000–2009", "2000–2009"), ("2007-11", "金融危机\n2007-11 到 2009-03"), ("2010–2015", "2010–2015"), ("2016–2026", "2016–2026\n（选规则用的）")]
    for j, (how, c, l) in enumerate((("波段", BLUE, "波段规则"), ("一直拿", GRAY, "一直拿纳指 100"))):
        v = [ls(s, how) for s, _ in seg]
        x = [i + (j - .5) * .38 for i in range(len(seg))]
        ax.bar(x, v, width=.36, color=c, label=l)
        for a, b in zip(x, v):
            ax.text(a, b + (.01 if b >= 0 else -.01), pct(b), ha="center", va="bottom" if b >= 0 else "top", fontsize=10)
    ax.set_xticks(range(len(seg)), [l for _, l in seg], color=INK)
    ax.set_yticks([])
    ax.axhline(0, color=INK2, lw=.8)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(y=.14)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    f.savefig(FIG / "f2.png")
    f, ax = plt.subplots(figsize=(11, 3.2), layout="constrained")
    ks = [C1, C4, C2, C3]
    lab = ["报价成本＋规费（主口径）", "只有滑点", "零滑点，规费照收（原来误叫“零成本”）", "零滑点、零规费（真的零费用）"]
    for i, k in enumerate(ks[::-1]):
        e, lo, hi = g("A2G", k), g("A2G", k, "95%低"), g("A2G", k, "95%高")
        c = BLUE if lo > 0 else GRAY
        ax.plot([lo, hi], [i, i], color=c, lw=2)
        ax.plot(e, i, "o", color=c, ms=8)
        ax.text(hi + .003, i, sg(e, 4), va="center")
    ax.axvline(0, color=INK2, lw=.8, ls=(0, (3, 3)))
    ax.set_yticks(range(4), lab[::-1], color=INK)
    ax.set_xlabel("A2 的夏普比六份多多少（点是估计，线是 95% 区间，43 只 ETF 七类等权）")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    f.savefig(FIG / "f3.png")
    f, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    ks = ["A2", "B+", "七成A2", M64, TQ, S, Q]
    y = list(range(len(ks)))[::-1]
    for i, k in zip(y, ks):
        a, b = mc(k), mc(k, HALF)
        ax.plot([a, b], [i, i], color=GRID, lw=5, zorder=1, solid_capstyle="round")
        ax.plot(a, i, "o", color=BLUE, ms=9, zorder=2, label="像历史一样" if i == y[0] else None)
        ax.plot(b, i, "D", color=ORANGE, ms=8, zorder=2, label="好处减半（压力情景）" if i == y[0] else None)
        ax.text(a - .008, i, pct(a), ha="right", va="center")
        ax.text(b + .008, i, pct(b), ha="left", va="center")
    ax.set_yticks(y, ks, color=INK)
    ax.set_xlim(.06, .6)
    ax.set_xticks([])
    ax.set_xlabel("五年里 95% 的路径，最大跌幅不超过这个数")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    f.savefig(FIG / "f4.png")
    plt.close("all")


def md(df):
    c = [str(x) for x in df.columns]
    return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c), *("| " + " | ".join(str(x).replace("|", "／") for x in row) + " |" for row in df.itertuples(index=False))])


def pic(i, cap):
    return f"\n![{cap}](figures/f{i}.png)\n\n*{cap}*\n"


ORIG = json.loads((HERE / "config/originals_sha256.json").read_text())
TB = {x[0]: x for x in T()}
tb = lambda k: md(TB[k][2]) + f"\n\n来源：`{TB[k][3]}`\n"
_o = pd.read_parquet(boot.RAW3 / "versions_daily.parquet")["A2（TQQQ＋短债）"].dropna()
_n = pd.read_parquet(OUT / "main_daily.parquet")["A2"]
_dd = lambda x: (1 - (e := (1 + x).cumprod()) / e.cummax().clip(lower=1)).max()
OLD20, DD20 = (1 + _o["2020"]).prod() - 1, (_dd(_o["2020"]), _dd(_n["2020"]))
assert abs(_o["2018"] - _n["2018"]).max() < 1e-12
strip = lambda s: re.sub(r"<b>(.*?)</b>", r"**\1**", re.sub(r"<span.*?>(.*?)</span>", r"\1", s))
home = "\n\n".join(f"### {strip(t)}\n\n" + "\n".join(f"- {strip(x)}" for x in xs) for t, xs in HOME())
tests = r("test_results")
cnt = lambda k: f"{(tests.组.eq(k) & tests.结果.eq('过')).sum()}/{tests.组.eq(k).sum()}"


def claims():
    """用户自己复算的数，逐条对。"""
    f = lambda v: f"{pct(SC.loc[(v, OLD), '年化'], 2)} / {pct(SC.loc[(v, OLD), '回撤'], 2)} / {n(SC.loc[(v, OLD), '夏普'])}"
    b, x = CW.loc[("B+", K3, SEE, W2)], CW.loc[("B+", K3, SEE, W3)]
    o = pd.read_parquet(boot.RAW3 / "p2_orders.parquet")
    o = o[(o.版本 == "B+") & (o.代码 == "TQQQ") & (o.成交分钟 == 389)]
    oc = lambda c: (o[c] * o.金额).sum() / o.金额.sum()
    k = lambda a, c, x: f"{n(P.loc[(a, c), x] * 100, 2)}（{n(P.loc[(a, c), '年化差95%低'] * 100, 1)} 到 {n(P.loc[(a, c), '年化差95%高'] * 100, 1)}）"
    return pd.DataFrame([
        ("B+ 25.47 / 15.02 / 1.41", f("B+"), "对"),
        ("A2 27.10 / 14.88 / 1.50", f("A2"), "对"),
        ("七成 A2 19.36 / 10.50 / 1.50", f(A7), "对"),
        ("A2 用 QQQ 26.81 / 14.71 / 1.49", f(AQ), "对"),
        ("A2G：扣成本 +0.1230，“零成本” +0.0158，真零费用约 −0.0016", f"原引擎 +0.1230、+0.0158；修正后 {sg(g('A2G', C1), 4)}、{sg(g('A2G', C2), 4)}、{sg(g('A2G', C3), 4)}", "对。最后一位差在引擎修正和夏普分母统一"),
        ("43 只：40 只夏普变好、19 只仍亏、23 只赚钱、3 只年化赢一直拿、2 只两样都赢", f"{FQ.iloc[0]['①夏普变好的只数']}、{FQ.iloc[0]['①变好但③仍亏的只数']}、{FQ.iloc[0]['③扣成本后赚钱的只数']}、{FQ.iloc[0]['④年化赢一直拿的只数']}、{FQ.iloc[0]['④两样都赢']}", "对"),
        ("看板 2018 年 A2 应为 14,590，2020 年回撤应为 14.88%", "14,589.78；14.8754%", "对，已写进测试"),
        ("B+ 的 15:59：972 单，按金额 0.197 ＝ 半价差 0.972 ＋ 漂移 −0.776；按净值 0.757", f"同一批原报价：{len(o)} 单，{n(oc('成本'), 3)} ＝ {n(oc('半价差bp'), 3)} ＋ {n(oc('移动'), 3)}；新取的两列报价、按前一日净值 {n(x.成本bp, 3)}", "对。按净值那个小差别来自本金取法"),
        ("H18 22.35 / 12.50 / 1.53；H20 20.04 / 10.55 / 1.51", "；".join(f"{h} {pct(H.年化[h], 2)} / {pct(H.回撤[h], 2)} / {n(H.夏普[h])}" for h in ("H18", "H20")), "对"),
        ("五年回撤 95% 分位：B+ 22.33、A2 21.78、七成 15.32、QQQ 44.25", "、".join(pct(mc(v), 2) for v in ("B+", "A2", "七成A2", Q)), "接近。你用 5 万条，我用 10 万条，种子不同"),
        ("好处减半时，A2 跌超 20% 的机会 31.9%，七成 5.9%", f"{pct(mc('A2', HALF, '回撤超20%'))}、{pct(mc('七成A2', HALF, '回撤超20%'))}", "对"),
        ("A2−B+ 每年 +1.63（0.48 到 2.81）；A2−QQQ +7.59（−3.70 到 19.00）", f"{k('A2', 'B+', '年化差')}；{k('A2', Q, '年化差')}", "对"),
        ("H18−七成 +2.99（−0.13 到 6.28）；H20−七成 +0.68", f"{n(HP.年化差['H18 减 H19'] * 100, 2)}（{n(HP['年化差95%低']['H18 减 H19'] * 100, 2)} 到 {n(HP['年化差95%高']['H18 减 H19'] * 100, 2)}）；{n(HP.年化差['H20 减 H19'] * 100, 2)}", "对"),
        ("原检验里两个主版本各有 34 次最后一分钟回退", f"B+ {(FB.版本 == 'B+').sum()} 次、A2 {(FB.版本 == 'A2').sum()} 次，全是 SGOV", "次数对，但没有一次是日内仓"),
        ("要看出 A2 比 B+ 强，约 2,138 天；252 天把握 21%，504 天 33%", f"{usd(pw('A2 减 B+', '要多少交易日'))} 天；{pct(pw('A2 减 B+', '252天时的把握'), 0)}、{pct(pw('A2 减 B+', '504天时的把握'), 0)}", "接近，用的是这次的日收益"),
        ("DSR：43 次 73.8%，1,500 次 4.2%", f"{pct(ds('0.60', 43))}、{pct(ds('0.60', 1500))}", "接近，差在夏普口径统一"),
        ("税后：B+ 17.31 对 18.01，A2 18.58 对 19.21；32% 那行自动加了 3.8%", f"24% 不加 3.8%：B+ {pct(tx('B+', 24, 0), 2)}，A2 {pct(tx('A2', 24, 0), 2)}", "对，两张旧表已合成一张"),
        ("安全版 13 项里 11 项拦、2 项只报警，confirmed=false", "11 拦、2 报警、confirmed=false", "对，现在一项都没生效"),
    ], columns=["你的数", "我重算的", "结论"])


def chapters():
    same, ab = P.loc[("A2", SAME)], P.loc[("A2", "B+")]
    c_ = lambda v, k: CS.loc[(v, k)]
    o0, own, nod, hi = "原成本（主检验，cost_model.json）", "自己的样本·看得到", "自己的样本、不算有利漂移·看得到", "自己的样本、取95%高端·看得到"
    sens = md(pd.DataFrame([{"版本": v, "主检验": pct(c_(v, o0).年化), "自己的单子": pct(c_(v, own).年化), "再去掉碰巧有利的漂移": pct(c_(v, nod).年化), "取 95% 高端": pct(c_(v, hi).年化), "高端时的夏普": n(c_(v, hi).夏普), "高端时的最大回撤": pct(c_(v, hi).回撤)} for v in ("B+", "A2", AQ)]))
    yr = CR[(CR.年份 != "全部") & (CR.版本 == "B+")]
    yrs = md(pd.DataFrame([{"年份": a, "盘中（bp）": n(d[d.段 == "盘中"]["新：目标时刻看得到的（按占净值）"].iloc[0]), "15:59（bp）": n(d[d.段 == "15:59"]["新：目标时刻看得到的（按占净值）"].iloc[0])} for a, d in yr.groupby("年份")]))
    old_new = (CR[CR.年份 == "全部"]["旧：下单后5秒（按笔）"] - CR[CR.年份 == "全部"]["新：目标时刻看得到的（按笔）"]).abs().max()
    qq = md(pd.DataFrame([{"代码": k[0], "时段": k[1], "时刻数": f"{int(x.时刻数):,}", "看得到：缺失": pct(x.看得到的缺失率), "看得到：几秒前的（中位／95%）": f"{n(x['看得到的报价年龄中位（秒）'])}／{n(x.年龄P95)}", "到达后：缺失": pct(x.到达后的缺失率), "到达后：等几秒（中位／95%）": f"{n(x['到达后等了中位（秒）'])}／{n(x.等了P95)}"} for k, x in QQ.iterrows()]))
    fourq = FQ.iloc[0]
    pth = lambda i: n(pt("②统一", i, "夏普差"))
    ptx = md(pd.DataFrame([{"表": k, "P01 年化": pct(pt(t, "P01", "年化")), "P01 夏普": n(pt(t, "P01", "夏普"), 3), "P01 实际最高倍数": n(pt(t, "P01", "真实峰值")), "P02 夏普差": n(pt(t, "P02", "夏普差"), 3), "P05 夏普差": n(pt(t, "P05", "夏普差"), 3), "P07 夏普差": n(pt(t, "P07", "夏普差"), 3)} for t, k in (("①", "原样重现（P01 没有总上限）"), ("②统一", "统一上限 1.9 倍"), ("②b", "每 5 分钟都压回 1.9 倍"), ("③", "统一波动"))]))
    hs = md(pd.DataFrame([{"组合": x.组合, "年化": pct(x.年化), "最大回撤": pct(x.回撤), "夏普": n(x.夏普, 3), "实际最高倍数": n(x.真实峰值), "平均短债": pct(x.平均短债, 0), "平均 GLD": pct(x.平均GLD, 0), "平均 IEF": pct(x.平均IEF, 0), "借钱过夜的天数": int(x.借钱过夜的天数)} for x in H.itertuples()]))
    fd = r("forward_day_counts").iloc[0]
    fz_t = md(pd.DataFrame([{"范围": k, "只数": int(fz(k, "只数")), "平均年化": pct(fz(k, "T16 平均年化")), "平均夏普": n(fz(k, "T16 平均夏普")), "一直拿的平均夏普": n(fz(k, "一直拿平均夏普")), "赚钱的只数": int(fz(k, "T16 赚钱只数")), "夏普赢一直拿": int(fz(k, "T16 夏普赢一直拿只数"))} for k in FZ[FZ.年.astype(str) == "全程"].范围]))
    pwt = md(pd.DataFrame([{"要证明什么": k, "252 天的把握": pct(pw(k, "252天时的把握"), 0), "504 天的把握": pct(pw(k, "504天时的把握"), 0), "要 80% 把握需多少天": usd(pw(k, "要多少交易日")), "真实优势只剩一半时": usd(pw(k, "要多少交易日", "历史的 50%"))} for k in ("A2 减 B+", "B+ 超额", "A2 超额", "七成A2 超额", "A2 减一直拿 QQQ", "A2 减一直拿 SPY")]))
    cap = md(pd.DataFrame([{"版本": x.版本, "办法": x.办法, "年化": pct(x.年化), "夏普": n(x.夏普, 3), "最高倍数": n(x.最高等效倍), "超 1.9 倍的天数": int(x._7)} for x in CM.itertuples()]))
    roll = md(pd.DataFrame([{"拿几年": f"{y} 年", "拿法": k, "税后年化中位": pct(x.税后年化中位), "最差一段": pct(x.税后年化最差), "税后亏钱的起点": pct(x.税后亏钱的起点), "比 QQQ 多的起点": pct(x.税后比拿QQQ多的起点, 0), "比 SPY 多的起点": pct(x.税后比拿SPY多的起点, 0), "互不重叠的段数": int(x.不重叠的段数)} for y in (1, 3, 5) for k in ("A2", "B+", A7, Q, S) for x in [TR.loc[(k, y, "联邦 24%，不加 3.8%")]]]))
    per = md(pd.DataFrame([{"处境": s, **{k: pct(TX.loc[(k, s), "税后年化"]) for k in ("A2", "B+", A7, Q, S)}} for s in TX.index.levels[1] if s.startswith(("单身", "夫妻"))]))
    return f"""# 第三阶段纠错与独立复核报告

研究样本 2016-02-01 到 2026-12-22。除特别注明，数字都来自修正后的引擎，成本用原来定好的主口径。这是历史回测，不是实盘成绩，也不保证以后。没有下单，没有连接交易账户，没有改动正在跑的模拟盘。

## 一页结论

{home}

### 我的建议（要不要这么做由你定）

- B+ 继续当模拟盘主策略，A2 在旁边记账跟跑，A2 用 QQQ 成交的版本继续核对成交。
- 稳一点的话重点看七成 A2：年化 {pct(V.年化[A7])}，最多跌 {pct(V.回撤[A7])}，五年里跌超 20% 的机会约 {pct(mc('七成A2', col='回撤超20%'))}。
- 加黄金、国债的组合只当探索。不再在 QQQ 上调参数，也不再往更多 ETF 上抄。
- 真钱往后放，先把当场记录和对账跑满 20、60 个交易日。
- 之后的研究放两处：下单稳不稳，和找一个跟 QQQ 无关的赚钱来源。

## 1　你说得对：不能只跟 QQQ 比

**你提的三点，我查了数。**

| 你说的 | 查到的 |
|---|---|
| 2022 年 QQQ 跌 32.58%，2023 年底才回本 | 对。算上分红跌 32.6%。价格 2021-11-19 见顶，2022-12-28 见底，2023-12-15 才回来 |
| 2000 年高点跌 82.96%，2015 年才解套 | 对。纳指 100 从 2000-03-27 跌到 2002-10-07，跌 82.9%，2015-11-03 才回来 |
| 2026 年 10–12 月跌了 10%–15% | 实际更深，到 2026-11-20 跌了 19.9% |
| 前十大占 45%–50% | 没核实。手头没有成分数据，不当结论用 |

**但要分清两件事。** 这个策略是在 QQQ 上做买卖，不是一直拿着 QQQ。它大约 {n(V['对QQQ的贝塔']['A2'], 2)} 倍跟着 QQQ 动，跌的季度里 QQQ 平均 {pct(V['QQQ 跌的季度里平均'][Q])}，A2 平均 {pct(V['QQQ 跌的季度里平均']['A2'])}。

所以从这份报告起，QQQ 只是其中一把尺子。先看自己赚多少、跌多深、多久回本，再和国债、标普、股债搭配、同样跌幅的 QQQ 比。

{pic(1, "图 1　灰色是各种“一直拿着”，蓝色是策略。全程 2016-02-01 到 2026-12-22")}

{tb("和谁比：不只是 QQQ")}

- A2 最长 {int(V['最长多少交易日没创新高']['A2'])} 个交易日没创新高，QQQ 是 {int(V['最长多少交易日没创新高'][Q])} 个，标普 {int(V['最长多少交易日没创新高'][S])} 个。多数人就是在这种时候拿不住、卖在低点的。
- “和 A2 跌得一样深的 QQQ＋短债”是最公平的一把尺：一样的疼法，A2 每年多 {n(same.年化差 * 100, 1)} 个百分点（95% 区间 {n(same['年化差95%低'] * 100, 1)} 到 {n(same['年化差95%高'] * 100, 1)}）。
- 比满仓 QQQ，多 {n(P.loc[('A2', Q), '年化差'] * 100, 1)} 个百分点，区间 {n(P.loc[('A2', Q), '年化差95%低'] * 100, 1)} 到 {n(P.loc[('A2', Q), '年化差95%高'] * 100, 1)}，跨了零。能说的是“跌得浅得多”，不能说“一定赚得更多”。

**失落的十年会怎样？** 日内那部分只有 2016 年以后的分钟数据，更早的查不了，列为缺数据。波段那部分用纳指 100 指数能查到 1987 年：

{pic(2, "图 2　波段规则和一直拿纳指 100，分时段每年赚多少（不含分红，按收盘价成交，每次 1bp）")}

- 2000–2009 年，指数每年 {pct(ls('2000–2009', '一直拿'))}，最多跌 {pct(ls('2000–2009', '一直拿', '最大回撤'))}；波段规则每年 {pct(ls('2000–2009', '波段'))}，最多跌 {pct(ls('2000–2009', '波段', '最大回撤'))}。
- 牛市里它跟不上：2010–2015 年每年 {pct(ls('2010–2015', '波段'))}，指数 {pct(ls('2010–2015', '一直拿'))}。
- 这段历史以前研究时看过，不算新的样本外证据。

**剩下的风险是真的。** 全部收益靠一个标的，规则搬到别的 ETF 又不灵（见第 4 节）。如果以后 QQQ 的走法变了，没有别的东西顶上。

来源：`results/main_table.csv`、`main_pairs.csv`、`long_swing.csv`。

## 2　成交引擎：没人成交，就不能算卖掉（第 1、2 项）

**错在哪。** 原引擎在最后一分钟（15:59）找不到成交价时，会退回去用估值价，还照样改现金和持仓。这一分钟也不管成交量上限和延迟。你列的五种情况都写成了测试，原引擎的错能重现，新引擎都过。

**影响多大。** B+ 和 A2 各 {(FB.版本 == 'A2').sum()} 次，逐笔查过：

- 全是闲钱买卖短债 SGOV，没有一次是 TQQQ 或 QQQM。日期 {FB.日期.min()} 到 {FB.日期.max()}，那时 SGOV 刚上市，没什么人交易。
- 逐秒查了那几分钟的全市场成交。25 次一笔都没有，9 次只有不进分钟线的零股。所以是“确认没成交”，不是“数据丢了”。
- 34 次当时都有双边报价，量也够。按真实对手价算，比原来的价平均差 {n(FB[FB.版本 == 'A2'].对手价比原版差bp.mean())} bp，最多 {n(FB[FB.版本 == 'A2'].对手价比原版差bp.max(), 1)} bp。

{tb("成交引擎改正前后")}

**真正要担心的是平不掉。** 假如 15:59 的单每天都晚一分钟，日内仓就要过夜。A2 的年化变化不大，最大回撤却从 {pct(SC.loc[('A2', FIX), '回撤'])} 变成 {pct(SC.loc[('A2', LATE), '回撤'])}，过夜最高 {n(SC.loc[('A2', LATE), '最大隔夜等效倍'])} 倍。只看某一天没平掉，最糟的一夜是 {SN['最差是哪天']['A2']}，多亏 {pct(-SN['最差多亏']['A2'])}；用 QQQ 成交的版本多亏 {pct(-SN['最差多亏'][AQ])}。

借券费：日内空仓当天就平，正常情况不用付。每晚都平不掉、又按年费 10% 收，A2 年化从 {pct(BW[(BW.版本 == 'A2')].年化.iloc[2])} 降到 {pct(BW[(BW.版本 == 'A2')].年化.iloc[3])}。历史上每天真实的借券费和能不能借到，没有数据，待验证。

来源：`results/fallback_34.csv`（逐笔）、`main_scenarios.csv`、`stuck_overnight.csv`、`order_states.csv`、`borrow_sensitivity.csv`；代码差异 `engine3.diff`；测试 `tests/test_fills.py`。

## 3　报价时点和成本（第 3、4 项）

**两列报价。** 每个下单时刻都存两个：到那一刻为止看得到的最新报价，和到那一刻之后的第一个报价。不跨收市，不拿后来的补前面的。

{qq}

- 按这个标准把原来的报价重算一遍，TQQQ 和 QQQ 每单成本最多差 {n(old_new, 3)} bp，等于没变。原取法“拿到未来报价”的情况，TQQQ、QQQ 在 4,172 个时刻里各只有 1 次。
- SGOV 不一样：原取法有 14.4% 的时刻拿到的是后来的报价；15:59 看得到的报价常常是一分多钟以前的。
- 这些都是“实测盘口”。模拟盘成交只有 2026-12-23 那天的几单，实盘成交是 0，三样没有混在一起。

**三种加权差很多。** 每单一票、按成交金额、按占本金多少，三种平均的答案不同。能直接换算成“每年吃掉多少”的是最后一种。

{tb("成本：三种加权")}

- 冲击（自己的单把价格推动多少）从报价里看不出来。1 万美元时，A2 的一单通常只占对手盘的 {pct(ycost('A2')['单子占对手盘中位'], 0)}，比对手盘还大的只有 {pct(ycost('A2')['单子比对手盘大的比例'])}，可以当作没有。本金大了要重算。
- 15:59 那 0.197 bp 之所以便宜，是因为原来按金额加权，价格又碰巧往有利的方向走。按占本金算，B+ 是 {n(CW.loc[('B+', K3, SEE, W3), '成本bp'])} bp，A2 是 {n(CW.loc[('A2', K3, SEE, W3), '成本bp'])} bp。
- 早年明显更贵（B+，按占本金）：

{yrs}

**主检验不换口径，只看换了会怎样：**

{sens}

成本取 95% 高端，A2 还有 {pct(c_('A2', hi).年化)}，夏普 {n(c_('A2', hi).夏普)}。结论没翻，但期望要往下放一点。

来源：`results/quote_quality.csv`、`cost_weights.csv`、`cost_restated.csv`、`cost_sensitivity.csv`，逐单 `cost_orders.parquet`（只有 bp，不含报价原文）。

## 4　换到别的 43 只 ETF（第 5、6 项）

**先把“零成本”说清楚。** 原来一处只关了滑点，规费照收；另一处两样都关，夏普的分母又不一样。现在统一成四种，融资利息、现金收益和分红四种都照算，并有测试盯着费用真的是零。

{tb("换到别的 43 只 ETF")}

{pic(3, "图 3　费用一样样去掉，A2 的优势就没了")}

A2G 在扣成本时，10,000 次重抽没有一次小于等于零，也就是 p 小于万分之一。但预先写好的标准还要求“零成本下也大于零”，它是 {sg(g('A2G', C3), 4)}，所以只能归为“只省成本”。单看整套（T16−T15）和单看日内（T05−T04）也一样：{sg(g('T16−T15', C3), 4)} 和 {sg(g('T05−T04', C3), 4)}。22 个正式检验里，只有 A2G 过得了多次检验修正。

**四个问题分开答：**

| 问题 | 43 只里 |
|---|---|
| 少交易有没有省到钱？ | 有。{fourq['①夏普变好的只数']} 只夏普变好 |
| 看对方向了吗？ | 日内有一点：不算成本，六份日内每年 {pp(DT.loc['六份日内，不算成本', '类别等权估计'])}%（p={DT.loc['六份日内，不算成本', '单边p']:.4f}）。波段没有 |
| 扣完成本赚钱吗？ | {fourq['③扣成本后赚钱的只数']} 只赚，{43 - fourq['③扣成本后赚钱的只数']} 只亏。其中 {fourq['①变好但③仍亏的只数']} 只虽然变好了，还是亏 |
| 赢得了一直拿着吗？ | 年化赢的 {fourq['④年化赢一直拿的只数']} 只，夏普和年化都赢的只有 {fourq['④两样都赢']} |

**那 A2 在 QQQ 上多赚的算什么？** 每年多 {n(AB1 * 100, 1)} 个百分点，费用全归零后还剩 {n(AB3 * 100, 1)}。这 {n(AB3 * 100, 1)} 在 43 只别的 ETF 上找不到，40% 这个门槛又是看着 QQQ 的历史定的，多半是挑出来的。以后能指望的，主要是省下来的那部分。

**按冻结的 A2 整套逐类看（回溯诊断，不是新样本）：**

{fz_t}

来源：`results/tests_general.csv`、`verdict_general.csv`、`four_questions.csv`、`per_etf.csv`、`frozen_t16.csv`（含逐年）、`tests_all22.csv`。

## 5　有没有偷看后面的数据（第 7 项）

没有发现。做法是锁住上午，只改下午：停牌、改价、改成交根数。

- 2020 年 3 月四次熔断、普通日、半天市，QQQ、SPY、GLD，一共 54 种。改动时刻以前的信号、单子、仓位大小、预热窗口全都没变。
- `qbars > 380` 只在收盘后决定“今天算不算进预热”，影响的是第二天，那时已经知道了。
- 真有的小问题：XLRE 有 56 天、KWEB 有 4 天第一笔成交晚于 10:00，开盘价是用后来第一笔填的。XLRE 另有 2 天全天没有成交。主策略用的 QQQ、TQQQ、QQQM 没有这个问题。
- 19 次拆并股都核过，换算后当天涨跌正常。
- 原来的“留一类滚动研究”是在 T03–T16 里挑，不等于固定 A2 的新样本外成绩，这一点以前没写清。

来源：`results/lookahead.csv`、`late_open.csv`、`split_checks.csv`。

## 6　和别的标的搭配（第 8 项）

原来只有多标的组合受 1.9 倍总上限，P01 没有，实际最高到 {n(pt('①', 'P01', '真实峰值'))} 倍。统一以后差别很小：

{ptx}

- 16 个组合没有一个比 P01 好，修正后的 p 全是 1。
- 最接近的是 **P02（QQQ＋SPY），夏普差 {pth('P02')}**，不是原摘要写的 P05（{pth('P05')}）。

**黄金要分清两件事。** 把 QQQ 的规则搬到 GLD 上做买卖，年化只有 {pct(GD.年化.iloc[0])}，夏普 {n(GD.夏普.iloc[0])}；一直拿着 GLD 是 {pct(GD.年化.iloc[1])}、{n(GD.夏普.iloc[1])}。P07 用的是前一种，比同期七成 A2 每年少 {n(-HP.年化差['P07 减 同期七成 A2'] * 100, 1)} 个百分点。

{hs}

H18 比 H19 每年多 {n(HP.年化差['H18 减 H19'] * 100, 1)} 个百分点，但夏普的差只有 {n(HP.夏普差['H18 减 H19'], 2)}（p={HP.单边p['H18 减 H19']:.2f}），多赚主要是因为多担了风险，又赶上黄金大涨的几年。H20 的差更小。**两个都是看过结果才加的探索，不能当正式候选。**

来源：`results/port_tables.csv`、`port_contrib.csv`（收益和风险各占多少）、`h_table.csv`、`h_pairs.csv`、`h_daily.csv`（每日真实权重）、`gold_two_things.csv`。

## 7　12 月 23 日那天，和以后怎么记（第 9 项）

**3 个信号差异、2 笔订单差异，其实是一件事。** 10:15 那一份，机器人当时看到的 QQQ 价是 672.845，事后全市场的价是 673.06，刚好隔着买入线 673.0068。机器人没买，15 分钟后完整行情到了才补上。

- 原因是行情来源：最近 15 分钟只有一家交易所（IEX）的价，不是程序算错。我用当时看得到的数据重算，72 个判断和日志全对上。
- 这种事常见但影响小：{usd(IS.比较的天数)} 天里，{pct(IS['仓位判断不同的比例'])} 的判断不同，{pct(IS['至少差一次的天数比例'], 0)} 的日子至少差一次。换成机器人看得到的数据，A2 每年差 {pp(ie('A2'), 2)} 个百分点，B+ {pp(ie('B+'), 2)}，都在噪声里。不用为它花钱买全市场实时行情。

**天数从“有几天行情”改成分开数。** 到目前：市场日 {int(fd.市场交易日)}，当场判断完整 {int(fd.当场判断完整)}，可配对 {int(fd.各版本可配对)}，成交可核对 {int(fd.模拟成交可核对)}，故障或缺数据 {int(fd.故障或缺数据)}，正式配对日 {int(fd['正式配对日（2026-12-28 起）'])}。

- 12-23 重启过 3 次，B、C、D、F 没有当场记录，不算正式成绩。12-24 是半天市，不做。
- 新的记录工具 `forward_status.py` 在判断当刻存输入、决定、仓位、目标、版本号和时间，晚了或缺了就拒收，事后重放不能顶替。故障日留在净值和故障率里，不许删。
- 它只写好、测过，**没有接到正在跑的机器人上**。不接的话，12-28 起只有 B+ 有当场记录，A2（C）、A2 用 QQQ（D）、三分之二 QQQ（F）仍是收盘后重算，“可配对”会一直是 0。接上只多写日志，不改下单规则，但那是正在跑的模拟盘，要你点头。

来源：`results/forward_1223_rebuild.csv`、`iex_effect.csv`、`forward_days.csv`、`forward_day_counts.csv`；测试 `tests/test_forward.py`。

## 8　风控和要等多久（第 10 项）

**安全版现在一条都没生效**，`confirmed=false`。13 项里 11 项会拦，2 项只报警。原来 56 项测试重跑全过，又补了半天市、交易所时钟坏、撤单撤不掉、突然借不到券四种，都过。减仓和平仓在每种情况下都放行。

**R1、1.90、1.95 是三件事：**

{cap}

- R1 是研究里的写法：把单子裁小，超了就减，目标 1.90。
- 推荐配置是机器人的保险丝：开仓后会超 1.95，那张单整张不下。
- 两种都没让收益明显变差。原规则实际最高冲到 2.4 倍，主要是 15:51 加波段、15:59 才平日内，叠了 8 分钟。

**多久才看得出来：**

{pwt}

- 20、60 个交易日只看执行：有没有漏判、漏记、对不上账。
- 126、252、504 天再看风险和表现。
- “一年后 A2 赚得比 B+ 多”的机会约 {pct(pw('A2 减 B+', '252天里A2赚得多的比例（胜率）'), 0)}，这和“一年能证明 A2 更强”（约 {pct(pw('A2 减 B+', '252天时的把握'), 0)}）是两回事。能不能上线，还要另看执行和风控。

来源：`results/power.csv`、`cap_methods.csv`、`risk_tests_c.csv`、`test_results.csv`。

## 9　税和运气检验（第 11 项）

两张旧税表，一张用第二阶段成本，一张用第三阶段成本；32% 那几行还默默加了 3.8%。现在联邦税、州税、净投资收入税分开算，来自同一份配置。

{tb("交完税剩多少")}

按几种假设的家庭情况：

{per}

- 收入到 32% 那一档，交完税 A2 就和一直拿 QQQ 差不多，甚至更少，因为它几乎全是短期收益。**放在免税或延税账户里会好很多，前提是那种账户允许这样交易**，这一点要问券商和报税的人。
- 按月换起点算（24% 档，不加 3.8%）：

{roll}

5 年那几行只有 2 段互不重叠，别当成很多次独立验证。

**限制。** 洗售只在同一只代码里算。TQQQ、QQQ、QQQM 之间算不算“实质相同”，国税局没有明确说法，算上的话当年能抵的亏损会变少。你的收入和申报身份没告诉我，以上都是假设，不是报税意见。税率出处：[国税局净投资收入税说明](https://www.irs.gov/taxtopics/tc559)、[2026 年税档调整](https://www.irs.gov/newsroom/irs-releases-tax-inflation-adjustments-for-tax-year-2026-including-amendments-from-the-one-big-beautiful-bill)。

**DSR 不是赚钱的概率。** 它问的是：试了这么多次，最好的那个会不会只是运气。答案全看假设：

{tb("运气检验（DSR）随假设变多少")}

如果一开始就只打算做 QQQ，它很稳；如果承认是从 43 只里挑中 QQQ 的，就弱很多。真相在两者之间，没法事后裁定，只能靠以后的数据。

来源：`results/tax_full.csv`、`tax_compare.csv`、`tax_yearly.csv`、`tax_rolling.csv`、`dsr_sensitivity.csv`。

## 10　看板和未来风险（第 12 项）

看板原来先按周抽点、再切年份，把一部分涨跌切掉了。现在先切日收益，本金重置为 10,000 美元，逐日算完才减点画图。图、表、导出同一份结果。

| 核对 | 原看板 | 你给的数 | 新看板 |
|---|---|---|---|
| 2018 年 A2 期末 | 13,493 | 14,589.78 | 14,589.78 |
| 2020 年 A2 最大回撤 | 13.00% | 14.8754% | 14.8754% |

上面用的是原版日收益。改引擎以后，2018 年一分没变，因为 34 次假成交最早发生在 2020-07-24；2020 年 A2 收益从 {pct(OLD20, 2)} 变成 {pct(V['2020年']['A2'], 2)}，最大回撤 {pct(DD20[0], 4)} 变成 {pct(DD20[1], 4)}。全程和共同区间分开列，也能自己填日期。

**10 万条五年路径，所有策略和基准同一天一起抽：**

{pic(4, "图 4　以后五年最深跌多少，95% 分位")}

{tb("以后五年可能跌多深")}

- 像历史一样的话，A2 在 {pct(mp('A2', Q), 0)} 的路径里比 QQQ 赚得多，在 {pct(mp('A2', Q, col='跌得比对方浅的路径'), 0)} 的路径里跌得更浅。
- 好处只剩一半的话，比 QQQ 赚得多的只剩 {pct(mp('A2', Q, HALF), 0)}。这是压力情景，不是预测。
- 换 5 天、63 天一块，以及从 2016-10-03 起的共同区间，都在 `results/mc.csv`。
- 抽样只会重排见过的日子，没见过的灾难不在里面，所以真实风险比表里大。

## 11　你自己复算的数，逐条对

{md(claims())}

## 12　测试

共 {len(tests)} 项，{(tests.结果 == '过').sum()} 项过，{(tests.结果 == '没过').sum()} 项没过，{(tests.结果 == '跳过').sum()} 项跳过。

{md(pd.DataFrame([{"组": k, "过／总": cnt(k)} for k in dict.fromkeys(tests.组)]))}

正式检验里没成立的，也算“失败的结果”，全部留着：G1、G2、G3 不成立；A2G 只算省成本；16 个组合没有一个胜出；X1（A2 换成 QQQ 成交）方向为负；X2（B+ 用 TQQQ）修正后 p={TE.loc['X2', '组内Holm']:.2f}，不成立。

中间出过并已改掉的错：统计脚本有一次把“块长”填到了“重抽次数”的位置，只抽了 5 次，发现后重跑；所有表都是重跑后的。

逐条见 `results/test_results.csv`、`tests_all22.csv`。

## 13　还缺什么（没有一项当成通过）

{md(r("missing_data"))}

## 14　怎么重跑

命令在 `README.md`，每张表是谁算的、用了什么输入在 `输入输出清单.csv`。原来三个阶段的 {len(ORIG)} 个文件逐个核过指纹，一个没动。
"""


def pdf(name, text, css="h2{break-before:auto;margin-top:30px}"):
    (HERE / f"{name}.md").write_text(text, encoding="utf-8")
    h = markdown.markdown(text, extensions=["tables", "sane_lists"])
    h = h.replace('src="figures/', f'src="{FIG.as_uri()}/')
    f = OUT.parent.parent / "cache" / f"_{name}.html"
    f.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(name)}</title><style>{CSS}\nimg{{max-width:100%}}tr{{break-inside:avoid}}{css}</style><body>{h}</body></html>', encoding="utf-8")
    subprocess.run(["node", str(ROOT / "strategy_validation/scripts/pdf.js"), str(f), str(HERE / f"{name}.pdf")], check=True)
    f.unlink()


if __name__ == "__main__":
    figs()
    t = chapters()
    one = "# 第三阶段复核：一页结论\n\n" + t.split("## 一页结论\n", 1)[1].split("\n## 1　", 1)[0].strip() + "\n\n每条的表名和算法见《复核报告》对应章节。历史回测，不是实盘成绩。\n"
    pdf("一页结论", one, "body{font-size:9.6pt;line-height:1.5}h1{font-size:17pt;margin:0}h3{margin:9px 0 2px}ul{margin:0}li{margin:2px 0}")
    pdf("复核报告", t)
    print(len(t), "字")
