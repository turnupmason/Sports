"""40 张图。只读 results/ 里的结果文件，不重算。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

import engine as E

font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
C = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "B+": "#6a4ce2", "QQQ 一直拿": "#8c8c8c"}
N = {"A": "A 半点整", "B": "B 六份", "C": "C 全合", "B+": "B+ 线上版", "QQQ 一直拿": "QQQ 一直拿着"}
BLUE, RED, GOOD = "#257de0", "#ec4647", "#008a17"
SEQ = LinearSegmentedColormap.from_list("s", ["#eaf2fc", "#257de0", "#0d3a70"])
DIV = LinearSegmentedColormap.from_list("d", ["#c22f30", "#f3b3b3", "#f4f4f4", "#a9cbf4", "#1c5fae"])
plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False, "figure.dpi": 100, "savefig.dpi": 190, "font.size": 10.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left"})
R, OUT, SPAN = E.RES, E.HERE / "charts", "2016-02-01 至 2026-12-22，本金 1 万美元，扣成本和利息、税前，审计修正版"
PCT = FuncFormatter(lambda x, _: f"{x:.0%}")
P1 = FuncFormatter(lambda x, _: f"{x:.1%}")
csv = lambda p, **k: pd.read_csv(R / p, index_col=0, **k)
js = lambda p: json.loads((R / p).read_text())
MADE = []


def fig(title, sub=SPAN, size=(9, 5), n=(1, 1), **k):
    f, ax = plt.subplots(*n, figsize=size, **k)
    f.suptitle(title, x=.012, y=.985, ha="left", fontsize=14, fontweight="bold")
    f.text(.012, .915, sub, color=SUB, fontsize=9.3, ha="left")
    return f, ax


def out(f, no, name, top=.92):
    f.tight_layout(rect=(0, 0, 1, top))
    f.savefig(OUT / f"{no:02d}_{name}.png")
    plt.close(f)
    MADE.append(f"{no:02d}_{name}.png")


def ends(ax, x, items, fmt):
    """线末端直接标名字，挤在一起时上下错开。"""
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    t = (lambda v: np.log(v)) if log else (lambda v: v)
    gap, last = (t(hi) - t(lo)) * .05, -1e9
    for name, y in sorted(items, key=lambda q: q[1]):
        p = max(t(y), last + gap)
        last = p
        ax.annotate(f"{N.get(name, name)} {fmt(y)}", (x, np.exp(p) if log else p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False)


def bars(ax, labels, v, color, fmt, horizontal=True, pad=.01):
    v = np.asarray(v, float)
    at = np.arange(len(v))
    if horizontal:
        ax.barh(at, v, .62, color=color)
        ax.set_yticks(at, labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        w = np.nanmax(np.abs(v))
        for i, x in zip(at, v):
            ax.text(x + np.sign(x or 1) * w * pad, i, fmt(x), va="center", ha="left" if x >= 0 else "right", fontsize=9)
        lo, hi = min(np.nanmin(v), 0), max(np.nanmax(v), 0)
        ax.set_xlim(lo - (w * .16 if lo < 0 else 0), hi + w * .16)
        ax.axvline(0, color="#999", lw=.8)
    else:
        ax.bar(at, v, .62, color=color)
        ax.set_xticks(at, labels)
        ax.grid(axis="x", visible=False)
        for i, x in zip(at, v):
            ax.annotate(fmt(x), (i, x), xytext=(0, 3 if x >= 0 else -11), textcoords="offset points", ha="center", fontsize=9)
        ax.axhline(0, color="#999", lw=.8)


pc = lambda x: f"{x:.1%}"
D = csv("baseline/daily_returns.csv", parse_dates=True)
D = D.dropna(subset=["B"])
V4, V3 = ["A", "B", "C", "B+"], ["A", "B", "C"]
eq = (1 + D[V4 + ["QQQ 一直拿"]]).cumprod() * 1e4
M = csv("baseline/metrics.csv")


def part1():
    for no, log in ((1, False), (2, True)):
        f, ax = fig(["三版和线上版的净值，对比一直拿着 QQQ", "同一张图换成对数刻度：斜率就是赚钱速度"][log])
        for c in eq:
            ax.plot(eq[c], color=C[c], lw=2 if c != "QQQ 一直拿" else 1.6, label=N[c])
        if log:
            ax.set_yscale("log")
            ax.set_yticks([1e4, 2e4, 4e4, 8e4])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.legend(loc="upper left")
        ends(ax, eq.index[-1], [(c, eq[c].iloc[-1]) for c in eq], lambda v: f"${v:,.0f}")
        ax.set_ylabel("账户净值（美元）")
        f.subplots_adjust(right=.8)
        out(f, no, ["净值曲线", "对数净值曲线"][log])
    f, ax = fig("水下图：离最高点跌了多少", size=(9, 5.4), n=(2, 1), sharex=True, sharey=True)
    for a, cs in zip(ax, (["B", "QQQ 一直拿"], ["A", "C"])):
        for c in cs:
            dd = eq[c] / eq[c].cummax() - 1
            a.fill_between(dd.index, dd, 0, color=C[c], alpha=.35 if c != "QQQ 一直拿" else .25, lw=0)
            a.plot(dd, color=C[c], lw=1, label=f"{N[c]}，最深 {dd.min():.1%}")
        a.legend(loc="lower left", ncol=2)
        a.yaxis.set_major_formatter(PCT)
    out(f, 3, "水下图")
    y = csv("baseline/yearly.csv")
    f, ax = fig("每年收益：B 十个完整年份都为正，2016 只有 1.8%", SPAN + "；2026 只到 12 月 22 日", (10, 5))
    at = np.arange(len(y))
    for i, c in enumerate(V3 + ["QQQ 一直拿"]):
        ax.bar(at + (i - 1.5) * .21, y[c], .19, color=C[c], label=N[c])
    ax.set_xticks(at, [f"{str(x).replace('YTD', '至今')}\nB {v:.1%}" for x, v in zip(y.index, y.B)])
    ax.axhline(0, color="#999", lw=.8)
    ax.yaxis.set_major_formatter(PCT)
    ax.legend(ncol=4, loc="lower left")
    ax.grid(axis="x", visible=False)
    out(f, 4, "年度收益")
    m = csv("baseline/monthly.csv", parse_dates=True).B
    t = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.to_numpy()}).pivot(index="y", columns="m", values="v")
    f, ax = fig("B 六份每个月的收益", size=(9.6, 5.2))
    ax.imshow(t, cmap=DIV, vmin=-.12, vmax=.12, aspect="auto")
    for i in range(len(t)):
        for j in range(12):
            v = t.iloc[i, j]
            if v == v:
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > .085 else INK)
    ax.set_xticks(range(12), [f"{i} 月" for i in range(1, 13)])
    ax.set_yticks(range(len(t)), t.index)
    ax.grid(False)
    out(f, 5, "月度热力图")
    r = csv("baseline/rolling.csv", parse_dates=True)
    for no, col, title, name in ((6, "12月收益", "往前看一年赚多少（滚动 12 个月）", "滚动12个月收益"), (7, "12月夏普", "滚动一年夏普：每承担一份波动换来多少收益", "滚动夏普"), (8, "12月回撤", "滚动一年里的最大回撤", "滚动回撤")):
        f, ax = fig(title)
        for c in V3 + ["QQQ 一直拿"]:
            ax.plot(r[f"{c}·{col}"].dropna(), color=C[c], lw=1.7, label=N[c])
        ax.axhline(0, color="#999", lw=.8)
        if no != 7:
            ax.yaxis.set_major_formatter(PCT)
        if no == 7:
            ax.axhline(1.2, color=SUB, lw=1, ls="--")
            ax.text(r.index[260], 1.25, "及格线 1.2", color=SUB, fontsize=9)
        ax.legend(ncol=4, loc="best")
        out(f, no, name)


def part2():
    o = csv("walk_forward/oos_curves.csv", parse_dates=True)
    names = {"按当年流程重挑（训练 4 年）": "每年重挑，只用前 4 年数据", "按当年流程重挑（日线从 1987 年起）": "每年重挑，日线用 1987 年起", "只重挑时刻和参数（4 年）": "规则不变，只重挑时刻和参数", "固定参数 B": "B 固定参数（事后定的规则）"}
    f, ax = fig("样本外：照当年的挑法每年重新挑规则，结果差很多", "2020-01 至 2026-12，每段测试期都没参与当次挑选；起点 1", (9.4, 5.2))
    for c, col in zip(names, ("#ec4647", "#257de0", "#00b894", "#f47230")):
        e = (1 + o[c]).cumprod()
        ax.plot(e, color=col, lw=2, label=names[c])
        ax.annotate(f"{e.iloc[-1]:.1f} 倍", (e.index[-1], e.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.legend(loc="upper left")
    ax.set_ylabel("净值（起点=1）")
    out(f, 9, "样本内外净值")
    s = csv("walk_forward/windows_按当年流程重挑_训练4年.csv")
    s2 = csv("walk_forward/windows_按当年流程重挑_日线从1987年起.csv")
    f, ax = fig("7 个滚动窗口：训练期年化 对 测试期收益", "左：只用前 4 年数据重挑；右：日线用 1987 年起的全部历史重挑。2026 是年初至今", (10, 4.8), (1, 2), sharey=True)
    for a, t, n in zip(ax, (s, s2), ("只用前 4 年", "日线从 1987 年起")):
        at = np.arange(len(t))
        a.bar(at - .2, t["训练·年化"], .36, color="#a9cbf4", label="训练期年化")
        a.bar(at + .2, t["测试·收益"], .36, color=BLUE, label="测试期收益")
        for i, v in zip(at, t["测试·收益"]):
            a.annotate(f"{v:.0%}", (i + .2, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=8.5)
        a.set_xticks(at, t["测试期"])
        a.set_title(n, fontsize=11)
        a.axhline(0, color="#999", lw=.8)
        a.yaxis.set_major_formatter(PCT)
        a.grid(axis="x", visible=False)
        a.set_ylim(-.3, .5)
    ax[0].legend(loc="upper left")
    out(f, 10, "滚动窗口表现")
    p = csv("parameter_sensitivity/pairs.csv")
    ks = [("噪音区宽度", "噪音回看天数"), ("噪音区宽度", "目标日波动"), ("RSI门槛", "RSI离场均线"), ("MACD快线", "MACD慢线"), ("长均线", "波段倍数"), ("看盘间隔分钟", "首次看盘分钟")]
    f, ax = fig("两个参数一起改，年化怎么变", "每格是一次完整回测，参数从现值的 0.5 倍到 1.5 倍；颜色越深年化越高", (11, 7), (2, 3))
    for a, (x, y) in zip(ax.flat, ks):
        t = p[(p.参数1 == x) & (p.参数2 == y)].pivot_table(index="值2", columns="值1", values="年化")
        a.imshow(t, cmap=SEQ, vmin=.10, vmax=.27, aspect="auto", origin="lower")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iloc[i, j]
                if v == v:
                    a.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=8, color="white" if v > .18 else INK)
        a.set_xticks(range(t.shape[1]), [f"{v:g}" for v in t.columns], fontsize=8)
        a.set_yticks(range(t.shape[0]), [f"{v:g}" for v in t.index], fontsize=8)
        a.set_xlabel(x)
        a.set_ylabel(y)
        a.grid(False)
    out(f, 11, "参数热力图", .91)
    f, ax = fig("1.2 万组随机参数：现在这组不是孤零零的尖峰", "左：每个参数在现值 ±50% 内随机；右：在更宽的常见范围内随机。两边全部赚钱", (10, 4.8), (1, 2), sharey=True, sharex=True)
    for a, n, t in zip(ax, ("local", "global"), ("现值附近 ±50%", "更宽的范围")):
        d = csv(f"parameter_sensitivity/random_{n}.csv")
        h = a.hexbin(d.最大回撤, d.年化, gridsize=38, cmap=SEQ, mincnt=1, linewidths=.2)
        a.plot(.1514, .2103, "o", ms=10, mfc="#f47230", mec="white", mew=2)
        a.annotate("现在的参数", (.1514, .2103), xytext=(10, 12), textcoords="offset points", fontsize=10)
        a.axhline(.12, color=SUB, lw=1, ls="--")
        a.axvline(.20, color=SUB, lw=1, ls="--")
        ok = ((d.年化 > .12) & (d.最大回撤 < .2)).mean()
        a.set_title(f"{t}：{ok:.0%} 落在左上角及格区", fontsize=11)
        a.xaxis.set_major_formatter(PCT)
        a.yaxis.set_major_formatter(PCT)
        a.set_xlabel("最大回撤")
    ax[0].set_ylabel("税前年化")
    out(f, 12, "稳定参数区域")
    c = csv("parameter_sensitivity/configs67.csv")
    f, ax = fig("67 组波段参数，每组单独配上六份日内", "每个点是一组参数的整套年化（波段满 1.5 倍）；虚线是现在四条规则平均", (9.4, 5))
    g = list(dict.fromkeys(c.组))
    rng = np.random.default_rng(1)
    for i, k in enumerate(g):
        v = c[c.组 == k]["配日内·年化"].astype(float)
        ax.scatter(v, i + rng.uniform(-.18, .18, len(v)), s=42, color=BLUE, alpha=.75, edgecolor="white", linewidth=.8)
        ax.plot([v.median()] * 2, [i - .3, i + .3], color=INK, lw=2)
        ax.text(v.max() + .004, i, f"中位 {v.median():.1%}", va="center", fontsize=9)
    ax.axvline(.2103, color="#f47230", lw=1.5, ls="--")
    ax.set_yticks(range(len(g)), [f"{k}（{(c.组 == k).sum()} 组）" for k in g])
    ax.xaxis.set_major_formatter(P1)
    ax.set_xlabel("整套税前年化")
    out(f, 13, "67组参数表现")


def part3():
    a30 = csv("time_sensitivity/each_of_30.csv")
    f, ax = fig("30 个看盘时刻，每个单独跑一遍", "10:00 到 10:29 各自起步、每半小时看一次；橙色是现在用的 6 个", (10, 5), (1, 1))
    use = a30["现在用的"].astype(str) == "True"
    ax.bar(range(30), a30.年化.astype(float), .7, color=np.where(use, "#f47230", "#a9cbf4"))
    ax.set_xticks(range(0, 30, 5), [f"10:{i:02d}" for i in range(0, 30, 5)])
    ax.axhline(a30.年化.astype(float).median(), color=INK, lw=1, ls="--")
    ax.text(29.6, a30.年化.astype(float).median(), f"中位 {a30.年化.astype(float).median():.1%}", va="bottom", ha="right", fontsize=9)
    ax.set_ylim(0, .29)
    ax.texts[-1].set_position((29.4, .255))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("整套税前年化")
    ax.grid(axis="x", visible=False)
    out(f, 14, "30个时刻表现")
    g = pd.read_parquet(R / "time_sensitivity/all_593775.parquet")
    now = g[(g[[f"时刻{i}" for i in range(1, 7)]] == list(E.SIX)).all(axis=1)].iloc[0]
    f, ax = fig("30 选 6 的全部 593,775 种组合：没有一种亏钱", "全部穷举，共用一份本金", (10, 4.8), (1, 2))
    for a, k in zip(ax, ("年化", "最大回撤")):
        a.hist(g[k], 80, color="#a9cbf4")
        a.axvline(now[k], color="#f47230", lw=2)
        a.set_ylim(0, a.get_ylim()[1] * 1.12)
        a.text(now[k], a.get_ylim()[1] * .95, f" 现在这 6 份 {now[k]:.1%}", fontsize=10)
        a.xaxis.set_major_formatter(P1)
        a.set_xlabel(k)
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax[0].set_ylabel("组合个数")
    out(f, 15, "随机六时刻组合")
    f, ax = fig("现在这 6 份在全部组合里排第几：中等，不是挑出来的幸运组合", "横条：超过了百分之多少的组合（回撤那条：比多少组合的回撤小）", (9, 4.6))
    s = js("time_sensitivity/exhaustive_summary.json")["现在这 6 份的百分位"]
    k = list(s)
    ax.barh(range(3), [1] * 3, .5, color="#eeeeee")
    ax.barh(range(3), [s[i] for i in k], .5, color="#f47230")
    for i, n in enumerate(k):
        ax.text(s[n] + .01, i, f"{s[n]:.0%}", va="center", fontsize=11)
    ax.set_yticks(range(3), ["年化", "夏普", "回撤小"])
    ax.axvline(.5, color=INK, lw=1, ls="--")
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    out(f, 16, "当前组合百分位")
    b = csv("time_sensitivity/by_count.csv")
    for no, m, lo, hi, t, n in ((17, "年化中位", "年化P5", "年化P95", "份数越多，年化中位数不变，运气的成分越小", "份数与收益"), (18, "回撤中位", None, "回撤P95", "份数越多，倒霉时的回撤越小；6 份以后改善很慢", "份数与回撤")):
        f, ax = fig(t, "每种份数随机抽 1 万种时刻组合（1、2、3、30 份全部穷举）")
        at = np.arange(len(b))
        ax.fill_between(at, b[lo] if lo else b[m], b[hi], color="#a9cbf4", alpha=.6, lw=0, label="最倒霉 5% 到最走运 5%" if lo else "中位到最差 5%")
        ax.plot(at, b[m], "-o", color=BLUE, lw=2, ms=7, mec="white", label="中位")
        for i in (0, 5, len(b) - 1):
            ax.annotate(f"{b[hi].iloc[i]:.1%}", (i, b[hi].iloc[i]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(at, b.index.astype(int))
        ax.set_xlabel("把日内分成几份")
        ax.yaxis.set_major_formatter(P1)
        ax.legend()
        out(f, no, n)


def part4():
    p, d = csv("overfitting/pbo.csv"), csv("overfitting/dsr.csv")
    i = js("overfitting/info.json")
    f, ax = fig("过拟合检验：有一半没过", "左：训练期最好的那条，到样本外排不进前一半的概率。右：B 整套夏普扣掉“试得多”的运气后，仍真大于 0 的把握", (11, 5), (1, 2))
    lab = ["116 条日内规则", "23 条日线规则", "30 个看盘时刻", "67 组波段参数", f"全部存档试验（{int(p.候选数.iloc[4]):,} 条）"]
    bars(ax[0], lab, p.PBO, [GOOD if v < .1 else "#f2a600" if v < .2 else RED for v in p.PBO], pc)
    ax[0].axvline(.2, color=INK, lw=1, ls="--")
    ax[0].set_title("PBO（虚线：及格线 20%）", fontsize=11)
    ax[0].xaxis.set_major_formatter(PCT)
    k = [c for c in d if c.startswith("DSR")]
    bars(ax[1], ["只算 1 次", "6 次（有效独立数）", "116 次", "1,000 次", "1 万次", "5.8 万次", "175 万次"], d.loc["整套 B", k].astype(float), [GOOD if v > .95 else RED for v in d.loc["整套 B", k].astype(float)], pc)
    ax[1].axvline(.95, color=INK, lw=1, ls="--")
    ax[1].set_title("DSR，按试过几次算（虚线：及格线 95%）", fontsize=11)
    ax[1].xaxis.set_major_formatter(PCT)
    out(f, 19, "过拟合与显著性")
    q, sp = csv("monte_carlo/fan_B.csv"), csv("monte_carlo/sample_paths_B.csv")
    x = q.index / 12
    f, ax = fig("假如未来和过去十年差不多：1 万美元 10 年后的 60 条随机路径", "B 六份，21 天区块重抽样，税前；另抽 2 万条画图，和正文 10 万条的表差约 1%。这是条件估计，不是预测", (9.4, 5.2))
    for c in sp:
        ax.plot(sp.index / 12, sp[c] * 1e4, color="#a9cbf4", lw=.6, alpha=.6)
    for c, w in (("P5", 1.5), ("P50", 2.5), ("P95", 1.5)):
        ax.plot(x, q[c] * 1e4, color="#0d3a70", lw=w, ls="-" if c == "P50" else "--")
        ax.annotate(f"{c} ${q[c].iloc[-1] * 1e4:,.0f}", (10, q[c].iloc[-1] * 1e4), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_xlabel("第几年")
    ax.set_xlim(0, 10)
    out(f, 20, "蒙特卡洛路径")
    o = np.load(E.CKPT / "mc_base_B.npy")
    f, ax = fig("1 万美元拿 1、3、5、10 年，期末可能剩多少", "B 六份，每个年限 10 万条路径，税前；条件是未来像过去十年", (10.5, 4.6), (1, 4))
    for a, h, y in zip(ax, range(4), (1, 3, 5, 10)):
        z = o[:, h, 0] * 1e4
        a.hist(z, np.linspace(*np.quantile(z, [.001, .99]), 50), color="#a9cbf4")
        a.axvline(1e4, color=RED, lw=1.5)
        a.axvline(np.median(z), color="#0d3a70", lw=2)
        a.set_title(f"{y} 年：中位 ${np.median(z):,.0f}\n亏本概率 {(z < 1e4).mean():.1%}", fontsize=10)
        a.set_yticks([])
        a.grid(False)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e3:.0f}k"))
    out(f, 21, "期末资金分布")
    mc = pd.read_csv(R / "monte_carlo/all_scenarios.csv", index_col=0)
    f, ax = fig("最大回撤的分布：拿得越久，越可能碰到更深的坑", "B 六份，10 万条路径", (9.4, 5))
    for h, y, col in ((0, 1, "#a9cbf4"), (2, 5, "#257de0"), (3, 10, "#0d3a70")):
        ax.hist(o[:, h, 1], np.linspace(0, .45, 90), histtype="step", lw=2, color=col, density=True, label=f"{y} 年，中位 {np.median(o[:, h, 1]):.1%}，最差 5% 超过 {np.quantile(o[:, h, 1], .95):.1%}")
    ax.axvline(.15, color="#f47230", lw=1.5, ls="--")
    ax.text(.151, ax.get_ylim()[1] * .96, "历史 15.0%", fontsize=9)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_yticks([])
    ax.legend()
    out(f, 22, "回撤分布")
    f, ax = fig("5 年里回撤超过某个深度的概率", "B 六份。蓝线假设未来像过去，其余几条是把未来调差后的样子", (9.4, 5))
    lv = [10, 15, 20, 25, 30, 40, 50]
    for s, col, n in (("基准：21 天区块", "#257de0", "像过去一样"), ("平均收益少 50%", "#f2a600", "收益只有一半"), ("成交成本翻倍", "#00b894", "成本翻倍"), ("最惨的 1% 日子亏损翻倍", "#f47230", "大跌日亏损翻倍"), ("波动放大 1.5 倍", "#ec4647", "波动放大 1.5 倍")):
        t = mc[(mc.版本 == "B") & (mc.情景 == s) & (mc.年数 == 5)].iloc[0]
        ax.plot(lv, [t[f"回撤超{l}%概率"] for l in lv], "-o", color=col, lw=2, ms=6, mec="white", label=f"{n}：超 20% 的概率 {t['回撤超20%概率']:.0%}")
    ax.set_xlabel("回撤深度（%）")
    ax.yaxis.set_major_formatter(PCT)
    ax.legend()
    out(f, 23, "回撤超过概率")


def part5():
    s = csv("stress_test/periods.csv")
    t = s.pivot(index="时期", columns="版本", values="收益").loc[list(dict.fromkeys(s.时期))]
    f, ax = fig("遇到大事时各版表现", SPAN, (10, 6))
    at = np.arange(len(t))
    for i, c in enumerate(V3 + ["QQQ 一直拿"]):
        ax.barh(at + (i - 1.5) * .2, t[c], .18, color=C[c], label=N[c])
        if c in ("B", "QQQ 一直拿"):
            for j, v in enumerate(t[c]):
                ax.annotate(f"{v:.0%}", (v, j + (i - 1.5) * .2), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_yticks(at, t.index)
    ax.invert_yaxis()
    ax.axvline(0, color="#999", lw=.8)
    ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    out(f, 24, "压力测试")
    g = csv("stress_test/regimes.csv")
    b = g[g.版本 == "B"].iloc[:10]
    f, ax = fig("不同市场里 B 平均每天赚多少（基点，1bp=0.01%）", "市场状态只用昨天以前的数据划分，规则见报告；一天可以同时属于几种", (10, 5.4))
    bars(ax, [f"{x}  {n} 天" for x, n in zip(b.状态, b.天数)], b.平均每天bp, [BLUE if v > 0 else RED for v in b.平均每天bp], lambda v: f"{v:.1f}")
    out(f, 25, "市场环境表现")
    sh = csv("profit_concentration/share.csv")
    f, ax = fig("利润靠少数大单撑着：最赚的 5% 的单，赚了净利的一倍半到两倍", "突破类策略的常态：小亏很多次，少数几次大赚。超过 100% 说明其余的单合起来是亏的", (9.4, 4.8))
    at = np.arange(4)
    for i, v in enumerate(V3):
        z = sh[sh.版本 == v]
        ax.bar(at + (i - 1) * .27, z.占全部净利, .25, color=C[v], label=N[v])
        for j, x in enumerate(z.占全部净利):
            ax.annotate(f"{x:.0%}", (j + (i - 1) * .27, x), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(at, ["最赚的 1%", "5%", "10%", "20%"])
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("占全部净利润")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    out(f, 26, "盈利集中度")
    o = csv("profit_concentration/removal.csv")
    o = o[o.版本 == "B"]
    keep = o[~o.情形.str.contains("各|2.0%|5.0%")]
    lab = [x.split("（")[0] for x in keep.情形]
    f, ax = fig("把最赚的拿掉，B 还剩多少年化", "总共 13,974 笔；虚线是 12% 的及格线", (10, 6.2))
    bars(ax, lab, keep.年化, ["#0d3a70"] + [BLUE if v > .12 else "#f2a600" if v > 0 else RED for v in keep.年化.iloc[1:]], pc)
    ax.axvline(.12, color=INK, lw=1, ls="--")
    ax.xaxis.set_major_formatter(PCT)
    out(f, 27, "移除最佳交易")
    c = csv("transaction_cost/cost_grid.csv")
    f, ax = fig("成本翻倍还赚，翻到 5 倍就不赚了", "现在按每边 1bp 加卖出规费 0.3bp 算；横轴是把它们一起乘几倍", (9.4, 5))
    for v in V3:
        z = c[(c.版本 == v) & (c.类型 == "成本倍数") & (c.值 <= 5)]
        ax.plot(z.值, z.年化, "-o", color=C[v], lw=2, ms=6, mec="white", label=N[v])
    for x, y in zip(z.值, c[(c.版本 == "B") & (c.类型 == "成本倍数") & (c.值 <= 5)].年化):
        ax.annotate(f"{y:.1%}", (x, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(.1953, color=C["QQQ 一直拿"], lw=1.2, ls="--")
    ax.text(5, .2, "一直拿着 QQQ 19.5%", ha="right", fontsize=9, color=SUB)
    ax.set_xlabel("成本倍数")
    ax.yaxis.set_major_formatter(PCT)
    ax.legend()
    out(f, 28, "成本敏感度")
    e = csv("transaction_cost/break_even.csv")
    f, ax = fig("每边能承受多少成本（基点）", "现在回测按 1bp；模拟盘要量的就是真实数字", (9.4, 4.8))
    ks = ["输给一直拿 QQQ 的每边成本bp", "回撤超 20% 的每边成本bp", "只剩国债利息的每边成本bp", "年化归零的每边成本bp"]
    at = np.arange(4)
    for i, v in enumerate(V3):
        z = e.loc[v, ks].astype(float)
        ax.bar(at + (i - 1) * .27, z, .25, color=C[v], label=N[v])
        for j, x in enumerate(z):
            ax.annotate(f"{x:.1f}", (j + (i - 1) * .27, x), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(at, ["赚得比 QQQ 少\n（税前）", "回撤超过 20%", "只剩国债利息", "一分不赚"])
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_xlim(-.5, 4)
    ax.text(3.98, 1.08, "现在假设 1bp", ha="right", fontsize=9)
    ax.set_ylabel("每边成本（bp）")
    ax.legend()
    ax.grid(axis="x", visible=False)
    out(f, 29, "滑点盈亏平衡")
    t = csv("execution_failure/minute_delay.csv")
    f, ax = fig("每一单都晚几分钟成交，影响多大", "A 半点整对准点很敏感，B、C 晚 10 分钟以内几乎不变", (9.4, 5))
    for v in V3:
        z = t[t.版本 == v]
        ax.plot(range(len(z)), z.年化, "-o", color=C[v], lw=2, ms=7, mec="white", label=N[v])
        ax.annotate(f"{z.年化.iloc[-1]:.1%}", (len(z) - 1, z.年化.iloc[-1]), xytext=(8, 0 if v != "C" else -8), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(range(len(z)), [f"{x} 分" if x else "不晚" for x in z.每单晚几分钟])
    ax.set_ylim(.1, .26)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("税前年化")
    ax.legend(loc="lower left")
    out(f, 30, "成交延迟影响")


def part6():
    short = ["10:00 份", "10:05 份", "10:10 份", "10:15 份", "10:20 份", "10:25 份", "RSI2 超跌", "连跌三天", "MACD", "50日线"]
    for no, f_, t, s, n in ((31, "corr_pearson", "六份之间高度同步（相关约 0.84），日内和波段几乎不相关", "每天收益的相关系数，2016-02 至 2026-12", "子策略相关性"), (32, "corr_worst5pct", "日内最惨的 5% 日子里", "只看日内六份平均最差的 5% 那些天；同一段极端样本里的相关会被压低，要和“同时亏”一起看", "极端行情相关性")):
        x = csv(f"portfolio_analysis/{f_}.csv")
        f, ax = fig(t, s, (8.6, 6.8))
        ax.imshow(x, cmap=DIV, vmin=-1, vmax=1)
        for i in range(len(x)):
            for j in range(len(x)):
                v = x.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > .7 else INK)
        ax.set_xticks(range(10), short, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(10), short, fontsize=9)
        ax.grid(False)
        out(f, no, n, .91)
    c = csv("portfolio_analysis/contribution.csv")
    for no, k, t, n in ((33, "收益贡献", "利润从哪来：波段四条约六成，日内六份约四成", "盈利贡献"), (34, "风险贡献", "风险从哪来：和利润的比例差不多", "风险贡献")):
        f, ax = fig(t, "每条腿对整套平均日收益／日波动的贡献，合计 100%", (9, 4.8))
        bars(ax, short, c[k], [BLUE] * 6 + ["#f47230"] * 4, pc)
        ax.xaxis.set_major_formatter(PCT)
        h = [plt.Rectangle((0, 0), 1, 1, color=x) for x in (BLUE, "#f47230")]
        ax.legend(h, [f"日内，合计 {c[k].iloc[:6].sum():.0%}", f"波段，合计 {c[k].iloc[6:].sum():.0%}"], loc="upper right")
        out(f, no, n)
    o = csv("portfolio_analysis/leave_out.csv")
    k = ["全部"] + [f"去掉 {p} 分" for p in E.SIX] + [x for x in o.index if x.startswith("去掉波段")] + ["只有日内", "只有波段"]
    z = o.loc[k]
    f, ax = fig("拿掉任何一份都不会垮；日内、波段缺一条腿就差很多", "左：税前年化；右：夏普", (11, 5.6), (1, 2))
    lab = [x.replace("（其余三条平分）", "").replace("分", "分那份") if "分" in x and "波段" not in x else x.replace("（其余三条平分）", "") for x in k]
    col = [INK] + [BLUE] * 6 + ["#f47230"] * 4 + [SUB] * 2
    bars(ax[0], lab, z.年化, col, pc)
    bars(ax[1], [""] * len(k), z.夏普, col, lambda v: f"{v:.2f}")
    ax[0].xaxis.set_major_formatter(PCT)
    out(f, 35, "留一法")
    m = csv("portfolio_analysis/comparison.csv").astype(float)
    ks = ["A", "B", "C", "B+", "QQQ 一直拿", "SPY 一直拿（含息）"]
    f, ax = fig("把波动都调到 15% 再比：四版都比拿指数强", "仓位按前 60 天波动缩放，最多 2.5 倍；调整只用当时已知的数据", (10.5, 4.6), (1, 2))
    col = [C.get(x, "#b5b5b5") for x in ks]
    lab = [N.get(x, "SPY 一直拿着") for x in ks]
    bars(ax[0], lab, m.loc[ks, "同波动15%·年化"], col, pc)
    bars(ax[1], [""] * 6, m.loc[ks, "同波动15%·回撤"], col, pc)
    ax[0].set_title("年化", fontsize=11)
    ax[1].set_title("最大回撤（越短越好）", fontsize=11)
    for a in ax:
        a.xaxis.set_major_formatter(PCT)
    out(f, 36, "同风险比较")
    tax = pd.read_csv(R / "transaction_cost/tax.csv")
    tax.columns = ["税", "版本"] + list(tax.columns[2:])
    f, ax = fig("和一直拿着 QQQ 比：税前略多，税后按 24% 税率反而少", "左：税前税后年化（联邦税率越高，每年交税的策略越吃亏）；右：最大回撤", (11, 5), (1, 2), gridspec_kw={"width_ratios": [2, 1]})
    fs = ["联邦 12%", "联邦 22%", "联邦 24%", "联邦 32%"]
    at = np.arange(5)
    for i, (v, col) in enumerate((("B", C["B"]), ("B+", C["B+"]), ("QQQ 拿到底再卖", C["QQQ 一直拿"]))):
        z = tax[tax.版本 == v].set_index("税")
        y = [z.税前年化.iloc[0]] + [z.税后年化[x] for x in fs]
        ax[0].bar(at + (i - 1) * .27, y, .25, color=col, label=N.get(v, "QQQ 一直拿着，最后才卖"))
        for j, q in enumerate(y):
            ax[0].annotate(f"{q:.1%}", (j + (i - 1) * .27, q), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
    ax[0].set_xticks(at, ["税前"] + [f"{x}\n+ 州税 5.75%" for x in fs], fontsize=9)
    ax[0].yaxis.set_major_formatter(PCT)
    ax[0].set_ylim(0, .28)
    ax[0].legend(loc="upper right")
    ax[0].grid(axis="x", visible=False)
    bars(ax[1], ["B 六份", "B+ 线上版", "QQQ"], m.loc[["B", "B+", "QQQ 一直拿"], "最大回撤"], [C["B"], C["B+"], C["QQQ 一直拿"]], pc, False)
    ax[1].yaxis.set_major_formatter(PCT)
    out(f, 37, "与买入持有比较")
    st = json.loads((E.HERE / "Validation_Status.json").read_text())["评分"]
    ks = [k for k in st["B"]["分项"] if "前向" not in k]
    full = [st["B"]["分项"][k]["满分"] for k in ks]
    f = plt.figure(figsize=(8.6, 6.8))
    f.suptitle("综合评分：历史和稳健性强，样本外和过拟合弱", x=.012, y=.985, ha="left", fontsize=14, fontweight="bold")
    f.text(.012, .925, "每条轴是该项得分占满分的比例；真实前向验证还没做，不计入", color=SUB, fontsize=9.3)
    ax = f.add_subplot(polar=True)
    th = np.linspace(0, 2 * np.pi, len(ks), endpoint=False)
    for v in V3:
        y = [st[v]["分项"][k]["得分"] / m_ for k, m_ in zip(ks, full)]
        ax.plot(np.r_[th, th[0]], y + y[:1], color=C[v], lw=2, marker="o", ms=5, label=f"{N[v]}：{st[v]['已验证得分']:.0f} / {st[v]['当前最高可得']}")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(th, [k.split("(")[0] for k in ks], fontsize=9.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([.25, .5, .75, 1], ["", "50%", "", "100%"], fontsize=8)
    ax.legend(loc="lower right", bbox_to_anchor=(1.32, -.08))
    f.subplots_adjust(top=.82, bottom=.08)
    f.savefig(OUT / "38_综合评分雷达.png")
    plt.close(f)
    MADE.append("38_综合评分雷达.png")
    y = csv("baseline/yearly.csv")
    f, ax = fig("修正前后对比：原来的回测偏好看", "修正：波段改成 15:51 真实成交、补上熔断日、卖出规费、分红、整股；三版一起修", (11, 4.8), (1, 3))
    br = csv("baseline/reproduction.csv")
    from common import quick, drawdown, cagr
    rf = D["国债"]
    for a, k, fmt, fn in zip(ax, ("税前年化", "最大回撤", "夏普"), (pc, pc, lambda v: f"{v:.2f}"), (cagr, lambda r: drawdown(r).max(), lambda r: (r - rf[r.index]).mean() / r.std() * 252 ** .5)):
        at = np.arange(3)
        for i, (suf, al) in enumerate((("原始", .4), ("", 1))):
            z = [fn(D[v + suf].dropna()) for v in V3]
            ax_ = a.bar(at + (i - .5) * .38, z, .36, color=[C[v] for v in V3], alpha=al)
            for j, q in enumerate(z):
                a.annotate(fmt(q), (j + (i - .5) * .38, q), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
        a.set_xticks(at, [N[v] for v in V3])
        a.set_title(k + "（浅色＝修正前）", fontsize=11)
        a.grid(axis="x", visible=False)
        if fmt is pc:
            a.yaxis.set_major_formatter(PCT)
    out(f, 39, "修正前后对比")
    f, ax = fig("收益对风险：四版挤在一起，都比拿指数的位置好", "横轴是每年波动，纵轴是税前年化；左上最好", (8.6, 5.4))
    ks = {"A": (12, 6), "B": (12, -12), "C": (-52, -14), "B+": (12, -2), "QQQ 一直拿": (10, 0), "SPY 一直拿（含息）": (10, 0), "现金（短期国债）": (10, 0)}
    m.loc["现金（短期国债）", "波动"] = 0.002
    for k, off in ks.items():
        ax.plot(m.波动[k], m.年化[k], "o", ms=11, color=C.get(k, "#b5b5b5"), mec="white", mew=1.5)
        ax.annotate(N.get(k, k), (m.波动[k], m.年化[k]), xytext=off, textcoords="offset points", va="center", fontsize=9.5)
    xx = np.linspace(0, .25, 5)
    ax.plot(xx, m.年化["现金（短期国债）"] + xx * m.夏普["QQQ 一直拿"], color=SUB, lw=1, ls="--")
    ax.text(.075, .098, "同样的风险，拿 QQQ 加现金能到的线", fontsize=9, color=SUB, rotation=29)
    ax.set_xlim(0, .26)
    ax.set_ylim(0, .27)
    ax.set_xlabel("每年波动")
    ax.set_ylabel("税前年化")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    out(f, 40, "风险收益散点")


if __name__ == "__main__":
    import sys
    OUT.mkdir(exist_ok=True)
    for i in sys.argv[1:] or "123456":
        globals()[f"part{i}"]()
    print(MADE)
