"""第三阶段 55 张图。只读 Raw_Results 和 configs，不重算。样式沿用前两阶段。
python3 figs3.py [编号…]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts"), str(ROOT / "strategy_validation/scripts")]
import charts as P  # noqa  第一阶段的画图工具
from charts import BLUE, DIV, GOOD, INK, P1, PCT, RED, SEQ, SUB, bars, plt  # noqa
import market as M  # noqa
from market import GROUP, SYMS, TECH  # noqa

RAW = HERE / "Raw_Results"
P.OUT = HERE / "Charts"
P.OUT.mkdir(exist_ok=True)
C5 = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#8c8c8c"]
SPAN = "2016-02-01 至 2026-12-22，本金 1 万美元，实测成本，税前"
X44 = "每只从 2016-04 起（上市晚的从上市后第 61 天起），参数全部照搬 QQQ，实测成本，税前"
csv = lambda f, **k: pd.read_csv(RAW / f, **k)
pc = lambda x: "—" if pd.isna(x) else f"{x:.1%}"
p0 = lambda x: "—" if pd.isna(x) else f"{x:.0%}"
n2 = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
GS = list(dict.fromkeys(GROUP.values()))
B, BP, A2, A2Q = "B（QQQ 成交）", "B+（TQQQ＋短债）", "A2（TQQQ＋短债）", "A2 配 QQQ（＋短债）"
HOLD, SAFE = "一直拿 QQQ", "三分之二 QQQ＋短债"


def fig(title, sub=SPAN, size=(9, 5), n=(1, 1), **k):
    f, ax = plt.subplots(*n, figsize=size, **k)
    f.suptitle(title, x=.012, y=1 - .1 / size[1], ha="left", va="top", fontsize=14, fontweight="bold")
    f.text(.012, 1 - .42 / size[1], sub, color=SUB, fontsize=9.3, ha="left", va="top")
    return f, ax


def out(f, no, name):
    P.out(f, no, name, 1 - .68 / f.get_figheight())


def group(ax, D, fmt=None, colors=C5, width=.8, tag=None):
    n, at = D.shape[1], np.arange(len(D))
    for i, c in enumerate(D):
        h = ax.bar(at + (i - (n - 1) / 2) * width / n, D[c], width / n * .92, color=colors[i], label=c)
        if tag:
            ax.bar_label(h, [tag(v) for v in D[c]], fontsize=8, color=INK, padding=2)
    ax.set_xticks(at, D.index)
    ax.axhline(0, color="#999", lw=.8)
    ax.grid(axis="x", visible=False)
    ax.margins(y=.12)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n, 5), fontsize=9)
    if fmt:
        ax.yaxis.set_major_formatter(fmt)


def line(ax, D, colors=C5, fmt=None, lw=1.6, loc="upper left"):
    for c, k in zip(colors, D):
        ax.plot(D.index, D[k], color=c, lw=lw, label=k)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(D.shape[1], 5), fontsize=9)
    ax.margins(x=.01)
    if fmt:
        ax.yaxis.set_major_formatter(fmt)


def heat(ax, D, cmap, lo, hi, fmt, fs=7.5, cb=False):
    A = D.to_numpy(float)
    im = ax.imshow(A, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(range(D.shape[1]), D.columns)
    ax.set_yticks(range(len(D)), D.index)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if fmt:
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if np.isfinite(A[i, j]):
                    dark = abs(A[i, j] - mid) > .62 * half if cmap is DIV else (A[i, j] - lo) > .5 * (hi - lo)
                    ax.text(j, i, fmt(A[i, j]), ha="center", va="center", fontsize=fs, color="white" if dark else INK)
    return im


def T(ver=None, cost="主"):
    t = csv("c2_transfer.csv")
    t = t[t.成本 == cost]
    return t if ver is None else t[t.版本 == ver].set_index("标的").reindex(SYMS)


def tint(ix):
    return [C5[1] if s == "QQQ" else C5[0] if s in TECH else "#a9b4c2" for s in ix]


def rank(ax, s, fmt, title=None):
    s = s.dropna().sort_values(ascending=False)
    bars(ax, s.index, s, tint(s.index), fmt)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_xticklabels([])
    if title:
        ax.set_title(title, fontsize=10.5)


KEY = "橙＝QQQ，蓝＝其他科技股，灰＝其余"
V = lambda: csv("versions.csv", index_col=0)
D = lambda: pd.read_parquet(RAW / "versions_daily.parquet")
RF = lambda ix: M.riskfree().reindex(ix)
NAV = lambda r: (1 + r).cumprod()
cost = lambda: csv("p2_costs.csv").set_index(["版本", "代码", "类"])
model = lambda: json.loads((HERE / "configs/cost_model.json").read_text())["bp"]


def roll_sharpe(r, w=252):
    x = r - RF(r.index)
    return x.rolling(w).mean() / x.rolling(w).std() * 252 ** .5


def logy(ax, ticks=(1, 2, 4, 8, 16)):
    ax.set_yscale("log")
    ax.set_yticks([t * 1e4 for t in ticks], [f"${t}万" for t in ticks])
    ax.minorticks_off()


def f1():
    v, c = V(), cost()
    f, ax = fig("B 与 B+：真实成本和扣完成本以后", "左：盘中每边成本（按成交金额加权，竖线是 95% 区间）。右：换成实测成本、成本翻倍后的年化", (11, 4.4), (1, 2), gridspec_kw={"width_ratios": [1, 1.5]})
    k = [("B", "QQQ"), ("B+", "TQQQ")]
    x = [c.loc[(a, b, "盘中合计（不含15:59）")] for a, b in k]
    y = np.array([i.按金额平均 for i in x])
    ax[0].bar([0, 1], y, .5, color=[C5[4], C5[0]])
    ax[0].errorbar([0, 1], y, yerr=np.array([[i.按金额平均 - i.金额口径低95 for i in x], [i.金额口径高95 - i.按金额平均 for i in x]]), fmt="none", ecolor=INK, capsize=5)
    for i, z in enumerate(y):
        ax[0].text(i + .06, z, f" {z:.2f}bp", va="bottom", fontsize=9.5)
    ax[0].set_xticks([0, 1], ["B 买卖 QQQ", "B+ 买卖 TQQQ"])
    ax[0].set_ylabel("每 1 美元成交贵多少（bp）")
    ax[0].grid(axis="x", visible=False)
    group(ax[1], v.loc[[B, BP], ["1bp年化", "年化", "成本翻倍年化"]].T.rename({"1bp年化": "每边 1bp", "年化": "实测成本", "成本翻倍年化": "实测成本翻倍"}).rename(columns={B: "B", BP: "B+"}), PCT, [C5[4], C5[0]], tag=pc)
    out(f, 1, "B与B+真实成本对比")


def f2():
    d = D()[[A2, BP, SAFE, HOLD]].dropna()
    f, ax = fig("1 万美元变成多少（对数刻度）", SPAN, (10, 5.2))
    e = 1e4 * NAV(d)
    line(ax, e, [C5[1], C5[0], C5[2], C5[4]])
    logy(ax)
    ax.set_xlim(e.index[0], e.index[-1] + pd.Timedelta(days=560))
    P.N.update({k: "" for k in e})
    P.ends(ax, e.index[-1], [(k, float(e[k].iloc[-1])) for k in e], lambda x: f"${x:,.0f}")
    out(f, 2, "B+与A2资金曲线")


def f3():
    d = D()
    r = NAV(d[A2]) / NAV(d[BP])
    f, ax = fig("A2 的钱 ÷ B+ 的钱", "往上走＝A2 在赢。起点都是 1", (10, 4))
    ax.plot(r.index, r, color=C5[1], lw=1.6)
    ax.axhline(1, color="#999", lw=.8)
    ax.annotate(f"{r.iloc[-1]:.3f} 倍", (r.index[-1], r.iloc[-1]), xytext=(-6, 8), textcoords="offset points", ha="right")
    out(f, 3, "B+与A2相对净值")


def f4():
    d = D()
    e = NAV(d[[A2, BP]])
    x = pd.DataFrame({f"过去 {n}": e[A2] / e[A2].shift(w) - e[BP] / e[BP].shift(w) for n, w in (("6 个月", 126), ("12 个月", 252))})
    f, ax = fig("A2 比 B+ 多赚多少（滚动）", "0 以下＝那段时间 A2 更差", (10, 4.2))
    line(ax, x, [C5[4], C5[1]], P1)
    ax.axhline(0, color="#666", lw=1)
    out(f, 4, "滚动收益差")


def f5():
    d = D()
    x = roll_sharpe(d[A2]) - roll_sharpe(d[BP])
    f, ax = fig("A2 比 B+ 的夏普高多少（滚动 12 个月）", f"有 {(x.dropna() > 0).mean():.0%} 的日子往回看一年是 A2 更好", (10, 4))
    ax.plot(x.index, x, color=C5[1], lw=1.5)
    ax.axhline(0, color="#666", lw=1)
    out(f, 5, "滚动夏普差")


def f6():
    q = csv("p2_etf_spreads.csv").set_index("代码")
    m = model()
    x = pd.Series({s: m[s]["normal"] for s in SYMS}).sort_values()
    f, ax = fig("每只 ETF 盘中买卖一边要多花多少", "半个价差＋下单 5 秒内的价格移动，1 bp＝万分之一。橙＝QQQ，蓝＝其他科技股，灰＝其余", (9, 10.5))
    bars(ax, x.index, x, tint(x.index), lambda v: f"{v:.2f}")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_xlabel("bp")
    out(f, 6, "各ETF成交成本")


def f7():
    c = cost()
    k = [("B", "QQQ"), ("A2-QQQ", "QQQ"), ("B+", "TQQQ"), ("A2", "TQQQ")]
    g = [[c.loc[(a, b, t)] for a, b in k] for t in ("盘中合计（不含15:59）", "15:59日内强平")]
    f, ax = fig("15:59 平仓比平时贵吗", "按成交金额加权，竖线是按交易日重抽的 95% 区间", (10, 4.6))
    at = np.arange(4)
    for i, (n, col) in enumerate((("15:59 以前", C5[4]), ("15:59", C5[1]))):
        y = np.array([z.按金额平均 for z in g[i]])
        ax.bar(at + (i - .5) * .36, y, .33, color=col, label=n)
        ax.errorbar(at + (i - .5) * .36, y, yerr=np.abs(np.array([[z.按金额平均 - z.金额口径低95 for z in g[i]], [z.金额口径高95 - z.按金额平均 for z in g[i]]])), fmt="none", ecolor=INK, capsize=4)
        for a, z in zip(at, y):
            ax.text(a + (i - .5) * .36 + .03, z, f" {z:.2f}", fontsize=9, va="bottom")
    ax.set_xticks(at, ["B（QQQ）", "A2 配 QQQ", "B+（TQQQ）", "A2（TQQQ）"])
    ax.axhline(0, color="#999", lw=.8)
    ax.set_ylabel("bp")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    out(f, 7, "15点59分成本")


def f8():
    t = csv("c2_transfer.csv")
    g = ["0bp", "0.5bp", "1bp", "2bp", "3bp", "5bp", "10bp"]
    f, ax = fig("成本从 0 到 10bp，六份日内的年化怎么掉", "圆点＝实测成本所在的位置。只有圆点在 0 线以上的，日内才真能赚钱", (10, 5.2))
    m = model()
    x = [float(i[:-2]) for i in g]
    for c, s in zip(C5 + ["#d4a017"], ["QQQ", "XLK", "SPY", "IWM", "GLD", "TLT"]):
        y = [t[(t.标的 == s) & (t.版本 == "T04") & (t.成本 == i)].年化.iloc[0] for i in g]
        ax.plot(x, y, color=c, lw=1.7, label=s)
        k = m[s]["normal"]
        ax.plot(k, np.interp(k, x, y), "o", color=c, ms=8, mec="white", mew=1.5)
    ax.axhline(0, color="#666", lw=1)
    ax.set_xlim(0, 5.2)
    ax.set_ylim(-.35, .16)
    ax.set_xlabel("每边成本（bp）")
    ax.yaxis.set_major_formatter(PCT)
    ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1))
    out(f, 8, "成本与年化")


def f9():
    t = csv("c8_tools.csv")
    t = t[(t.方向 == "多空")]
    a = t[t.成本 == "实测"].set_index(["信号", "成交"])
    z = t[t.成本 == "零成本"].set_index(["信号", "成交"])
    n = [f"{i[1]}（{int(a.倍数[i])}倍）" for i in a.index]
    f, ax = fig("同一套日内信号，换不同的 ETF 去做", "左：每边成本（bp）。右：年化，灰＝不花成本，蓝＝实测成本。每 1 美元本金的信号仓位都一样大", (11, 5.4), (1, 2), gridspec_kw={"width_ratios": [1, 1.4]})
    bars(ax[0], n, a.每边成本bp, C5[1], lambda v: f"{v:.2f}")
    at = np.arange(len(n))
    ax[1].barh(at - .2, z.年化.reindex(a.index), .36, color=C5[4], label="不花成本")
    h = ax[1].barh(at + .2, a.年化, .36, color=C5[0], label="实测成本")
    ax[1].bar_label(h, [pc(v) for v in a.年化], fontsize=8.5, padding=3)
    ax[1].set_yticks(at, n)
    ax[1].invert_yaxis()
    ax[1].axvline(0, color="#999", lw=.8)
    ax[1].grid(axis="y", visible=False)
    ax[1].xaxis.set_major_formatter(PCT)
    ax[1].margins(x=.12)
    ax[1].legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    out(f, 9, "执行工具成本")


def f10():
    a, b = csv("p4_bplus_daily.csv", index_col=0), csv("p4_a2_daily.csv", index_col=0)
    f, ax = fig("每天最高时等于压了几倍的 QQQ", "B+ 与 A2 每个交易日盘中最高的等效倍数", (10, 4.4))
    k = np.arange(0, 2.5, .1)
    ax.hist([a.最大等效倍, b.最大等效倍], k, color=[C5[0], C5[1]], label=["B+", "A2"])
    ax.axvline(1.9, color=RED, lw=1.3, ls="--")
    ax.text(1.92, ax.get_ylim()[1] * .92, "上限 1.9", color=RED, fontsize=9)
    ax.set_xlabel("倍")
    ax.set_ylabel("天数")
    ax.legend(loc="upper left")
    out(f, 10, "敞口分布")


def f11():
    x = csv("p4_over_days.csv", parse_dates=["t"])
    f, ax = fig("B+ 哪些天超过了 1.9 倍，为什么", f"共 {len(x)} 天。真正超得多的，都是 15:51 加波段时日内仓位还没平", (10, 4.6))
    for c, k in zip([C5[1], C5[0], C5[2]], ["15:51 加波段时日内没平", "开仓成交那刻就略超（价格在判断后变了）", "开仓后价格涨跌推上去"]):
        z = x[x.类 == k]
        ax.scatter(z.t, z.最高, s=16, color=c, label=f"{k}（{len(z)} 天）", edgecolor="white", linewidth=.4)
    ax.axhline(1.9, color="#666", lw=1)
    ax.set_ylabel("当天最高倍数")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, fontsize=8.5)
    out(f, 11, "超限记录")


def f12():
    r = csv("p4_risk_versions.csv")
    f, ax = fig("不同风险限制：少赚多少，换来多小的回撤", "每个点一个版本，越靠左上越好", (10, 5.4))
    for c, v in zip(C5[:2], ("B+", "A2")):
        z = r[r.版本 == v]
        ax.scatter(z.回撤, z.年化, s=70, color=c, label=v, edgecolor="white", linewidth=1.2)
        for i, (_, q) in enumerate(z.iterrows()):
            ax.annotate(q.风控.split()[0], (q.回撤, q.年化), xytext=(7, [4, -12, 4, 4, 14, 4, 4][i]), textcoords="offset points", fontsize=8.5)
    ax.xaxis.set_major_formatter(P1)
    ax.yaxis.set_major_formatter(P1)
    ax.set_xlabel("最大回撤\nR0 冻结版　R1 严守1.9　R2 严守1.75　R3 严守1.5　R4 15:51先算余额　R5a 波段挪到15:59　R5b 日内15:51先平")
    ax.set_ylabel("年化")
    ax.legend(loc="lower right")
    out(f, 12, "风险限制对比")


def years(ver="T15"):
    d = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
    d = pd.DataFrame({s: d[f"{s}|{ver}"] for s in SYMS})
    y = (1 + d).groupby(d.index.year).prod(min_count=30) - 1
    return y.T


def f13():
    y = years()
    f, ax = fig("44 只 ETF 逐年收益：整套策略（六份日内＋波段＋短债）", X44, (10, 13))
    heat(ax, y, DIV, -.4, .4, lambda v: f"{v:.0%}", 8)
    ax.xaxis.tick_top()
    out(f, 13, "年度收益热力图")


VS = {"T01": "长期持有", "T04": "六份日内", "T05": "A2日内", "T08": "波段", "T13": "日内＋波段", "T14": "A2＋波段", "T15": "整套六份", "T16": "整套A2"}


def f14():
    t = T()
    x = t.pivot(index="标的", columns="版本", values="夏普").reindex(SYMS)[list(VS)].rename(columns=VS)
    f, ax = fig("44 只 ETF × 8 个版本的夏普", X44, (10, 13))
    heat(ax, x, DIV, -1.5, 1.5, n2, 8)
    ax.xaxis.tick_top()
    out(f, 14, "夏普热力图")


def f15():
    x = T().pivot(index="标的", columns="版本", values="回撤").reindex(SYMS)[list(VS)].rename(columns=VS)
    f, ax = fig("44 只 ETF × 8 个版本的最大回撤", X44 + "。颜色越深跌得越多", (10, 13))
    heat(ax, x, SEQ, 0, .8, p0, 8)
    ax.xaxis.tick_top()
    out(f, 15, "回撤热力图")


def f16():
    a, b = T("T01"), T("T15")
    o = (b.年化 - a.年化).sort_values(ascending=False).index
    f, ax = fig("整套策略对“一直拿着不动”", X44 + "。灰点＝一直拿着，彩点＝策略", (10, 11))
    at = np.arange(len(o))
    ax.hlines(at, a.年化[o], b.年化[o], color="#cfcfcf", lw=2)
    ax.scatter(a.年化[o], at, s=42, color="#8c8c8c", zorder=3, label="一直拿着")
    ax.scatter(b.年化[o], at, s=42, color=[GOOD if b.年化[s] > a.年化[s] else RED for s in o], zorder=3)
    ax.set_yticks(at, o, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color="#999", lw=.8)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel(f"年化。绿＝策略更高（{(b.年化 > a.年化).sum()} 只），红＝策略更低（{(b.年化 <= a.年化).sum()} 只）")
    out(f, 16, "对比长期持有")


def f17():
    f, ax = fig("扣掉大盘涨跌的功劳后，每年还多赚多少（阿尔法）", X44 + "。" + KEY, (9, 10.5))
    rank(ax, T("T15").阿尔法, pc)
    out(f, 17, "风险调整超额排名")


def two_rank(no, name, title, ver):
    z, m = T(ver, "0bp" if ver == "T04" else "主"), T(ver)
    f, ax = fig(title, X44 + "。" + KEY, (11, 10.5), (1, 2))
    if ver == "T04":
        rank(ax[0], z.年化, pc, "年化，不花任何成本")
        rank(ax[1], m.年化, pc, "年化，扣实测成本")
    else:
        rank(ax[0], m.年化, pc, "年化")
        rank(ax[1], m.夏普 - T("T01").夏普, n2, "夏普比一直拿着高多少")
    out(f, no, name)


def f18():
    two_rank(18, "日内跨标的排名", "日内突破在哪些 ETF 上赚钱", "T04")


def f19():
    two_rank(19, "波段跨标的排名", "波段规则在哪些 ETF 上赚钱", "T08")


def f20():
    m = csv("c12_mechanism.csv").set_index("标的").reindex(SYMS)
    f, ax = fig("A2 比六份好多少（夏普差，日内＋波段）", "左：扣实测成本。右：不花成本时，剩下的就不是省钱带来的。" + KEY, (11, 10.5), (1, 2))
    rank(ax[0], m.夏普改善, lambda v: f"{v:+.2f}", "扣实测成本")
    rank(ax[1], m.零成本下夏普改善, lambda v: f"{v:+.2f}", "不花成本")
    out(f, 20, "A2跨标的改善")


def f21():
    a, b = T("T04"), T("T08")
    f, ax = fig("每只 ETF 上，一段交易赚钱的比例", X44, (10, 4.4), (1, 2), sharey=True)
    for x, s, n in ((ax[0], a.段胜率, "六份日内"), (ax[1], b.段胜率, "波段四条")):
        x.hist(s, np.arange(.2, .9, .025), color=C5[0], edgecolor="white")
        x.axvline(s["QQQ"], color=C5[1], lw=2)
        x.text(s["QQQ"] + .006, x.get_ylim()[1] * .9, f"QQQ {s['QQQ']:.0%}", color=INK, fontsize=9)
        x.set_title(f"{n}：中位 {s.median():.0%}", fontsize=10.5)
        x.xaxis.set_major_formatter(PCT)
        x.set_xlabel("赚钱的比例")
    ax[0].set_ylabel("ETF 只数")
    out(f, 21, "胜率分布")


def f22():
    f, ax = fig("按类别看：每一点是一只 ETF", X44 + "，整套策略。横线＝该类中位", (10, 5))
    t = T("T15")
    for i, g in enumerate(GS):
        y = t.年化[t.类别 == g]
        ax.scatter(np.full(len(y), i) + np.linspace(-.16, .16, len(y)), y, s=46, color=tint(y.index), edgecolor="white", zorder=3)
        ax.hlines(y.median(), i - .3, i + .3, color=INK, lw=1.6)
        ax.text(i + .32, y.median(), pc(y.median()), fontsize=8.5, va="center")
    ax.axhline(0, color="#999", lw=.8)
    ax.set_xticks(range(len(GS)), GS)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-.6, len(GS) - .2)
    out(f, 22, "类别收益分布")


def f23():
    t = csv("c2_transfer.csv")
    g = ["0bp", "0.5bp", "1bp", "2bp", "3bp", "5bp", "10bp"]
    x = t[(t.版本 == "T15") & t.成本.isin(g)].groupby(["类别", "成本"]).年化.median().unstack().reindex(GS)[g]
    f, ax = fig("成本越高，每一类还剩多少（整套策略，类内中位年化）", X44, (9.5, 4.6))
    heat(ax, x, DIV, -.4, .4, pc, 9.5)
    ax.set_xlabel("每边成本")
    out(f, 23, "类别成本敏感")


def f24():
    s = csv("c3_share.csv").set_index("版本").loc[["T04", "T05", "T08", "T13", "T14", "T15", "T16"]]
    k = ["扣成本后赚钱", "同风险赢长期持有（夏普）", "阿尔法>0", "成本翻倍还赚", "夏普>0.5", "夏普>1"]
    x = s[k]
    x.index = [VS[i] for i in x.index]
    f, ax = fig("参数一个不改，搬到另外 43 只 ETF 上，有多少只过关", X44 + "，不含 QQQ", (10, 4.8))
    heat(ax, x, SEQ, 0, 1, p0, 10)
    ax.set_xticks(range(len(k)), ["扣成本后赚钱", "同风险赢长期持有", "阿尔法为正", "成本翻倍还赚", "夏普>0.5", "夏普>1"])
    out(f, 24, "零调整迁移")


def f25():
    w = csv("c3_walk.csv")
    w = w[w.窗口 == "滚动4年"]
    x = w.groupby("验证年")[["同标的_训练期", "同标的_下一年", "没参与的标的_下一年", "没参与标的_下一年_长期持有"]].mean()
    x.columns = ["挑的时候", "同一批标的、下一年", "没参与挑的标的、下一年", "没参与挑的标的：一直拿着"]
    f, ax = fig("时间和标的都换掉以后：夏普还剩多少", "每年只用前 4 年、不含某一类的标的挑版本，再看下一年。夏普是标的平均", (11, 4.6))
    group(ax, x, None, [C5[4], C5[0], C5[1], C5[2]])
    out(f, 25, "跨时间跨资产")


def f26():
    x = csv("c3_leave_one.csv")
    f, ax = fig("每次拿掉一只 ETF，平均结果变多少", "每点＝拿掉一只后其余 ETF 的平均（类别等权）。点挤在一起＝结论不靠某一只", (11, 4.4), (1, 4))
    for a, (k, z) in zip(ax, x.groupby("检验", sort=False)):
        pct = k[:2] in ("G1", "G2")
        a.scatter(z.其余的平均, np.random.default_rng(1).uniform(-.3, .3, len(z)), s=22, color=C5[0], alpha=.8, edgecolor="white", linewidth=.5)
        i = z.loc[(z.其余的平均 - z.其余的平均.median()).abs().idxmax()]
        a.annotate(f"拿掉 {i.留出}", (i.其余的平均, 0), xytext=(0, 48), textcoords="offset points", fontsize=8.5, ha="center")
        a.set_title({"G1": "日内净年化", "G2": "波段阿尔法", "G3": "整套夏普－持有", "A2": "A2 夏普－六份"}[k[:2]], fontsize=10.5)
        a.set_yticks([])
        a.set_ylim(-1, 1)
        w = max(abs(z.其余的平均).max() * 1.3, .01)
        a.set_xlim(-w, w)
        a.axvline(0, color=RED, lw=1)
        a.xaxis.set_major_formatter(P1 if pct else P.FuncFormatter(lambda v, _: f"{v:.2f}"))
        a.tick_params(axis="x", labelsize=8)
    out(f, 26, "留一只")


def f27():
    t = csv("c3_tests.csv")
    f, ax = fig("每次拿掉一整类，结论变不变", "日内净年化、波段阿尔法是百分比；后两个是夏普差。带线的是 95% 区间；红线＝0", (12, 4.8), (1, 4), sharey=True)
    for a, (k, z) in zip(ax, t.groupby("检验", sort=False)):
        z = z[(z.块 == 21) & (z.成本 == "实测")].set_index("范围")
        z = z.loc[["正式：不含 QQQ"] + [f"留出 {g}" for g in GS]]
        at = np.arange(len(z))
        a.errorbar(z.估计, at, xerr=np.abs(np.array([z.估计 - z["低2.5%"], z["高97.5%"] - z.估计])), fmt="o", color=C5[0], ecolor="#9fb8d8", ms=6, capsize=3)
        a.axvline(0, color=RED, lw=1)
        a.set_yticks(at, ["不含 QQQ，全部"] + [f"拿掉{g}" for g in GS])
        a.set_title({"G1": "日内净年化", "G2": "波段阿尔法", "G3": "整套夏普－持有", "A2": "A2 夏普－六份"}[k[:2]], fontsize=10.5)
        a.xaxis.set_major_formatter(P1 if k[:2] in ("G1", "G2") else P.FuncFormatter(lambda v, _: f"{v:.1f}"))
        a.tick_params(axis="x", labelsize=8)
    ax[0].invert_yaxis()
    out(f, 27, "留一类")


def f28():
    t = csv("c12_thresholds.csv")
    t = t[t.标的 != "QQQ!"]
    x = t.pivot(index="标的", columns="阈值", values="夏普差").reindex(SYMS)
    f, ax = fig("“差多少才动”从 0% 调到 95%，夏普变多少", "细线＝一只 ETF，粗线＝中位，橙线＝QQQ（日内＋波段，实测成本）。只看平不平，没有据此改 40%", (10, 5))
    for s in SYMS:
        ax.plot(x.columns, x.loc[s], color="#c9d3e0", lw=.9)
    ax.plot(x.columns, x.median(), color=C5[0], lw=2.6, label="44 只中位")
    ax.plot(x.columns, x.loc["QQQ"], color=C5[1], lw=2.2, label="QQQ")
    ax.axhline(0, color="#666", lw=1)
    ax.axvline(.4, color="#999", lw=1, ls="--")
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("差到满仓的多少才动")
    ax.set_ylabel("比六份的夏普高多少")
    ax.legend(loc="upper left")
    out(f, 28, "阈值稳定性")


def corr(no, name, title, file, sub):
    c = csv(file, index_col=0)
    link = RAW / f"c5_link_{'整套A2' if '整套' in file else '标的本身'}.npy"
    from scipy.cluster.hierarchy import leaves_list
    o = [SYMS[i] for i in leaves_list(np.load(link))]
    f, ax = fig(title, sub, (10.5, 10))
    im = heat(ax, c.loc[o, o], DIV, -1, 1, None)
    ax.tick_params(labelsize=7.5)
    ax.tick_params(axis="x", rotation=90)
    f.colorbar(im, ax=ax, shrink=.5, pad=.02)
    out(f, no, name)


def f29():
    corr(29, "原始收益相关", "44 只 ETF 自己的日收益相关", "c5_corr_标的本身_pearson.csv", "2018-09 至 2026-12，按相似度排序。蓝＝同涨同跌，红＝相反")


def f30():
    corr(30, "策略收益相关", "同一套 A2 策略在 44 只 ETF 上的收益相关", "c5_corr_整套A2_pearson.csv", "2018-09 至 2026-12，按相似度排序。比原始收益浅，才说明策略带来了分散")


def f31():
    corr(31, "极端下跌相关", "QQQ 当天跌超 1.5% 时，策略收益的相关", "c5_corr_整套A2_down.csv", "2018-09 至 2026-12，只取那些日子。排序和上一张相同")


def f32():
    from scipy.cluster.hierarchy import dendrogram
    f, ax = fig("把策略收益相似的 ETF 归到一起", "2018-09 至 2026-12 的 A2 整套策略日收益。越早连在一起越像", (12, 5.4))
    dendrogram(np.load(RAW / "c5_link_整套A2.npy"), labels=SYMS, ax=ax, color_threshold=0, above_threshold_color=C5[0], leaf_font_size=8.5)
    ax.set_ylabel("距离（0＝完全一样）")
    ax.grid(axis="x", visible=False)
    out(f, 32, "聚类树")


def f33():
    x = csv("c5_pca.csv").set_index("看什么")[["第一主成分", "前3", "前5", "前10"]].T
    f, ax = fig("前几个共同因素能解释多少波动", "44 只，2018-09 至 2026-12。第一个因素占得越多，说明其实都在押同一件事", (10, 4.6))
    group(ax, x, PCT, tag=p0)
    out(f, 33, "主成分解释")


def f34():
    a = csv("c5_adding.csv")
    f, ax = fig("一只一只加进来：真正独立的来源有几个，夏普有没有变好", "从 QQQ 起，按成交额从大到小加，反波动分配，A2 整套", (11, 4.6), (1, 2))
    ax[0].plot(a.只数, a.只数, color="#ccc", lw=1, ls="--", label="如果完全独立")
    ax[0].plot(a.只数, a.有效独立份数, color=C5[0], lw=2, label="实际有效份数")
    ax[0].legend()
    ax[0].set_xlabel("ETF 只数")
    ax[1].plot(a.只数, a.夏普, color=C5[1], lw=2)
    ax[1].set_title("组合夏普", fontsize=10.5)
    ax[1].axhline(a.夏普[0], color="#999", lw=1, ls="--")
    ax[1].text(44, a.夏普[0], "只做 QQQ ", ha="right", va="bottom", fontsize=9, color=SUB)
    ax[1].set_xlabel("ETF 只数")
    out(f, 34, "有效独立来源")


PF = ["P01", "P07", "P09", "P10", "P14"]
PN = {"P01": "单跑 QQQ", "P02": "＋SPY", "P03": "＋IWM", "P07": "QQQ＋GLD", "P08": "QQQ＋TLT", "P09": "QQQ＋GLD＋TLT", "P10": "五只（＋SPY＋IWM）", "P13": "十只", "P14": "全部合格"}
PSUB = "2016-10 至 2026-12，1 万美元一本账，等风险分配，每月调，A2 规则，实测成本，税前"


def f35():
    d = pd.read_parquet(RAW / "c6_daily.parquet")[PF].dropna().rename(columns=PN)
    f, ax = fig("多资产组合：1 万美元变成多少（对数刻度）", PSUB, (10, 5.2))
    e = 1e4 * NAV(d)
    line(ax, e, [C5[4], C5[1], C5[2], C5[0], C5[3]])
    logy(ax, (1, 2, 4, 8))
    ax.set_xlim(e.index[0], e.index[-1] + pd.Timedelta(days=480))
    P.N.update({k: "" for k in e})
    P.ends(ax, e.index[-1], [(k, float(e[k].iloc[-1])) for k in e], lambda x: f"${x:,.0f}")
    out(f, 35, "组合资金曲线")


def f36():
    d = pd.read_parquet(RAW / "c6_daily.parquet")[["P01", "P07", "P10", "P14"]].dropna().rename(columns=PN)
    e = NAV(d)
    f, ax = fig("多资产组合：离最高点跌了多少", PSUB, (10, 5.6), (4, 1), sharex=True, sharey=True)
    for a, c, k in zip(ax, [C5[4], C5[1], C5[0], C5[3]], e):
        x = e[k] / e[k].cummax() - 1
        a.fill_between(x.index, x, 0, color=c, alpha=.75, lw=0)
        a.text(.005, .1, f"{k}　最深 {-x.min():.1%}", transform=a.transAxes, fontsize=9.5)
        a.yaxis.set_major_formatter(PCT)
    out(f, 36, "组合回撤曲线")


def f37():
    t = csv("c6_portfolios.csv")
    a = t[(t.逻辑 == "A2整套") & t.口径.eq("正式")].set_index("编号")
    f, ax = fig("每个组合：冒多大险、赚多少", PSUB + "。虚线＝单跑 QQQ 按比例掺现金", (10, 6))
    w = a.波动["P01"]
    ax.plot([0, w * 1.05], [a.年化["P01"] - a.夏普["P01"] * w, a.年化["P01"] + a.夏普["P01"] * w * .05], color="#999", lw=1, ls="--")
    for p, q in a.iterrows():
        ax.scatter(q.波动, q.年化, s=80, color=C5[1] if p == "P01" else C5[0], edgecolor="white", linewidth=1.3, zorder=3)
        left = p in ("P01", "P09", "P10")
        ax.annotate(f"{p[1:]} {q.组合}", (q.波动, q.年化), xytext=(-7 if left else 7, 4 if p in ("P01", "P07", "P08", "P10", "P13", "P14") else -10 if p in ("P04", "P09", "P15", "P16", "P17") else -3), textcoords="offset points", fontsize=8.3, ha="right" if left else "left")
    ax.set_xlim(0, w * 1.35)
    ax.set_xticks(np.arange(0, w * 1.35, .05))
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("年波动")
    ax.set_ylabel("年化")
    out(f, 37, "组合风险收益")


ALLOC = lambda: pd.concat(csv(f"c6_alloc{i}.csv") for i in range(3))


def f38():
    t = ALLOC()
    x = t[t.调整 == "月"].pivot(index="编号", columns="分配", values="夏普")
    o = ["等权", "反波动", "等风险（ERC）", "风险平价（只看波动和相关，按类别）", "HRP", "有上限的最小方差", "固定类别风险预算", "聚类后等风险"]
    names = csv("c6_portfolios.csv").drop_duplicates("编号").set_index("编号").组合
    x = x[o]
    x.index = [f"{i} {names[i]}" for i in x.index]
    x.columns = ["等权", "反波动", "等风险", "类别风险平价", "HRP", "最小方差", "类别预算", "聚类等险"]
    f, ax = fig("钱怎么分，差别大吗（夏普）", PSUB.replace("等风险分配，", ""), (11, 7))
    lo, hi = np.nanmin(x), np.nanmax(x)
    heat(ax, x, SEQ, lo, hi, n2, 9)
    ax.xaxis.tick_top()
    out(f, 38, "资金分配方法")


def contrib(no, name, title, col):
    c = csv("c6_contrib.csv")
    f, ax = fig(title, PSUB, (12, 4.8), (1, 4))
    for a, p in zip(ax, ["P07", "P09", "P10", "P13"]):
        z = c[c.编号 == p].set_index("标的")[col].sort_values(ascending=False)
        bars(a, z.index, z, tint(z.index), p0)
        a.set_title(PN[p], fontsize=10.5)
        a.set_xticklabels([])
        lo, hi = a.get_xlim()
        a.set_xlim(lo - .18 * (hi - lo) * (lo < 0), hi)
    out(f, no, name)


def f39():
    contrib(39, "利润贡献", "组合赚的钱，每只 ETF 出了多少", "收益占比")


def f40():
    contrib(40, "风险贡献", "组合的波动，每只 ETF 占了多少", "风险占比")


def f41():
    t = csv("c6_size.csv")
    x = t[t.试什么 == "本金"].pivot(index="编号", columns="值", values="年化").loc[["P01", "P07", "P09", "P10", "P13", "P14"]]
    f, ax = fig("本金多大才跑得动", "整股买卖、每单最多吃掉那一分钟成交量的 5%。" + "左：年化。右：比 50 万本金少赚多少", (11.5, 4.6), (1, 2))
    x.index = [PN[i] for i in x.index]
    x.columns = [f"${int(c) / 1e4:g}万" for c in x.columns]
    heat(ax[0], x, SEQ, 0, x.max().max(), pc, 9)
    y = x.sub(x["$50万"], axis=0)
    w = max(abs(y).max().max(), .01)
    heat(ax[1], y, DIV, -w, w, lambda v: f"{v:+.1%}", 9)
    ax[1].set_yticklabels([])
    out(f, 41, "本金规模")


def f42():
    w = csv("c6_weights_P10.csv", index_col=0, parse_dates=True)
    f, ax = fig("五只组合每月给每只分多少（等风险）", "只用昨天以前的数据算。波动小的分得多，所以 TLT、GLD 常常比 QQQ 多", (10, 4.6))
    ax.stackplot(w.index, w.T.to_numpy(), labels=w.columns, colors=[C5[1], C5[0], C5[3], "#d4a017", C5[2]], edgecolor="white", linewidth=.6)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 1)
    ax.margins(x=0)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1))
    out(f, 42, "份额变化")


MAIN = [BP, A2, A2Q, "P07 QQQ＋GLD", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", SAFE, HOLD]
SH = {B: "B", BP: "B+", A2: "A2", A2Q: "A2 配 QQQ", "P07 QQQ＋GLD": "QQQ＋GLD", "P09 QQQ＋GLD＋TLT": "三只", "P10 QQQ＋SPY＋IWM＋GLD＋TLT": "五只", "P13 股票加防御 10 只": "十只", "P14 全部合格 ETF": "全部", SAFE: "2/3 QQQ＋短债", HOLD: "拿 QQQ"}


def f43():
    t = csv("c9_drop.csv").pivot(index="版本", columns="做法", values="年化").loc[MAIN, ["完整", "去掉2018", "去掉2022", "去掉2018和2022", "去掉最好一年"]]
    t.index = [SH[i] for i in t.index]
    f, ax = fig("去掉 2018 和 2022 年以后，年化变多少", "去掉熊市会抬高长期持有，所以要看策略和“拿 QQQ”的差", (11.5, 4.8))
    group(ax, t, PCT, C5[4:] + C5[:4])
    out(f, 43, "去掉熊市")


def f44():
    t = csv("c9_history.csv").pivot(index="时段", columns="版本", values="收益")[MAIN].rename(columns=SH)
    o = [k for k in ("2018年四季度", "2020年疫情暴跌", "2020年反弹", "2022年加息熊市", "2023年", "2024年", "2025年2–4月急跌", "2025年", "2026年到12-22") if k in t.index]
    f, ax = fig("历史上的难关和好年份：每个版本赚赔多少", SPAN + "。组合从 2016-10 起", (11, 5.4))
    heat(ax, t.loc[o], DIV, -.5, .5, pc, 9.5)
    ax.xaxis.tick_top()
    out(f, 44, "压力测试")


def f45():
    d = csv("c10_paths.csv")
    f, ax = fig("A2 未来 5 年可能的走法（按历史重排）", "把历史切成 21 天一段打乱重接。假定以后和过去一样好，这一点没人能保证", (10, 5))
    x = np.arange(len(d)) * 5 / 252
    for c in d.columns[5:]:
        ax.plot(x, d[c], color="#d5dde8", lw=.6)
    ax.fill_between(x, d.iloc[:, 0], d.iloc[:, 4], color=C5[0], alpha=.15, lw=0)
    ax.fill_between(x, d.iloc[:, 1], d.iloc[:, 3], color=C5[0], alpha=.25, lw=0)
    ax.plot(x, d.iloc[:, 2], color=C5[0], lw=2)
    ax.set_yscale("log")
    ax.set_yticks([.7, 1, 2, 4, 8], ["$0.7万", "$1万", "$2万", "$4万", "$8万"])
    ax.minorticks_off()
    ax.set_ylim(.6, 10)
    ax.set_xlabel("年。粗线＝中位；深带＝中间一半；浅带＝中间九成")
    out(f, 45, "蒙特卡洛路径")


def quant(suffix, ax, k, fmt, names):
    q = csv("c10_quantiles.csv", index_col=0)
    for c, v in zip(C5, names):
        ax.plot(q[f"{v}|{suffix}"], 1 - q.index / 100, color=c, lw=2, label=SH[v])


def f46():
    f, ax = fig("5 年里最大回撤超过某个数的机会", "横轴选一个跌幅，看线有多高。左：历史收益维持。右：超额收益减半", (11, 4.8), (1, 2), sharey=True)
    for a, s, t in zip(ax, ("5|0|dd", "5|0.5|dd"), ("历史收益维持", "超额收益减半")):
        quant(s, a, None, None, [BP, A2, "P07 QQQ＋GLD", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", HOLD])
        a.set_xlim(.05, .6)
        a.xaxis.set_major_formatter(PCT)
        a.yaxis.set_major_formatter(PCT)
        a.set_title(t, fontsize=10.5)
        a.set_xlabel("最大回撤")
    ax[0].legend(fontsize=9)
    out(f, 46, "最大回撤概率")


def f47():
    q = csv("c10_quantiles.csv", index_col=0)
    f, ax = fig("1 万美元 5 年、10 年后变成多少", "细线＝中间九成，粗线＝中间一半，点＝中位。空心＝超额收益减半", (11, 5), (1, 2))
    for a, y in zip(ax, (5, 10)):
        n = [BP, A2, "P07 QQQ＋GLD", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", HOLD]
        for i, v in enumerate(n):
            for j, d in enumerate(("0", "0.5")):
                z = np.interp([5, 25, 50, 75, 95], q.index, q[f"{v}|{y}|{d}"]) * 1e4
                yy = i + (j - .5) * .36
                a.hlines(yy, z[0], z[4], color=C5[j], lw=1.5)
                a.hlines(yy, z[1], z[3], color=C5[j], lw=5)
                a.plot(z[2], yy, "o", color="white" if j else C5[j], mec=C5[j], mew=1.8, ms=8, label=("历史收益维持", "超额收益减半")[j] if not i else None)
        a.set_yticks(range(len(n)), [SH[v] for v in n])
        a.invert_yaxis()
        a.set_xscale("log")
        k = [5e3, 1e4, 2e4, 4e4, 8e4, 16e4, 32e4][:5 if y == 5 else 7]
        a.set_xticks(k, [f"${x / 1e4:g}万" for x in k])
        a.minorticks_off()
        a.set_title(f"{y} 年", fontsize=10.5)
        a.grid(axis="y", visible=False)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2, fontsize=9)
    out(f, 47, "终值分布")


def f48():
    t = csv("c10_mc.csv")
    t = t[(t.年数 == 5) & (t.办法 == "21天区块") & (t.情景.str.startswith("超额") | t.情景.eq("历史收益维持"))]
    x = t.pivot(index="情景", columns="版本", values="年化中位")
    f, ax = fig("优势缩水后，5 年年化的中位数", "“超额收益少 X%”＝比短债多赚的那部分打折", (10, 4.8))
    for c, v in zip(C5, [BP, A2, "P07 QQQ＋GLD", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", HOLD]):
        y = x[v].reindex(["历史收益维持"] + [f"超额收益少{k}%" for k in (20, 30, 40, 50, 70)])
        ax.plot([0, .2, .3, .4, .5, .7], y, "-o", color=c, lw=1.8, ms=5, label=SH[v])
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("比短债多赚的那部分少多少")
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    out(f, 48, "利润衰减")


def tax():
    t = csv("tax_full_period.csv")
    return t[(t.本金 == 10000) & (t.联邦税率.astype(str).str.replace("%", "").astype(float).isin([24, .24]))].set_index("策略")


def f49():
    t = tax()
    x = t[["税前年化", "税后年化"]]
    f, ax = fig("交完税还剩多少", "联邦 24%＋弗吉尼亚 5.75%，逐日逐笔算税，每年 4 月从账户里交；最后一天全部卖掉", (11, 5))
    x = x.sort_values("税后年化", ascending=False)
    at = np.arange(len(x))
    ax.barh(at - .2, x.税前年化, .36, color=C5[4], label="税前")
    h = ax.barh(at + .2, x.税后年化, .36, color=C5[0], label="税后")
    ax.bar_label(h, [pc(v) for v in x.税后年化], fontsize=9, padding=3)
    ax.set_yticks(at, x.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc="lower right")
    out(f, 49, "税前税后")


def f50():
    d = csv("tax_nav.csv", index_col=0, parse_dates=True)
    k = [c for c in d if c.split("（")[0] in ("A2", "B+", "QQQ 一直拿", "一直拿 QQQ", "2/3 QQQ＋1/3 SGOV", "三分之二 QQQ＋短债")][:5]
    f, ax = fig("交税后的 1 万美元（对数刻度）", "每年 4 月 15 日从账户里交上一年的税；图上没扣最后一天清仓要交的税", (10, 5.2))
    line(ax, d[k], C5)
    logy(ax, (1, 2, 4, 8))
    ax.set_xlim(d.index[0], d.index[-1] + pd.Timedelta(days=560))
    P.N.update({c: "" for c in k})
    P.ends(ax, d.index[-1], [(c, float(d[c].iloc[-1])) for c in k], lambda x: f"${x:,.0f}")
    out(f, 50, "税后资金曲线")


def f51():
    t = csv("c11_all_p.csv")
    f, ax = fig("预先登记的正式检验：有几个是真的", "p 越小越可信。橙＝把所有检验一起算以后的 p（Holm），过了红线（5%）才算数", (10, 6.6))
    at = np.arange(len(t))
    ax.hlines(at, t.原始p.clip(lower=1e-4), t.全部正式一起Holm.clip(lower=1e-4), color="#ddd", lw=2)
    ax.scatter(t.原始p.clip(lower=1e-4), at, s=40, color=C5[4], label="单独看", zorder=3)
    ax.scatter(t.全部正式一起Holm.clip(lower=1e-4), at, s=46, color=C5[1], label="一起算", zorder=3)
    ax.axvline(.05, color=RED, lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 1e-3, .01, .05, .2, 1], ["≤0.0001", "0.001", "0.01", "0.05", "0.2", "1"])
    ax.minorticks_off()
    ax.set_yticks(at, [f"{a} {str(b).split(' ', 1)[-1] if a[0] in 'GA' else b}" for a, b in zip(t.编号, t.内容)], fontsize=8.8)
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    out(f, 51, "显著性对比")


def f52():
    a, b = csv("c11_pbo.csv"), csv("c11_dsr.csv").set_index("版本")
    f, ax = fig("过拟合检查：挑出来的好，是真的好还是挑出来的", "左：过拟合概率，50% 等于抛硬币。右：扣掉“试了很多次”的运气后，真夏普大于 0 的把握，四种算法", (12, 4.8), (1, 2), gridspec_kw={"width_ratios": [1, 1.2]})
    bars(ax[0], ["17 个组合", "其他逻辑和\n同波动版", "43 只标的"], a.PBO, C5[1], pc)
    ax[0].set_xlim(0, .6)
    ax[0].axvline(.5, color="#999", lw=1, ls="--")
    ax[0].set_xticklabels([])
    k = [c for c in b if c.startswith("DSR 同一只") or c.startswith("DSR 从 43 只标的里挑（零")]
    x = b.loc[[v for v in (B, BP, A2, A2Q, "P07 QQQ＋GLD", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", "P14 全部合格 ETF") if v in b.index], k]
    x.index = [SH[i] for i in x.index]
    x.columns = ["QQQ 上改了\n110 次", "QQQ 上改了\n1500 次", "43 只里\n挑一只", "43 只里挑，\n试 1500 次"]
    heat(ax[1], x, SEQ, 0, 1, p0, 9.5)
    ax[1].xaxis.tick_top()
    out(f, 52, "PBO与DSR")


def f53():
    import engine3 as E
    f, ax = fig("前向账本的演练：2026-10-01 到 12-22，各账户 1 万美元起", "拿过去的行情试程序，逐日记账和整段回测差不到一分钱。这不是前向成绩；真正的前向从 2026-12-28 才开始，现在是 0 天", (10, 4.8))
    q = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}
    for c, (k, o) in zip(C5, {"B（B+）": dict(legs=E.FIRST), "C（A2）": dict(legs=E.FIRST, thr=.4), "D（A2 用 QQQ 成交）": dict(legs=q, thr=.4)}.items()):
        n = E.run(["QQQ"], bp=E.measured(), start="2026-10-01", **o)[0].nav
        ax.plot(n.index, n, color=c, lw=1.8, label=k)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    ax.yaxis.set_major_formatter(P.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.text(.5, .5, "历史演练，不是成绩", transform=ax.transAxes, fontsize=26, color="#000", alpha=.07, ha="center", va="center", rotation=15)
    out(f, 53, "前向对账演练")


LIMCN = dict(clock_skew_seconds="本机钟偏差", bars_behind_minutes="行情晚到", bars_missing_minutes="缺分钟线", daily_bars_missing_days="缺日线", quote_age_seconds="报价太旧", asset_status="品种停牌或限制", max_order_equity="单笔太大", max_orders_per_day="当天单子太多", max_exposure="总敞口", margin_use="保证金占用", buying_power="购买力", day_loss="单日亏损", day_gain="单日暴赚")


def f54():
    t = csv("risk_limits.csv")
    r = csv("risk_tests.csv")
    f, ax = fig("13 条风险限制：历史上会拦几次，全开要少赚多少", f"按第二阶段原阈值在 2016–2026 回放。故障注入共 {len(r)} 项，{(r.通过 == '是').sum()} 项和预期一致", (12, 5.4), (1, 2))
    num = lambda s: pd.to_numeric(s.astype(str).str.extract(r"(-?\d+(?:,\d+)*\.?\d*)")[0].str.replace(",", ""), errors="coerce")
    for a, c, n in ((ax[0], "B+ 历史触发", "历史上触发几次（B+）"), (ax[1], "B+ 按当前阈值启用的年化损失（百分点）", "启用后年化少几个百分点")):
        v = num(t[c])
        a.barh(range(len(t)), v.fillna(0), .6, color=[C5[0] if np.isfinite(i) else "#ddd" for i in v])
        for i, (z, s) in enumerate(zip(v, t[c].astype(str))):
            a.text(max(np.nan_to_num(z), 0), i, " " + (s if len(s) < 12 else s[:11] + "…"), va="center", fontsize=8.8)
        a.set_title(n, fontsize=10.5)
        a.set_yticks(range(len(t)), t.限制.map(LIMCN) if a is ax[0] else [""] * len(t))
        a.invert_yaxis()
        a.margins(x=.25)
        a.grid(axis="y", visible=False)
    out(f, 54, "风控测试")


def f55():
    v = V()
    k = [B, BP, A2, A2Q, "A2 严守1.5倍", "P07 QQQ＋GLD", "P09 QQQ＋GLD＋TLT", "P10 QQQ＋SPY＋IWM＋GLD＋TLT", "P13 股票加防御 10 只", "P14 全部合格 ETF", SAFE, HOLD, "一直拿 SPY"]
    x = v.loc[k, ["年化", "回撤", "夏普", "卡玛", "2018年", "2022年", "成本翻倍年化", "超额收益少50%后年化"]]
    good = x.assign(回撤=-x.回撤).rank(pct=True)
    f, ax = fig("最后放一起比", "实测成本、税前。组合从 2016-10 起，其余从 2016-02 起。颜色＝同一列里的名次，越深越好", (12.5, 6))
    heat(ax, good, SEQ, 0, 1.3, None)
    for i in range(len(x)):
        for j, c in enumerate(x):
            z = x.iloc[i, j]
            ax.text(j, i, "—" if pd.isna(z) else n2(z) if c in ("夏普", "卡玛") else pc(z), ha="center", va="center", fontsize=9.5, color="white" if good.iloc[i, j] > .65 else INK)
    ax.set_yticks(range(len(k)), [SH.get(i, i) for i in k])
    ax.set_xticks(range(x.shape[1]), ["年化", "最大回撤", "夏普", "卡玛", "2018", "2022", "成本翻倍", "优势减半"])
    ax.xaxis.tick_top()
    out(f, 55, "综合对比")


if __name__ == "__main__":
    want = [int(x) for x in sys.argv[1:]] or range(1, 56)
    bad = []
    for i in want:
        try:
            globals()[f"f{i}"]()
        except Exception as e:  # 一张画不出不挡别的，最后报错退出
            bad.append(f"图{i}：{type(e).__name__} {e}")
            plt.close("all")
    print(f"画了 {len(list(want)) - len(bad)} 张")
    if bad:
        sys.exit("\n".join(bad))
