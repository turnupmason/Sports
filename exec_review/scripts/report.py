"""一页结论、完整报告（md 和 pdf）、4 张图。数字全部现取自 results/。约 20 秒。"""
import html
import json
import re
import subprocess

import markdown
import matplotlib

from base import *  # noqa
from base import HERE, OUT, REG, ROOT, VS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
CSS = re.search(r'CSS = """(.*?)"""', (ROOT / "strategy_validation/scripts/report.py").read_text(), re.S)[1]
INK, INK2, GRID, BLUE, ORANGE, GRAY = "#191919", "#5c5c5c", "#ececea", "#257de0", "#f47230", "#b5b5b5"
plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 170})
r = lambda f: pd.read_csv(OUT / f"{f}.csv")
pct = lambda x, d=1: "—" if pd.isna(x) else re.sub(r"^-(0\.?0*%)$", r"\1", f"{float(x):.{d}%}").replace("-", "−")
pp = lambda x, d=2: f"{float(x) * 100:+.{d}f}".replace("-", "−")
num = lambda x, d=2: "—" if pd.isna(x) else f"{float(x):,.{d}f}".replace("-", "−")
NAME = {"七成A2": "七成 A2", "A2用QQQ": "A2（日内用 QQQ）"}
nm = lambda v: NAME.get(v, v)

B, W, L_, FP = r("s1_基线").set_index("谁"), r("s2_真能买的重放"), r("s2_长历史波段"), r("s2_波段成交时点").set_index("在哪儿成交")
S3, J3, RN, WN, ST, SS = r("s3_做空场景"), r("s3_判断").set_index("版本"), r("s3_随机没券"), r("s3_连续5天没券").set_index("版本"), r("s3_多空静态归因"), r("s3_跌满一成天数")
CV, BI, X4, PD, BE, NT = r("s4_覆盖和成本"), r("s4_旧样本有没有偏").set_index("版本"), r("s4_撮合场景"), r("s4_A2减QQQ成交版"), r("s4_平衡点").set_index("报价"), r("s4_隔夜拆分").set_index("版本")
D5, LV, OV, MG, MC, TX = r("s5_三种回撤"), r("s5_倍数和旧价").set_index("版本"), r("s5_超限"), r("s5_保证金"), r("s5_五年抽样"), r("s5_税")
R13, X43, SRC = r("s6_13条规则"), r("s7_43只汇总"), r("s2_成立前汇总")
BD = pd.read_parquet(OUT / "bench_daily.parquet")
s3 = lambda v, k, c="年化": S3[(S3.版本 == v) & S3.场景.str.startswith(k)].iloc[0][c]
w2 = lambda v, k, c="年化": W[(W.版本 == v) & W.列.str.startswith(k)].iloc[0][c]
x4 = lambda v, k, c="年化": X4[(X4.版本 == v) & (X4.情形 == k)].iloc[0][c]
mc = lambda v, k, c: MC[(MC.版本 == v) & (MC.情景 == k)].iloc[0][c]
cv = lambda v, by, g, c: CV[(CV.版本 == v) & (CV.分法 == by) & (CV.组 == g)].iloc[0][c]
pd_ = lambda k, m, q, b=21: PD[(PD.报价 == k) & (PD["TQQQ 每边多付bp"] == m) & (PD.QQQ.fillna("") == q) & (PD.块 == b)].iloc[0]
tx = lambda k, f, n_=False: TX[(TX.策略 == k) & np.isclose(TX.联邦税率, f) & (TX["加3.8%投资税"] == n_)].iloc[0].税后年化
AR, SEE, FIXC, TICK = "自己每一单的真实报价：到达后第一个", "自己每一单的真实报价：目标时刻看得到的", "固定成本表（旧主检验）", "到达后真实逐笔，吃到够量"
LIKE, HALF, NOS, NOH, UP1 = "像历史一样（真实报价成本）", "超额减半（真实报价成本）", "完全不许开空", "完全不许开空＋超额减半", "真实报价再加 1bp"


def md(d):
    c = [str(x) for x in d.columns]
    return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c), *("| " + " | ".join(str(x).replace("|", "／") for x in row) + " |" for row in d.itertuples(index=False))])


def tab(idx, cols, f, head="版本"):
    """行 × 列的小表。f(行, 列) → 字。"""
    return md(pd.DataFrame([{head: nm(i)} | {c: f(i, c) for c in cols} for i in idx]))


def figs():
    x = np.arange(len(VS))
    f, ax = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for a, (t, c, g) in zip(ax, (("全程每年", "年化", "基准年化"), ("2018 年", "2018", "基准2018"), ("2022 年", "2022", "基准2022"))):
        for j, (k, col, lab) in enumerate((("3a", GRAY, "原来，想开空就能开"), ("3b", BLUE, "完全不许新开空"))):
            v = [s3(q, k, c) for q in VS]
            a.bar(x + (j - .5) * .38, v, .36, color=col, label=lab)
            for p, y in zip(x, v):
                a.text(p + (j - .5) * .38, y + .004, pct(y, 0), ha="center", va="bottom", fontsize=9)
        b = J3[g].iloc[0]
        a.bar(4, b, .36, color=ORANGE, label="对照：三分之二 QQQ 加短债")
        a.text(4, b + (.004 if b > 0 else -.004), pct(b, 0), ha="center", va="bottom" if b > 0 else "top", fontsize=9)
        a.set_xticks(range(5), ["B+", "A2", "七成\nA2", "A2用\nQQQ", "对照"], color=INK)
        a.set_yticks([]); a.spines["left"].set_visible(False); a.tick_params(length=0)
        a.set_title(t, loc="left", fontsize=12)
        a.margins(y=.16)
    ax[0].axhline(0, color=INK2, lw=.8); ax[1].axhline(0, color=INK2, lw=.8); ax[2].axhline(0, color=INK2, lw=.8)
    f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    f.savefig(FIG / "f1.png"); plt.close(f)

    f, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    seg = ["1987–1999", "2000–2009", "2010–2015", "2016–2026"]
    how = [("原做法：同一个收盘价成交（做不到）", GRAY, "按同一个收盘价成交（做不到）"), ("严格滞后：下一个收盘才成交", BLUE, "下一个收盘才成交")]
    for j, (h, c, lab) in enumerate(how):
        v = [L_[(L_.时段 == s) & (L_.做法 == h)].年化.iloc[0] for s in seg]
        ax.bar(np.arange(4) + (j - .5) * .36, v, .34, color=c, label=lab)
        for p, y in enumerate(v):
            ax.text(p + (j - .5) * .36, y + .004, pct(y), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(4), seg, color=INK); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.axhline(0, color=INK2, lw=.8); ax.margins(y=.14)
    f.legend(loc="outside lower center", ncols=2, frameon=False)
    f.savefig(FIG / "f2.png"); plt.close(f)

    f, ax = plt.subplots(figsize=(11, 3.7), layout="constrained")
    ms = [0, .1, .2, .5, 1.0]
    for q, c, lab in (("QQQ 不变", BLUE, "只有 TQQQ 多付"), ("QQQ 同步多付", ORANGE, "两边一起多付")):
        z = [pd_("到达后第一个", m, q if m else "") for m in ms]
        y = [a.年化差 * 100 for a in z]
        ax.errorbar(np.arange(5) + (.06 if c == ORANGE else -.06), y, yerr=[[(a.年化差 - a["年化差95%低"]) * 100 for a in z], [(a["年化差95%高"] - a.年化差) * 100 for a in z]], color=c, lw=2, marker="o", ms=8, capsize=4, label=lab)
        ax.annotate(f"{lab} {num(y[-1], 1)}", (4.18, y[-1]), va="center", fontsize=10)
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_xticks(range(5), [f"多付 {m:g} bp" if m else "不多付" for m in ms], color=INK); ax.set_xlim(-.3, 5.1)
    ax.set_ylabel("A2 每年比 QQQ 成交版多赚（百分点）"); ax.grid(axis="y", color=GRID); ax.tick_params(length=0)
    f.savefig(FIG / "f3.png"); plt.close(f)

    f, ax = plt.subplots(figsize=(11, 3.9), layout="constrained")
    sc = [(LIKE, "像历史一样"), ("跌满一成限空", "跌满一成限空"), (UP1, "成本再加 1bp"), (NOS, "完全不许开空"), (HALF, "超额减半"), (NOH, "不许开空＋超额减半")]
    for j, (c, col, lab) in enumerate((("盘中·跌过13%", GRAY, "盘中跌过 13%"), ("盘中·跌过15%", BLUE, "盘中跌过 15%"))):
        v = [mc("七成A2", k, c) for k, _ in sc]
        ax.barh(np.arange(6)[::-1] + (.5 - j) * .38, v, .36, color=col, label=lab)
        for p, y in zip(np.arange(6)[::-1], v):
            ax.text(y + .006, p + (.5 - j) * .38, pct(y, 0), va="center", fontsize=10)
    ax.set_yticks(np.arange(6)[::-1], [b for _, b in sc], color=INK); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    f.legend(loc="outside lower center", ncols=2, frameon=False)
    f.savefig(FIG / "f4.png"); plt.close(f)


pic = lambda i, cap: f"\n![{cap}](figures/f{i}.png)\n\n*{cap}*\n"


def pdf(name, text, css=""):
    (HERE / f"{name}.md").write_text(text, encoding="utf-8")
    h = markdown.markdown(text, extensions=["tables", "sane_lists"]).replace('src="figures/', f'src="{FIG.as_uri()}/')
    f = ROOT / "cache" / f"_{name}.html"
    f.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(name)}</title><style>{CSS}\nimg{{max-width:100%}}tr{{break-inside:avoid}}{css}</style><body>{h}</body></html>', encoding="utf-8")
    subprocess.run(["node", str(ROOT / "strategy_validation/scripts/pdf.js"), str(f), str(HERE / f"{name}.pdf")], check=True)
    f.unlink()


if __name__ == "__main__":
    from text import full, one  # noqa
    figs()
    pdf("一页结论", one(), "body{font-size:9.7pt;line-height:1.5}h1{font-size:17pt;margin:0}h3{margin:9px 0 2px}ul{margin:0}li{margin:2px 0}")
    pdf("复核报告", full(), "h2{break-before:auto;margin-top:30px}")
    print(len(full()), "字")
