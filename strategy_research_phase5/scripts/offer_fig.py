"""总表画成一张手机上看的图：A2 和只买 QQQ，每一年各赚多少。数字取自 results/总表*.csv。python3 offer_fig.py → results/总表.png"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2 = "#191919", "#666666"
BIN = [(-1, "#f19b9c", "少赚 10 以上"), (-.10, "#fad9d9", "少赚 2～10 个点"), (-.02, "#efefef", "差不多"), (.02, "#cce3fd", "多赚 2～10"), (.10, "#84b9f3", "多赚 10 以上")]
COL = {"只买\nQQQ": "买 QQQ 放着", "A2\n（现在）": "现在的（上限 1.9）", "A2＋\n五成 QQQ": "底仓 50%，上限 2.4", "A2＋\n七成半 QQQ": "底仓 75%，上限 2.4", "A2＋\n十成 QQQ": "底仓 100%，上限 2.6"}
CRASH = dict(zip(COL, ("七甲（100%）", "新组合 G（0）", "底仓 50%", "底仓 75%", "七甲（100%）")))  # 八甲.csv 里 1987–2015 那段的行名；只买 QQQ 和十成底仓那时是一回事
color = lambda d: next(c for lo, c, _ in reversed(BIN) if d >= lo)
pct = lambda x, d=0: f"{x:.{d}%}".replace("-", "−").replace("−0%", "0%")


def draw():
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "text.color": INK})
    Y, T, B = (pd.read_csv(RES / f"{n}.csv", index_col=0) for n in ("总表_逐年", "总表", "八甲"))
    fig, ax = plt.subplots(figsize=(5.4, 10.6)); ax.set_xlim(-.95, 5); ax.set_ylim(27.3, -4.4); ax.axis("off")
    ax.text(-.95, -3.8, "A2 和只买 QQQ，每一年各赚多少", fontsize=15.5, weight="bold")
    ax.text(-.95, -3.05, "红色不是亏钱，是那一年赚得比 QQQ 少；蓝色是比 QQQ 多。前面带负号的才是亏", fontsize=9.2, color=INK2)
    for i, (_, c, n) in enumerate(BIN):
        x = -.95 + i * 1.19; ax.add_patch(plt.Rectangle((x, -2.5), .2, .42, color=c, lw=0)); ax.text(x + .25, -2.29, n, fontsize=7.6, va="center", color=INK2)
    for j, (n, k) in enumerate(COL.items()):
        ax.text(j + .5, -.72, n, ha="center", va="center", fontsize=10, weight="bold", linespacing=1.15)
        for i, y in enumerate(Y.index):
            if j:
                ax.add_patch(plt.Rectangle((j + .03, i + .04), .94, .92, color=color(Y[k][y] - Y["买 QQQ 放着"][y]), lw=0))
            ax.text(j + .5, i + .52, pct(Y[k][y]), ha="center", va="center", fontsize=10.5)
        t = T.loc[k]; lo, hi = (int(t[f"赢 QQQ 年数（{b}bp）"]) if j else 0 for b in ("1", "0.5"))
        for i, v in enumerate((f"{(1 + Y[k]).prod():.0f} 万", f"{int((Y[k] < 0).sum())} 年", "—" if not j else f"{lo} 年" if lo == hi else f"{lo}～{hi} 年", pct(t["盘中最深跌"]), pct(B.loc[CRASH[n], "长历史最深跌"]), pct(t["税后"], 1), pct(t["打折后税后"], 1))):
            ax.text(j + .5, 17.6 + i * 1.28, v, ha="center", va="center", fontsize=11, weight="bold" if j else "normal")
    for i, y in enumerate(Y.index):
        ax.text(-.12, i + .52, y, ha="right", va="center", fontsize=10, color=INK2)
    for i, n in enumerate(("1 万变成", "亏钱的年数", "赢 QQQ 几年", "近十年\n最深跌", "2000 年那种\n最深跌", "交税后每年", "往坏里估\n再交税")):
        ax.text(-.95, 17.6 + i * 1.28, n, ha="left", va="center", fontsize=8.6, color=INK2, linespacing=1.12)
    ax.plot([-.95, 5], [16.6, 16.6], color="#d9d9d9", lw=1)
    ax.text(-.95, 27.1, "每年和“1 万变成”是历史成绩，没交税。“交税后”“往坏里估”是 2016–2026；往坏里估＝假设一部分成绩\n是运气。2016 年 1 月以前的日内用纳指 100 差价合约算。“2000 年那种”只算 QQQ 底仓和波段。历史不保证以后。", fontsize=7.2, color=INK2, va="bottom", linespacing=1.4)
    fig.subplots_adjust(0.035, 0.01, .985, .995); fig.savefig(RES / "总表.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    draw()
