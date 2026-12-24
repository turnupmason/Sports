"""总表画成一张手机上看的图：每一年赢没赢 QQQ。数字取自 results/总表*.csv。python3 offer_fig.py → results/总表.png"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

RES = Path(__file__).resolve().parents[1] / "results"
INK, INK2 = "#191919", "#666666"
BIN = [(-1, "#f19b9c", "少赚 10 以上"), (-.10, "#fad9d9", "少赚 2～10 个点"), (-.02, "#efefef", "差不多"), (.02, "#cce3fd", "多赚 2～10"), (.10, "#84b9f3", "多赚 10 以上")]
COL = {"只买 QQQ": "买 QQQ 放着", "现在的": "现在的（上限 1.9）", "底仓五成": "底仓 50%，上限 2.4", "底仓七成半": "底仓 75%，上限 2.4", "底仓十成": "底仓 100%，上限 2.6"}
CRASH = dict(zip(COL, ("七甲（100%）", "新组合 G（0）", "底仓 50%", "底仓 75%", "七甲（100%）")))  # 八甲.csv 里 1987–2015 那段的行名；只买 QQQ 和十成底仓那时是一回事
color = lambda d: next(c for lo, c, _ in reversed(BIN) if d >= lo)
pct = lambda x, d=0: f"{x:.{d}%}".replace("-", "−").replace("−0%", "0%")


def draw():
    plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "text.color": INK})
    Y, T, B = (pd.read_csv(RES / f"{n}.csv", index_col=0) for n in ("总表_逐年", "总表", "八甲"))
    fig, ax = plt.subplots(figsize=(5.4, 9.6)); ax.set_xlim(-.95, 5); ax.set_ylim(24.6, -3.6); ax.axis("off")
    ax.text(-.95, -3.05, "每一年赢没赢“只买 QQQ”", fontsize=16, weight="bold"); ax.text(-.95, -2.35, "历史成绩，没打折、没交税。格子颜色是和 QQQ 比", fontsize=10, color=INK2)
    for i, (_, c, n) in enumerate(BIN):
        x = -.95 + i * 1.19; ax.add_patch(plt.Rectangle((x, -1.92), .2, .42, color=c, lw=0)); ax.text(x + .25, -1.71, n, fontsize=7.6, va="center", color=INK2)
    for j, (n, k) in enumerate(COL.items()):
        ax.text(j + .5, -.5, n, ha="center", va="center", fontsize=10.5, weight="bold")
        for i, y in enumerate(Y.index):
            if j:
                ax.add_patch(plt.Rectangle((j + .03, i + .04), .94, .92, color=color(Y[k][y] - Y["买 QQQ 放着"][y]), lw=0))
            ax.text(j + .5, i + .52, pct(Y[k][y]), ha="center", va="center", fontsize=10.5)
        t = T.loc[k]; q = T.loc["买 QQQ 放着"]
        w = "—" if not j else f"{int(t['赢 QQQ 年数（1bp）'])} 年" if t["赢 QQQ 年数（1bp）"] == t["赢 QQQ 年数（0.5bp）"] else f"{int(t['赢 QQQ 年数（1bp）'])}～{int(t['赢 QQQ 年数（0.5bp）'])} 年"
        for i, v in enumerate((w, pct(t["打折后税后"], 1), pct(t["盘中最深跌"]), pct(B.loc[CRASH[n], "长历史最深跌"]))):
            ax.text(j + .5, 18 + i * 1.45, v, ha="center", va="center", fontsize=11.5, weight="bold" if j else "normal")
    for i, y in enumerate(Y.index):
        ax.text(-.12, i + .52, y, ha="right", va="center", fontsize=10, color=INK2)
    for i, n in enumerate(("十六年里\n赢几年", "打折交税后\n每年", "近十年\n最深跌", "2000 年那种\n最深跌")):
        ax.text(-.95, 18 + i * 1.45, n, ha="left", va="center", fontsize=8.6, color=INK2, linespacing=1.15)
    ax.plot([-.95, 5], [16.75, 16.75], color="#d9d9d9", lw=1)
    ax.text(-.95, 24.2, "2011 至 2016-01 用纳指 100 差价合约算日内，之后用真 QQQ／TQQQ。“2000 年那种”只算底仓和波段。\n底仓三列白天上限 2.4 倍（十成那列 2.6 倍）。历史不保证以后。", fontsize=7.4, color=INK2, va="bottom", linespacing=1.4)
    fig.subplots_adjust(0.035, 0.01, .985, .995); fig.savefig(RES / "总表.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    draw()
