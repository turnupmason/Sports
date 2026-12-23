"""要观察多少个交易日，才能分辨 A2 是否真比 B+ 好、B+ 自己的夏普是否真大于 0。
python3 power.py     写 Raw_Results/forward_power.csv 和 forward_power.md（约 20 秒，不联网）
算法：n ＝ (1.645＋0.842)² × 长期方差 ÷ 日均值²。单边 5%、把握 80%。长期方差按自相关修正（Newey-West，21 天），有效天数＝天数×普通方差÷长期方差。
再拿历史日收益按 21 天一块重抽，数一数真有几成把握，核对公式。"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PHASE3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE3.parent / "strategy_research_phase2/scripts"))
import ev  # noqa

ZA, ZB, LAG, BLOCK = 1.6449, 0.8416, 21, 21
AT = (20, 60, 126, 252, 504)
Phi = lambda z: .5 * (1 + math.erf(z / 2 ** .5))


def longrun(x):
    """Newey-West 长期方差。"""
    y = np.asarray(x) - np.mean(x)
    return y @ y / len(y) + 2 * sum((1 - k / (LAG + 1)) * (y[k:] @ y[:-k]) / len(y) for k in range(1, LAG + 1))


def draw(x, n, times, rng):
    """按块重抽 times 段、每段 n 天的均值。"""
    k = -(-n // BLOCK)
    ix = (rng.integers(0, len(x), (times, k))[:, :, None] + np.arange(BLOCK)) % len(x)
    return x[ix.reshape(times, -1)[:, :n]].mean(1)


def line(name, cost, x, frac, rng):
    """x：历史日差（或日超额收益）；frac：把历史均值打几折当作真实优势。"""
    x = np.asarray(x)
    mu, v, lr = x.mean() * frac, x.var(), longrun(x)
    n = math.ceil((ZA + ZB) ** 2 * lr / mu ** 2) if mu > 0 else None
    y = {"比什么": name, "成本": cost, "假定的真实优势": f"历史的 {frac:.0%}", "历史天数": len(x), "历史自己的t值": x.mean() / (lr / len(x)) ** .5, "假定年优势（日均×252）": mu * 252, "日差波动（年化）": v ** .5 * 252 ** .5, "一阶自相关": np.corrcoef(x[1:], x[:-1])[0, 1], "有效样本比例": v / lr,
         "要多少交易日": n, "合多少年": n / 252 if n else None, "不指望回吐要多少交易日": math.ceil((ZA + ZB) ** 2 * max(v, lr) / mu ** 2) if n else None, "双边5%要多少交易日": math.ceil((1.96 + ZB) ** 2 * lr / mu ** 2) if n else None}
    y |= {f"{k}天时的把握": Phi(mu * (k / lr) ** .5 - ZA) for k in AT}
    y["重抽样核对：到那天数真有的把握"] = float((draw(x - x.mean() + mu, n, 2000, rng) > ZA * (lr / n) ** .5).mean()) if n and n < 12000 else None
    return y


def main():
    desk, rng, out = ev.Desk(), np.random.default_rng(20261225), []
    for cost, bp in (("固定1bp", None), ("第二阶段报价估算", json.loads((ev.RAW / "s1_quotes_bp.json").read_text()))):
        b, c = desk.run(bp=bp), desk.run(thr=.4, bp=bp)
        for f in (1.0, .5):
            out.append(line("A2 减 B+ 日收益", cost, c.r - b.r, f, rng))
        for f in (1.0, .5):
            out.append(line("B+ 日超额收益（夏普>0）", cost, b.r - desk.rf.reindex(b.index), f, rng))
    t = pd.DataFrame(out)
    t.to_csv(PHASE3 / "Raw_Results/forward_power.csv", index=False, encoding="utf-8-sig")
    a = t[t.成本 == "第二阶段报价估算"].reset_index(drop=True)
    y = lambda i: f"{a.要多少交易日[i]:,.0f} 到 {a.不指望回吐要多少交易日[i]:,.0f} 个交易日（约 {a.合多少年[i]:.1f} 到 {a.不指望回吐要多少交易日[i] / 252:.1f} 年）"
    p = lambda i, k: f"{a[f'{k}天时的把握'][i]:.0%}"
    (PHASE3 / "Raw_Results/forward_power.md").write_text(f"""# 要看多久才算数

按第二阶段报价估算的成本，单边 5%、八成把握：

- **A2 比 B+ 好**：历史上年优势约 {a['假定年优势（日均×252）'][0]:.2%}，日差波动年化 {a['日差波动（年化）'][0]:.2%}。真有这么大，也要 {y(0)}；只剩一半，要 {y(1)}。
- **B+ 自己不是白忙（夏普大于 0）**：要 {y(2)}；优势只剩一半，要 {y(3)}。
- 所以 20、60、126、252、504 天这几个检查点，都分不出 A2 和 B+ 谁好。跑满 252 天只有 {p(0, 252)} 的把握，504 天也只有 {p(0, 504)}（优势打五折时是 {p(1, 252)} 和 {p(1, 504)}）。
- 同样 252 天，确认 B+ 夏普大于 0 的把握是 {p(2, 252)}，504 天是 {p(2, 504)}（打五折是 {p(3, 252)} 和 {p(3, 504)}）。

自相关修正后，A2 差值的有效样本是天数的 {a.有效样本比例[0]:.0%}，B+ 超额收益是 {a.有效样本比例[2]:.0%}。高于 100% 是因为历史上日差略有回吐（今天多的，后几天常还回去一点）。上面每个区间，前一个数算上了回吐，后一个没算；以后未必还回吐，宜按后一个数打算。检查点的把握是算上回吐的，偏乐观。

A2 是从 92 个实验里挑出来的，历史优势多半偏高，打五折那行更值得信。前向期间 A2 落后几个月很正常，不能据此说它失效；领先几个月也不能说它更好。
""")
    print(t.T.to_string())


if __name__ == "__main__":
    main()
