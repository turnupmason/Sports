"""看过第一轮结果以后才加的探索（H 组，登记表里写明）：QQQ 照跑 A2，另外一直拿一点黄金、长债、美元指数或标普。不算正式证据。
拿的那份：每天 15:51 看，差到一成以上才调；和 A2 共用一本账、一个 1.9 倍上限。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa
from c6_portfolio import START, boot_sharpe  # noqa

days = M.cal()[0]
rules = M.signals("QQQ")["rules"].mean(1)
none = np.zeros_like(M.way(M.signals("QQQ")["base"]))
f = M.riskfree()


def go(hold, q=1.0, **o):
    """hold：{代码: 占净值几成}；q：QQQ 那套的大小。"""
    ss = ["QQQ"] + list(hold)
    w = [rules] + [np.full(len(days), v / 1.5) for v in hold.values()]
    ways = [M.way(M.signals("QQQ")["base"])] + [none] * len(hold)
    return E.run(ss, legs=E.FIRST, f=[q] + [1.0] * len(hold), w=w, ways=ways, thr=.4, bp=E.measured(), **({"gcap": 1.9} if hold else {}) | o)[0]


if __name__ == "__main__":
    base = go({})
    rows, out = [], {}
    SET = {"只跑 A2": {}} | {f"A2＋拿 {int(x * 100)}% {s}": {s: x} for s in ("GLD", "TLT", "IEF", "UUP", "SPY") for x in (.15, .2, .3)} | {"A2＋拿 15% GLD＋15% TLT": {"GLD": .15, "TLT": .15}, "A2＋拿 20% GLD＋20% IEF": {"GLD": .2, "IEF": .2}}
    todo = [(k, h, 1.0) for k, h in SET.items()] + [("A2 缩到 7 成＋拿 30% GLD", {"GLD": .3}, .7), ("A2 缩到 7 成", {}, .7), ("A2 缩到 7 成＋拿 15% GLD＋15% IEF", {"GLD": .15, "IEF": .15}, .7)]
    x0 = (base.r - f.reindex(base.index)).to_numpy()
    for k, h, q in todo:
        T = go(h, q)
        s = E.stats(T.r, T)
        r = T.r
        d, p, lo, hi = boot_sharpe((r - f.reindex(r.index)).to_numpy(), x0) if k != "只跑 A2" else (0, np.nan, np.nan, np.nan)
        yr = lambda a, b=None: E.stats(r[a:b or a])["夏普"]
        rows.append({"编号": f"H{len(rows):02d}", "做法": k, **{c: s[c] for c in ("年化", "回撤", "夏普", "卡玛", "波动", "换手", "最大等效倍")}, "2018年": (1 + r["2018"]).prod() - 1, "2022年": (1 + r["2022"]).prod() - 1, "夏普16-20": yr("2016", "2020"), "夏普21-23": yr("2021", "2023"), "夏普24-26": yr("2024", "2026"), "夏普差": d, "p（没修正）": p, "差低": lo, "差高": hi})
        out[k] = r
    t = pd.DataFrame(rows)
    t.to_csv(RAW / "c13_hold.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(out).to_parquet(RAW / "c13_daily.parquet")
    print(t.round(3).to_string())
