"""第 2、10 项补充：订单终态汇总、借券费敏感性、三种“管敞口”的办法放在一起比。约 30 秒。"""
import numpy as np
import pandas as pd

import boot
from boot import E, OUT, save
from r_main import RUN


def states():
    L = pd.read_parquet(OUT / "main_orders.parquet")
    f = pd.read_csv(OUT / "fallback_34.csv")
    rows = []
    for (v, s), g in L.groupby(["版本", "代码"]):
        n = g.状态.value_counts()
        x = f[(f.版本 == v) & (f.代码 == s)]
        rows.append({"版本": v, "代码": s, "单数": len(g), "全部成交": n.get("全部成交", 0), "部分成交": n.get("部分成交", 0), "收盘没成交作废": n.get("收盘没成交作废", 0), "次日补平": n.get("次日补平", 0), "仍不知道结果": 0, "原版假成交里：当时有报价": int((x.归类 == "有报价").sum()), "原版假成交里：当时没报价": int((x.归类 == "没有报价").sum()), "历史拒单": "没有数据，待验证", "历史撤单": "没有数据，待验证"})
    return save(pd.DataFrame(rows), "order_states")


def borrow():
    rows = []
    for v in ("B+", "A2"):
        for n, o in {"借券年费 0（主口径）": {}, "借券年费 10%": dict(borrow=.10), "15:59 平不掉、全留过夜，借券年费 0": dict(delay=1), "15:59 平不掉、全留过夜，借券年费 10%": dict(delay=1, borrow=.10), "同上，借券年费 50%": dict(delay=1, borrow=.50)}.items():
            T = E.run(["QQQ"], bp=E.measured(), **RUN[v] | o)[0]
            q = E.stats(T.r, T)
            rows.append({"版本": v, "情形": n, **{k: q[k] for k in ("年化", "回撤", "夏普")}, "日内仓过夜的天数": int((T.收盘残留日内倍 > 0).sum()), "借券费合计（占净值）": (T.借券费 / T.nav.shift().fillna(1e4)).sum()})
    return save(pd.DataFrame(rows), "borrow_sensitivity")


def caps():
    """原规则、截仓到 1.9、每次压回 1.9、拒单到 1.95（安全版推荐配置，数字来自第三阶段原回放）。"""
    rows = []
    for v in ("B+", "A2"):
        for n, o in {"原规则：下单时按 1.9 算仓位，涨出去不管": {}, "只截仓：下单前按当时净值把超出 1.9 的部分裁掉，单照下": dict(strict=True), "第三阶段的 R1：截仓，再加每 5 分钟看一次、超 1.9 就减": dict(strict=True, trim=True)}.items():
            T = E.run(["QQQ"], bp=E.measured(), **RUN[v] | o)[0]
            q = E.stats(T.r, T)
            rows.append({"版本": v, "办法": n, **{k: q[k] for k in ("年化", "回撤", "夏普")}, "最高等效倍": T.最大等效倍.max(), "超1.9的天数": int((T["超1.9分钟"] > 0).sum()), "超1.9的分钟": int(T["超1.9分钟"].sum())})
    old = pd.read_csv(boot.RAW3 / "risk_limits_replay.csv")
    for v in ("B+", "A2"):
        x = old[old.astype(str).apply(lambda r: v in r.values and any("1.95" in str(c) for c in r.values), axis=1)]
        for r in x.head(1).to_dict("records"):
            rows.append({"版本": v, "办法": "拒单：超 1.95 的那张开仓单整张不下（安全版推荐配置，没启用；第二阶段引擎和成本）", "年化": r.get("年化%", np.nan) / 100, "回撤": r.get("回撤%", np.nan) / 100, "夏普": r.get("夏普"), "最高等效倍": r.get("最高等效敞口"), "超1.9的天数": r.get("超1.9倍天数")})
    return save(pd.DataFrame(rows), "cap_methods")


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(states().to_string()); print(borrow().round(5).to_string()); print(caps().round(4).to_string())
