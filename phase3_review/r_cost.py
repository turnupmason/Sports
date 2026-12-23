"""第 3、4 项：同一批真实下单时刻，两列报价、三种权重、三段拆开，按交易日整块重抽。约 40 秒。
比较基准＝引擎用的“那一分钟第一笔成交价”。成本＝半价差＋价格移动；冲击（自己的单把价格推动多少）报价里看不出来，只能看单子占对手盘多大。
实测盘口、模拟盘成交、实盘成交是三回事：这里全是“实测盘口”。模拟盘成交只有 2026-12-23 的 8 单，实盘成交 0 单。"""
import numpy as np
import pandas as pd

import boot
from boot import E, M, OUT, save
from quotes_r import FILE

days = M.cal()[0]
Q = pd.read_csv(FILE).drop_duplicates("键", keep="last")
Q["日期"] = pd.to_datetime(Q.日期)
LOT = np.where(Q.日期 >= "2025-11-03", 1, 100)  # 2025-11-03 起报价量按股计，以前按手
for c in ("看得到", "到达后"):
    Q[f"{c}_买股"], Q[f"{c}_卖股"] = Q[f"{c}_买量"] * LOT, Q[f"{c}_卖量"] * LOT
PAIR = [("B+", "TQQQ"), ("A2", "TQQQ"), ("A2用QQQ", "QQQ")]
KIND = ("开仓、加仓、反手", "减仓、平仓（15:59 以前）", "15:59 强平")
rng = np.random.default_rng(boot.SEED)


def orders():
    """主口径真成交的日内单，加上占前一日净值几成。"""
    L = pd.read_parquet(OUT / "main_orders.parquet")
    nav = pd.read_parquet(OUT / "main_daily.parquet")
    L = L[(L.腿 == 0) & (L.状态 != "收盘没成交作废") & L.版本.isin([p[0] for p in PAIR])].copy()
    led = pd.read_parquet(OUT / "main_ledger.parquet")
    pre = {v: g.nav.shift().fillna(1e4) for v, g in led.groupby("版本")}
    L["净值"] = np.concatenate([pre[v].reindex(g.日期).to_numpy() for v, g in L.groupby("版本", sort=False)])
    L["金额"] = L.股数.abs() * L.价
    L["占净值"] = L.金额 / L.净值
    cut = (L.目标.abs() < L.原仓.abs()) & (L.原仓 * L.目标 >= 0)
    L["类"] = np.where(L.成交分钟 == 389, KIND[2], np.where(cut, KIND[1], KIND[0]))
    return L, nav


def boots(num, den, n=10000):
    """按交易日整块重抽的比率：num、den 是每天的和（可多列）。→ 95% 低、高"""
    k = len(den)
    w = np.stack([np.bincount(i, minlength=k) for i in rng.integers(0, k, (n, k))]).astype(np.float32)
    z = (w @ num) / (w @ den)
    return np.quantile(z, [.025, .975], 0)


def main():
    L, nav = orders()
    rows, det, years = [], [], len(nav) / 252
    for v, s in PAIR:
        x = L[(L.版本 == v) & (L.代码 == s)]
        z = x.merge(Q[Q.代码 == s], left_on=["日期", "成交分钟"], right_on=["日期", "分钟"], how="left", suffixes=("", "_q"))
        g = np.sign(z.股数)
        for c in ("看得到", "到达后"):
            b, a = z[f"{c}_买一"], z[f"{c}_卖一"]
            z[f"{c}·半价差"] = (a - b) / (a + b) * 1e4
            z[f"{c}·移动"] = g * ((a + b) / 2 / z.价 - 1) * 1e4
            z[f"{c}·成本"] = z[f"{c}·半价差"] + z[f"{c}·移动"]
            z[f"{c}·对手量"] = np.where(g > 0, z[f"{c}_卖股"], z[f"{c}_买股"])
        z["在样本里"] = z.键.notna()
        det.append(z[["版本", "代码", "日期", "判断分钟", "成交分钟", "类", "股数", "价", "金额", "占净值", "在样本里", "目标时刻", "时区"] + [f"{c}{k}" for c in ("看得到", "到达后") for k in ("_时刻", "·半价差", "·移动", "·成本", "·对手量")] + ["看得到_已过秒", "到达后_等了秒"]])
        for kind in (*KIND, "全部日内单"):
            y0 = z if kind == "全部日内单" else z[z.类 == kind]
            turn = y0.占净值.sum() / years  # 这一类一年成交额是净值的几倍：用全部单子算，不只样本
            for c in ("看得到", "到达后"):
                y = y0[y0.在样本里 & y0[f"{c}·成本"].notna()]
                # “全部”里 15:59 全取、盘中只抽了一部分：按各类实际单数还原权重
                k = (y0.groupby("类").size() / y.groupby("类").size()).reindex(y.类).to_numpy() if kind == "全部日内单" else np.ones(len(y))
                for wn, w in (("按笔", np.ones(len(y))), ("按成交美元", y.金额.to_numpy()), ("按占前一日净值", y.占净值.to_numpy())):
                    w = w * k
                    P = y[[f"{c}·成本", f"{c}·半价差", f"{c}·移动"]].to_numpy()
                    d = pd.DataFrame(np.c_[P * w[:, None], w], y.日期).groupby(level=0).sum().to_numpy()
                    m = d[:, :3].sum(0) / d[:, 3].sum()
                    lo, hi = boots(d[:, :3], d[:, 3:])
                    r = {"版本": v, "代码": s, "类": kind, "报价列": c, "权重": wn, "总单数": len(y0), "有报价的单数": len(y), "天数": len(d), "成本bp": m[0], "低95": lo[0], "高95": hi[0], "半价差bp": m[1], "价格移动bp": m[2], "移动低95": lo[2], "移动高95": hi[2]}
                    if wn == "按占前一日净值":
                        r |= {"一年成交额是净值几倍": turn, "一年成本（占净值）": m[0] * turn / 1e4, "一年成本低95": lo[0] * turn / 1e4, "一年成本高95": hi[0] * turn / 1e4, "其中半价差": m[1] * turn / 1e4, "其中价格移动": m[2] * turn / 1e4, "单子比对手盘大的比例": (y.股数.abs() > y[f"{c}·对手量"]).mean(), "单子占对手盘中位": (y.股数.abs() / y[f"{c}·对手量"]).median()}
                    rows.append(r)
    t = save(pd.DataFrame(rows), "cost_weights")
    pd.concat(det).round(4).to_parquet(OUT / "cost_orders.parquet")
    # 报价质量：缺失、年龄、等了多久
    ql = []
    for (s, k), y in Q.assign(段=np.where(Q.分钟 == 389, "15:59", np.where(Q.分钟 == 381, "15:51", "盘中"))).groupby(["代码", "段"]):
        ql.append({"代码": s, "段": k, "时刻数": len(y), "看得到的缺失率": y.看得到_买一.isna().mean(), "看得到的报价年龄中位（秒）": y.看得到_已过秒.median(), "年龄P95": y.看得到_已过秒.quantile(.95), "年龄P99": y.看得到_已过秒.quantile(.99), "年龄超2秒": (y.看得到_已过秒 > 2).mean(), "到达后的缺失率": y.到达后_买一.isna().mean(), "到达后等了中位（秒）": y.到达后_等了秒.median(), "等了P95": y.到达后_等了秒.quantile(.95), "等超5秒": (y.到达后_等了秒 > 5).mean()})
    ql = save(pd.DataFrame(ql), "quote_quality")
    return t, ql


def restate():
    """早先的报价按后来的标准重算：同一批单子，旧取法（下单后 5 秒）和新两列放一起，再按年份分。"""
    o = pd.read_parquet(boot.RAW3 / "p2_orders.parquet").replace({"版本": {"A2-QQQ": "A2用QQQ"}})
    n = pd.read_parquet(OUT / "cost_orders.parquet")
    z = n.merge(o, on=["版本", "代码", "日期", "成交分钟"], suffixes=("", "_旧")).dropna(subset=["看得到·成本", "到达后·成本", "成本"])
    z["段"] = np.where(z.成交分钟 == 389, "15:59", "盘中")
    y = z.日期.dt.year
    z["年份"] = np.select([y <= 2018, y <= 2021, y <= 2024], ["2016–2018", "2019–2021", "2022–2024"], "2025–2026")
    f = lambda g, w: pd.Series({"单数": len(g), **{f"{a}（{b}）": np.average(g[c], weights=x) for a, c in (("旧：下单后5秒", "成本"), ("新：目标时刻看得到的", "看得到·成本"), ("新：到达后第一个", "到达后·成本")) for b, x in (("按笔", None), ("按成交美元", g.金额), ("按占净值", g.占净值))}})
    a = z.groupby(["版本", "代码", "段"]).apply(f, 0, include_groups=False).reset_index().assign(年份="全部")
    b = z.groupby(["版本", "代码", "段", "年份"]).apply(f, 0, include_groups=False).reset_index()
    return save(pd.concat([a, b]), "cost_restated")


def sens(t):
    """主检验保留原成本。敏感性：各版本用自己的样本；去掉有利漂移；两列报价各一套。"""
    g = t.set_index(["版本", "类", "报价列", "权重"])
    base, S = E.measured(), {}
    from r_main import RUN
    rows, D = [], {}
    for v, s in PAIR:
        S = {"原成本（主检验，cost_model.json）": base[s]}
        for c in ("看得到", "到达后"):
            f = lambda k, col: g.loc[(v, k, c, "按占前一日净值"), col]
            y = t[(t.版本 == v) & (t.报价列 == c) & (t.权重 == "按占前一日净值") & t.类.isin(KIND[:2])]
            day = lambda col: np.average(y[col], weights=y.一年成交额是净值几倍)
            own = day("成本bp"), f(KIND[2], "成本bp")
            nod = np.average(y.半价差bp + y.价格移动bp.clip(lower=0), weights=y.一年成交额是净值几倍), f(KIND[2], "半价差bp") + max(f(KIND[2], "价格移动bp"), 0)  # 每一类的有利漂移都不算
            hi = max(np.average(y.高95, weights=y.一年成交额是净值几倍), 0), f(KIND[2], "高95")
            for n, (a, b) in ((f"自己的样本·{c}", own), (f"自己的样本、不算有利漂移·{c}", nod), (f"自己的样本、取95%高端·{c}", hi)):
                S[n] = (max(a, 0), max(a, 0), max(b, 0))
        for n, b in S.items():
            T = E.run(["QQQ"], bp=base | {s: b}, **RUN[v])[0]
            q = E.stats(T.r, T)
            D[f"{v}|{n}"] = T.r
            rows.append({"版本": v, "代码": s, "成本口径": n, "盘中bp": b[0], "15:59bp": b[2], **{k: q[k] for k in ("年化", "回撤", "夏普")}})
    pd.DataFrame(D).to_parquet(OUT / "cost_daily.parquet")
    r = pd.DataFrame(rows)
    r["比主检验少赚"] = r.groupby("版本").年化.transform(lambda x: x - x.iloc[0])
    return save(r, "cost_sensitivity")


if __name__ == "__main__":
    t, ql = main()
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
    print(ql.round(3).to_string())
    print(t[t.报价列 == "看得到"][["版本", "类", "权重", "总单数", "有报价的单数", "成本bp", "低95", "高95", "半价差bp", "价格移动bp"]].round(3).to_string())
    print(t[t.权重 == "按占前一日净值"].drop(columns=["权重", "代码"]).round(4).to_string())
    print(restate().round(3).to_string())
    print(sens(t).round(4).to_string())
