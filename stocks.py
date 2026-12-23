"""美股因子：只买不卖空，市值最大的五分之一公司，市值加权。数据是 Ken French 数据库（CRSP，含退市公司）。
只用 1963–2004 年挑规则，2005 年以后封存。
python stocks.py           挑选期
python stocks.py --final   打开封存期，只应该看一次"""
import sys

import numpy as np
import pandas as pd

import fx

START, SEALED = "1963-07", "2005-01"
SPREAD = 0.0010  # 每买卖 100% 的成本


def table(name):
    """文件里第一张表：市值加权月收益。"""
    rows = (fx.CACHE / "french" / f"{name}.csv").read_text(errors="ignore").splitlines()
    i = next(k for k, v in enumerate(rows) if v.startswith("192") or v.startswith("196") and v[6:7] == ",")
    j = next(k for k in range(i, len(rows)) if not rows[k][:6].strip().isdigit() or rows[k][6:7] != ",")
    d = pd.DataFrame([v.split(",") for v in rows[i:j]], columns=["月"] + [c.strip() for c in rows[i - 1].split(",")[1:]])
    d.index = pd.PeriodIndex(d.pop("月").str.strip(), freq="M")
    return d.astype(float).where(lambda x: x > -99) / 100


def load():
    f = table("F-F_Research_Data_Factors")
    r = pd.DataFrame({"大盘": f["Mkt-RF"] + f.RF})
    for name, file, last in (("动量", "25_Portfolios_ME_Prior_12_2", "BIG HiPRIOR"), ("便宜", "25_Portfolios_5x5", "BIG HiBM"), ("赚钱能力", "25_Portfolios_ME_OP_5x5", "BIG HiOP"),
                             ("低波动", "25_Portfolios_ME_VAR_5x5", "BIG LoVAR"), ("少扩张", "25_Portfolios_ME_INV_5x5", "BIG LoINV")):
        r[name] = table(file)[last]
    return r[START:], f.RF[START:], table("49_Industry_Portfolios")


# 一年换手（买加卖，100% 是 1）：动量每月换，其余每年 6 月换
TURN = {"大盘": 0.1, "动量": 6.0, "便宜": 1.0, "赚钱能力": 0.8, "低波动": 1.5, "少扩张": 1.5}


def industries(x, top=5):
    """49 个行业里过去 12 个月（跳过最近一个月）涨得最多的 5 个，等权，每月换。"""
    past = (1 + x).rolling(11).apply(np.prod, raw=True).shift(1)
    w = (past.rank(axis=1, ascending=False) <= top).astype(float)
    w = w.div(w.sum(axis=1), axis=0).shift(1)
    return (w * x).sum(axis=1) - w.diff().abs().sum(axis=1) * SPREAD


def strategies():
    r, rf, ind = load()
    net = r - pd.Series(TURN) * SPREAD / 12
    s = {k: net[k] for k in net}
    s["行业动量"] = industries(ind)[START:]
    s["五因子平分"] = net.drop(columns="大盘").mean(axis=1)
    s["动量+便宜+赚钱"] = net[["动量", "便宜", "赚钱能力"]].mean(axis=1)
    s["行业动量+五因子"] = (s["行业动量"] + s["五因子平分"]) / 2
    level = (1 + r.大盘).cumprod()
    calm = (level > level.rolling(10).mean()).shift(1, fill_value=True)  # 上月底大盘在 10 个月均线上才持有，否则放短债
    s |= {k + "（避险）": s[k].where(calm, rf) - calm.astype(int).diff().abs().fillna(0) * SPREAD for k in ("大盘", "动量", "行业动量", "五因子平分", "行业动量+五因子")}
    return pd.DataFrame(s), rf


def stats(x, rf, market):
    over, level = x - rf, (1 + x).cumprod()
    alpha = x - market
    return {"年化": level.iloc[-1] ** (12 / len(x)) - 1, "夏普": over.mean() / over.std() * 12 ** 0.5, "最大回撤": (level / level.cummax() - 1).min(),
            "最差一年": ((1 + x).groupby(x.index.year).prod() - 1).min(), "比大盘多赚的t": alpha.mean() / alpha.std() * len(x) ** 0.5 if alpha.std() else 0}


def show(s, rf, a, b):
    print(f"\n{a} 到 {b}")
    print(pd.DataFrame({k: stats(s[k][a:b], rf[a:b], s.大盘[a:b]) for k in s}).T.round(3).to_string())


if __name__ == "__main__":
    s, rf = strategies()
    for a, b in ((START, "1984-12"), ("1985-01", "2004-12"), (START, "2004-12")):
        show(s, rf, a, b)
    if "--final" in sys.argv:
        for a, b in ((SEALED, "2015-12"), ("2016-01", "2026-10"), (SEALED, "2026-10")):
            show(s, rf, a, b)
