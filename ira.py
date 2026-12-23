"""同一套规则放进免税的罗斯退休账户：不能借钱、不能做空，改用三倍做多／做空基金（TQQQ、SQQQ）顶替，三倍基金合计不超过本金。
python ira.py"""
import numpy as np
import pandas as pd

import combo
import health
from calm import pain
from honest import book, votes
from options import series

FEE, SPREAD = .0084, .005  # 基金管理费；基金内部借钱比国债贵多少（估）

if __name__ == "__main__":
    z = combo.legs(1)
    fair = pd.read_pickle("cache/us/luck.pkl")["QQQ"][[0, 5, 10, 15, 20, 25]].mean(axis=1).reindex(z.index).fillna(0)
    sd = series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index)
    size, pos = (.02 / sd).clip(upper=2).fillna(0), votes()[0].shift().reindex(z.index).fillna(0)
    now = book(z, fair, pos, size, 1.5)
    rows = {"普通账户，税前": now}
    for cap in (1.9, 2.5, 3):
        w = pos * 1.5
        k = np.minimum(1, (cap - w).clip(lower=0) / size.replace(0, np.nan)).fillna(0)
        rows[f"罗斯账户，合计最多 {cap} 倍"] = fair * k + w * (z.纳指 + z.现金) - 2 / 3 * w * (z.现金 + SPREAD / 252) - w / 3 * FEE / 252 - w.diff().abs().fillna(0) * 1e-4
    out = {}
    for n, x in rows.items():
        y = (1 + x).prod() ** (252 / len(x)) - 1
        out[n] = {"到手年化": y, "前段": (1 + x[:"2021"]).prod() ** (252 / len(x[:"2021"])) - 1, "后段": (1 + x["2022":]).prod() ** (252 / len(x["2022":])) - 1} | pain(x)
    out["普通账户，扣税后"] = {"到手年化": health.after_tax(now, .2975)}
    print(pd.DataFrame(out).T.round(3).to_string())
    for n, v in out.items():
        print(n, "1 万美元 10 年后", round(1e4 * (1 + v["到手年化"]) ** 10), "收益打对折", round(1e4 * (1 + v["到手年化"] / 2) ** 10))
