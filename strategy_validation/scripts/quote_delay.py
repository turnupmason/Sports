"""测试09 的真实报价部分：换仓时刻之后 1–60 秒，按当时买一卖一立刻成交，比回测价（那一分钟开盘价）贵多少。"""
import numpy as np
import pandas as pd

import engine as E

q = pd.read_csv(E.ROOT / "cache/us/audit_quotes.csv")
q = q[(q.买价 > 0) & (q.卖价 > q.买价) & (q.卖价 / q.买价 < 1.002)]
q["成本bp"] = q.方向 * (np.where(q.方向 > 0, q.卖价, q.买价) / q.回测价 - 1) * 1e4
q["半个价差bp"] = (q.卖价 - q.买价) / (q.卖价 + q.买价) * 1e4
g = q.groupby("秒")
t = pd.DataFrame({"样本": g.size(), "平均每边成本bp": g.成本bp.mean(), "标准误": g.成本bp.sem(), "中位": g.成本bp.median(), "P95": g.成本bp.quantile(.95), "半个价差bp": g.半个价差bp.median()})
c = pd.read_csv(E.RES / "transaction_cost/cost_grid.csv", index_col=0)
z = c[(c.版本 == "B") & (c.类型 == "成本倍数")]
t["照这个成本，B 年化约"] = np.interp(t.平均每边成本bp, z.值, z.年化)
E.save(t, "execution_failure", "quote_delay")
print(t.round(3).to_string())
