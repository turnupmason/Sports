"""阶段七：同一套信号换执行工具，等效敞口相同。先 2×2（A2 逻辑 × 成交品种），再看其他杠杆 ETF、反向 ETF。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import RAW  # noqa
from c6_portfolio import boot_sharpe  # noqa

bp = E.measured()
Q1, T3 = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}, E.FIRST
f = M.riskfree()
rows, R = [], {}
for a, thr in (("六份", 0.0), ("A2", .4)):
    for t, legs in (("QQQ", Q1), ("TQQQ", T3)):
        for b in (False, True):
            for c, k in (("实测", bp), ("零成本", 0.0), ("1bp", 1.0)):
                T, p = E.run(["QQQ"], legs=legs, thr=thr, bills=b, bp=k, fee=0.0 if c == "零成本" else None)
                q = E.stats(T.r, T)
                R[a, t, b, c] = T.r
                rows.append({"逻辑": a, "日内成交": t, "短债": "有" if b else "无", "成本": c, **{x: q[x] for x in ("年化", "回撤", "夏普", "卡玛", "换手", "日内换手", "成本年")}, "2022年": (1 + T.r["2022"]).prod() - 1, "最高保证金倍": T.最大保证金倍.max()})
t = pd.DataFrame(rows)
t.to_csv(RAW / "c8_2x2.csv", index=False, encoding="utf-8-sig")
# 拆开：A2 的作用、换品种的作用、短债的作用、两者一起的额外作用
x = t[t.成本 == "实测"].set_index(["逻辑", "日内成交", "短债"])
for c in ("年化", "夏普"):
    v = x[c]
    print(c, "A2 作用（配QQQ/配TQQQ）", round(v["A2", "QQQ", "有"] - v["六份", "QQQ", "有"], 4), round(v["A2", "TQQQ", "有"] - v["六份", "TQQQ", "有"], 4), "换TQQQ（六份/A2）", round(v["六份", "TQQQ", "有"] - v["六份", "QQQ", "有"], 4), round(v["A2", "TQQQ", "有"] - v["A2", "QQQ", "有"], 4), "短债（QQQ/TQQQ）", round(v["A2", "QQQ", "有"] - v["A2", "QQQ", "无"], 4), round(v["A2", "TQQQ", "有"] - v["A2", "TQQQ", "无"], 4))
ex = []
for i, a, b, w in (("X1", R["A2", "QQQ", True, "实测"], R["A2", "TQQQ", True, "实测"], "A2 配 QQQ 比 A2 配 TQQQ"), ("X2", R["六份", "TQQQ", True, "实测"], R["六份", "QQQ", True, "实测"], "B+（TQQQ）比 B（QQQ＋短债）")):
    g = f.reindex(a.index)
    d, p, lo, hi = boot_sharpe((a - g).to_numpy(), (b - g).to_numpy())
    h = a.index < "2021"
    s = lambda z: z.mean() / z.std() * 252 ** .5
    ex.append({"编号": i, "内容": w, "夏普差": d, "p": p, "差低": lo, "差高": hi, "夏普差16-20": s((a - g)[h]) - s((b - g)[h]), "夏普差21-26": s((a - g)[~h]) - s((b - g)[~h]), "年化差": E.stats(a)["年化"] - E.stats(b)["年化"]})
pd.DataFrame(ex).to_csv(RAW / "c8_exec_tests.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(ex).round(4).to_string())
print(t[t.成本 == "实测"].round(4).to_string())
# 其他工具：只看日内腿
MULT = {"TQQQ": 3, "QLD": 2, "UPRO": 3, "SSO": 2, "TNA": 3, "UWM": 2, "SOXL": 3, "USD": 2, "SQQQ": -3, "PSQ": -1}
days = M.cal()[0]
out, day = [], {f"{a}｜日内买卖 {b}｜{'有' if c else '无'}短债": r for (a, b, c, k), r in R.items() if k == "实测"}
for u, ss in M.UNI["leveraged"].items():
    st = M.start_of(u)
    for s in [u] + ss:
        m = MULT.get(s, 1)
        side = -1 if m < 0 else 0
        for c, k in (("实测", bp), ("零成本", 0.0)):
            if m > 0:
                T, p, L = E.run([u], legs={u: (s, u, float(m), 1.0 if m == 1 else m * 2 / 3)}, swing=False, bills=False, bp=k, start=st, fee=0.0 if k == 0.0 else None, log=True)
            else:  # 反向 ETF：做空信号改成买它
                w = [-M.way(np.minimum(M.signals(u)["base"], 0))]
                T, p, L = E.run([u], legs={u: (s, u, float(-m), 1.0 if m == -1 else -m * 2 / 3)}, ways=w, swing=False, bills=False, bp=k, start=st, fee=0.0 if k == 0.0 else None, log=True)
            q = E.stats(T.r, T)
            q["没成交的单"] = T.没成交的单.sum()
            day[f"{u} 日内信号｜买卖 {s}（{m} 倍）" + ("" if c == "实测" else "，零成本")] = T.r
            out.append({"信号": u, "成交": s, "倍数": m, "成本": c, "方向": "只做空" if m < 0 else "多空", **{x: q[x] for x in ("年化", "夏普", "回撤", "日内换手", "成本年", "没成交的单")}, "每边成本bp": bp[s][0], "15:59成本bp": bp[s][2]})
    T = E.run([u], side=-1, swing=False, bills=False, bp=bp, start=st)[0]
    out.append({"信号": u, "成交": u, "倍数": 1, "成本": "实测", "方向": "只做空", **{x: E.stats(T.r, T)[x] for x in ("年化", "夏普", "回撤", "日内换手", "成本年")}, "每边成本bp": bp[u][0]})
    if u == "QQQ":
        T = E.run([u], legs=T3, side=-1, swing=False, bills=False, bp=bp, start=st)[0]
        out.append({"信号": u, "成交": "TQQQ（借来卖空）", "倍数": 3, "成本": "实测", "方向": "只做空", **{x: E.stats(T.r, T)[x] for x in ("年化", "夏普", "回撤", "日内换手", "成本年")}, "每边成本bp": bp["TQQQ"][0]})
t = pd.DataFrame(out)
t.to_csv(RAW / "c8_tools.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(day).to_parquet(RAW / "c8_daily.parquet")
print(t.round(4).to_string())
# 跟踪：开盘到收盘、30 分钟涨跌对标的 ×倍数 的偏差
tr = []
for u, ss in M.UNI["leveraged"].items():
    a = E.px(u)["c"]
    k = np.asarray(days >= "2017-01-01") & ~M.cal()[1]
    for s in ss:
        b, m = E.px(s)["c"], MULT[s]
        d = (b[k, 389] / b[k, 0] - 1) - m * (a[k, 389] / a[k, 0] - 1)
        x, y = b[k][:, 30::30] / b[k][:, :-30:30] - 1, a[k][:, 30::30] / a[k][:, :-30:30] - 1
        e = (x - m * y).ravel()
        g = np.isfinite(d)
        yrs = (days[k] >= "2021-07-01")
        tr.append({"标的": u, "工具": s, "倍数": m, "日内（开到收）偏差标准差bp": np.nanstd(d) * 1e4, "偏差均值bp": np.nanmean(d) * 1e4, "偏差P99bp": np.nanquantile(np.abs(d[g]), .99) * 1e4, "30分钟偏差标准差bp": np.nanstd(e) * 1e4, "回归倍数": np.polyfit(y.ravel()[np.isfinite(e)], x.ravel()[np.isfinite(e)], 1)[0], "2021-07后偏差标准差bp": np.nanstd(d[yrs]) * 1e4,
                   "日收盘到收盘偏差标准差bp": np.std((E.hold(s) - m * E.hold(u))["2017-01-01":].iloc[1:]) * 1e4})
pd.DataFrame(tr).to_csv(RAW / "c8_track.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(tr).round(2).to_string())
