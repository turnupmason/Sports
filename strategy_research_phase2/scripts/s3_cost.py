"""阶段三：逐笔分组（15 个维度）、无效交易识别、效率前沿。分组只做归因；哪些维度下单前就知道，表里标明。"""
import numpy as np
import pandas as pd

import ev
import trades
from ev import RAW

desk = ev.Desk()
T, L = desk.run(log=True)
t = trades.intraday(desk, T)
qs = ev.US / "phase2_quotes.csv"
q5 = lambda x: pd.qcut(x.rank(method="first"), 5, labels=[f"第{i}档（{'最小' if i == 1 else '最大' if i == 5 else ''}）" if i in (1, 5) else f"第{i}档" for i in range(1, 6)])
hhmm = lambda m: f"{int(570 + m) // 60}:{int(570 + m) % 60:02d}"
at = t.判断分钟 + 1
G = {
    "交易时间": (pd.cut(t.判断分钟, [0, 59, 89, 119, 179, 239, 299, 359, 400], right=False, labels=["9:59–10:28", "10:29–10:58", "10:59–11:28", "11:29–12:28", "12:29–13:28", "13:29–14:28", "14:29–15:28", "15:29 以后"]), True),
    "持仓时长": (pd.cut(t.持有分钟, [0, 30, 60, 120, 240, 400], labels=["30 分钟", "60 分钟", "1–2 小时", "2–4 小时", "4 小时以上"]), False),
    "方向": (t.方向.map({1: "做多", -1: "做空"}), True), "信号强度（突破幅度÷日波动）": (q5(t["突破幅度÷日波动"]), True), "突破幅度（bp）": (q5(t.突破幅度bp), True), "离均价线（bp）": (q5(t.离均价线bp), True),
    "当天这份已反手次数": (t.已反手.clip(upper=2).map({0: "0", 1: "1", 2: "2 次以上"}), True), "过去 14 天波动": (q5(t.过去14天日波动), True), "那一分钟成交量（QQQ 股）": (q5(t.QQQ那一分钟成交股数), True), "相对成交量": (q5(t.相对成交量), True),
    "市场趋势（50 日线）": (t.顺50日线.map({1: "顺着", 0: "逆着"}), True), "这份上一笔结果": (np.where(t.这份上一笔净利.isna(), "当天第一笔", np.where(t.这份上一笔净利 > 0, "上一笔赚", "上一笔亏")), True),
    "这份当天第几笔": (t.这份当天第几笔.clip(upper=4).map({0: "第1笔", 1: "第2笔", 2: "第3笔", 3: "第4笔", 4: "第5笔以上"}), True), "订单金额": (q5(t.金额 / t.净值), True), "已穿越均价线次数": (pd.cut(t.已穿越均价线, [-1, 3, 7, 11, 19, 999], labels=["0–3", "4–7", "8–11", "12–19", "20 次以上"]), True),
    "趋势效率": (q5(t.趋势效率), True), "昨天 VIX": (q5(t.昨天VIX), True), "开法": (t.开法, True), "全天穿越次数": (q5(t.事后_全天穿越次数), False), "全天波动÷日波动": (q5(t["事后_全天波动÷日波动"]), False),
    "年份": (t.日期.dt.year.astype(str), True)}
half = t.日期 < "2021-01-01"


def one(x):
    w, l = x.净利占净值[x.净利占净值 > 0], x.净利占净值[x.净利占净值 <= 0]
    g, k, m = x.毛利占净值, x.成本占净值, x.金额 / x.净值
    h = x.日期 < "2021-01-01"
    b = lambda z: z.净利占净值.sum() / (z.金额 / z.净值).sum() * 1e4 if len(z) else np.nan
    d = x.groupby("日期").净利占净值.sum()
    return pd.Series({"笔数": len(x), "毛利润%": g.sum() * 100, "成本%": k.sum() * 100, "净利润%": x.净利占净值.sum() * 100, "胜率": len(w) / len(x), "盈亏比": w.mean() / -l.mean(), "每笔期望bp（占净值）": x.净利占净值.mean() * 1e4, "每笔毛利bp（占成交金额）": g.sum() / m.sum() * 1e4,
                      "单位换手净收益bp": x.净利占净值.sum() / (2 * m.sum()) * 1e4, "利润贡献%": w.sum() * 100, "亏损贡献%": l.sum() * 100, "前半段每笔净bp": b(x[h]), "后半段每笔净bp": b(x[~h]), "按天 t": d.mean() / d.std() * len(d) ** .5})


out = pd.concat({k: t.groupby(np.asarray(v), observed=True).apply(one, include_groups=False).assign(下单前就知道="是" if live else "否，只归因") for k, (v, live) in G.items()})
out.index.names = ["维度", "组"]
sig = out[out.下单前就知道 == "是"].drop("年份", level=0)
out["两段都亏"] = (out.前半段每笔净bp < 0) & (out.后半段每笔净bp < 0)
out.to_csv(RAW / "s3_groups.csv", encoding="utf-8-sig")
print(out.round(2).drop(columns=["利润贡献%", "亏损贡献%"]).to_string())
bad = out[(out.下单前就知道 == "是") & out.两段都亏 & (out["按天 t"] < -2)]
print("\n下单前能认出、两段都亏、按天 t<-2 的组：", list(bad.index))
spec = {"毛利为正、扣成本后亏": t[(t.毛利 > 0) & (t.净利 <= 0)], "反手单": t[t.开法 == "反手"], "只拿 30 分钟就平（开完很快反向）": t[t.持有分钟 <= 30], "突破幅度最小的 1/5": t[np.asarray(G["突破幅度（bp）"][0]) == "第1档（最小）"], "15:29 以后开的": t[t.判断分钟 >= 359], "突破幅度小于来回成本（TQQQ 口径 2.3bp÷3）": t[t.突破幅度bp < 2.3 / 3]}
spec = pd.DataFrame({k: one(v) for k, v in spec.items()}).T
spec.to_csv(RAW / "s3_waste.csv", encoding="utf-8-sig")
print(spec.round(2).to_string())
o = L.assign(金额=L.股数.abs() * L.价)
print("\n订单金额分布（TQQQ）：", o[o.代码 == "TQQQ"].金额.describe().round(0).to_dict(), "每天单数", round(len(o[o.代码 == "TQQQ"]) / T.日内成交额.gt(0).sum(), 2))
g = o.groupby("代码")[["滑点", "规费", "金额"]].sum()
print(g.round(0).to_string())
print("逐笔合计 vs 引擎日内毛利（算术年%）：", round(t.毛利占净值.sum() / len(T) * 252 * 100, 2), round((T.日内毛利 / T.nav.shift().fillna(1e4)).mean() * 252 * 100, 2))

# 效率前沿：所有登记过的省换手方案，按省的比例排
e = pd.concat([pd.read_csv(RAW / f"exp_{k}.csv", index_col=0) for k in (3, 4)])
b = e.iloc[0]
e = e[e.index != "对照"]
k = pd.DataFrame({"设置": e.设置, "换手减少": 1 - e.换手 / b.换手, "毛收益保留": (e.年化 + e.成本年) / (b.年化 + b.成本年), "净年化变化": e.年化 - b.年化, "夏普变化": e.夏普 - b.夏普, "回撤变化": e.回撤 - b.回撤, "2022年变化": e["2022年"] - b["2022年"], "成本翻倍年化变化": e.成本翻倍年化 - b.成本翻倍年化})
k = k[k.换手减少 > .02].sort_values("换手减少")
k["档"] = pd.cut(k.换手减少, [0, .15, .25, .35, .45, .7], labels=["约 10%", "约 20%", "约 30%", "约 40%", "约 50%"])
k["这一档夏普最好"] = k.夏普变化 == k.groupby("档", observed=True).夏普变化.transform("max")
k.to_csv(RAW / "s3_frontier.csv", encoding="utf-8-sig")
print(k.round(3).to_string())
