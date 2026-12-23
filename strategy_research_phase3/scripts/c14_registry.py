"""把结果填回登记表：每个登记过的编号都要有结果，缺一个就报错。另把看过结果后加的探索（H、V 组）标明登记时间后写在末尾。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import market as M  # noqa
from market import RAW  # noqa

csv = lambda f: pd.read_csv(RAW / f)
R = pd.read_csv(HERE / "Experiment_Registry_Phase3.csv")
R = R[~R.组.isin(["事后加"])].iloc[:, :9]
res = {}
put = lambda i, 结论, **k: res.__setitem__(i, {"结论": 结论, **k})
t = csv("c2_transfer.csv")
t = t[t.成本 == "主"].set_index(["标的", "版本"])
for (s, v), r in t.iterrows():
    b = t.loc[(s, "T01")]
    c = "对照" if v in ("T01", "T02") else "净收益为正，夏普高过长期持有" if r.年化 > 0 and r.夏普 > b.夏普 else "净收益为正，夏普不如长期持有" if r.年化 > 0 else "扣成本后亏钱"
    put(f"{v}-{s}", c, 年化=r.年化, 回撤=r.回撤, 夏普=r.夏普, 换手=r.换手, 估计=r.阿尔法, 估计是什么="对自己长期持有的年化阿尔法" if v != "T01" else "")
q = csv("c12_thresholds.csv")
for r in q[(q.标的 != "QQQ!") & (q.阈值 > 0)].itertuples():
    put(f"S{round(r.阈值 * 100)}-{r.标的}", "比六份好" if r.夏普差 > 0 else "比六份差", 年化=r.年化, 回撤=r.回撤, 夏普=r.夏普, 换手=r.换手, 估计=r.夏普差, 估计是什么="比六份夏普高多少")
p = csv("c6_portfolios.csv")
for r in p[p.口径 != "放到同样波动（敞口不超1.9）"].itertuples():
    if r.编号 not in ("P00", "P01"):
        put(r.编号 if r.逻辑 == "A2整套" else f"{r.编号}-{r.逻辑}", r.结论 if r.逻辑 == "A2整套" else "比同逻辑单跑 QQQ 好" if r.夏普差 > 0 else "不如同逻辑单跑 QQQ", 年化=r.年化, 回撤=r.回撤, 夏普=r.夏普, 换手=r.换手, 估计=r.夏普差, 估计是什么="比单跑 QQQ 夏普高多少", p=r.p, 修正后p=getattr(r, "_%d" % (p.columns.get_loc("组内Holm p") + 1)) if r.逻辑 == "A2整套" else np.nan)
al = pd.concat(csv(f"c6_alloc{i}.csv") for i in range(3))
for r in al[(al.分配 != "等风险（ERC）") | (al.调整 != "月")].itertuples():  # 这一格就是正式的 P02–P17，不重复登记
    put(f"{r.编号}-{r.分配}-{r.调整}", "比单跑 QQQ 好" if r.夏普差 > 0 else "不如单跑 QQQ", 年化=r.年化, 回撤=r.回撤, 夏普=r.夏普, 换手=r.换手, 估计=r.夏普差, 估计是什么="比单跑 QQQ 夏普高多少")
a = csv("c11_all_p.csv").set_index("编号")
v8 = csv("c8_2x2.csv").query("成本=='实测' and 短债=='有'").set_index(["逻辑", "日内成交"])
for i, k in (("X1", ("A2", "QQQ")), ("X2", ("六份", "TQQQ"))):
    put(i, "可靠改进" if a.组内Holm[i] < .05 and a.估计[i] > 0 else "没通过", 年化=v8.年化[k], 回撤=v8.回撤[k], 夏普=v8.夏普[k], 换手=v8.换手[k], 估计=a.估计[i], 估计是什么="夏普差", p=a.原始p[i], 修正后p=a.组内Holm[i])
tl = csv("c8_tools.csv").query("成本=='实测'").set_index(["信号", "成交", "方向"])
for (s, k, w), r in tl.iterrows():
    if s != k and "（" not in k:
        d = r.年化 - tl.年化[s, s, w]  # 反向 ETF 只和“只做空”的那一半比
        put(f"X-{s}-{k}", "比用普通 ETF 成交好" if d > 0 else "不如用普通 ETF 成交", 年化=r.年化, 回撤=r.回撤, 夏普=r.夏普, 换手=r.日内换手, 估计=d, 估计是什么="比普通 ETF 成交年化高多少")
for r in csv("p4_risk_versions.csv").to_dict("records"):
    ok = r["15:51后最高"] <= {"R2": 1.75, "R3": 1.5}.get(r["风控"][:2], 1.9) + .1 and r["夏普变化"] >= -.05
    for i in (f"{r['风控'].split()[0]}-{r['版本']}",):
        put(i, "对照" if r["风控"][:2] == "R0" else "符合推荐标准" if ok else "不符合推荐标准", 年化=r["年化"], 回撤=r["回撤"], 夏普=r["夏普"], 换手=r["换手"], 估计=r["历史最高等效倍"], 估计是什么="历史最高等效倍")
miss = [i for i in R.编号 if i not in res]
extra = [i for i in res if i not in set(R.编号)]
print("登记", len(R), "有结果", len(R) - len(miss), "缺", miss[:12], "多出", extra[:12])
X = pd.DataFrame(res).T.rename_axis("编号").reset_index()
R["状态"] = R.编号.map(lambda i: "已完成" if i in res else "没做")
R = R.merge(X, "left", "编号")
h = csv("c13_hold.csv")
add = [{"编号": r.编号, "登记时间": "2026-12-23，看过跨标的结果之后", "组": "事后加", "性质": "探索（事后）", "内容": r.做法, "主要指标和标准": "只描述，不作证据", "数据用过没": "用过", "失败标准": "—", "状态": "已完成", "结论": "比只跑 A2 好（没修正，不算证据）" if r.夏普差 > 0 else "对照" if r.编号 == "H00" else "不如只跑 A2", "年化": r.年化, "回撤": r.回撤, "夏普": r.夏普, "换手": r.换手, "估计": r.夏普差, "估计是什么": "比只跑 A2 夏普高多少", "p": h.iloc[k]["p（没修正）"]} for k, r in enumerate(h.itertuples())]
for r in p[p.口径 == "放到同样波动（敞口不超1.9）"].itertuples():
    add.append({"编号": f"V-{r.编号}", "登记时间": "2026-12-23，写在组合程序里、没单独登记", "组": "事后加", "性质": "探索（事后）", "内容": f"{r.组合}，放大到和单跑 QQQ 一样的波动，敞口不超 1.9", "主要指标和标准": "只描述", "数据用过没": "用过", "失败标准": "—", "状态": "已完成", "结论": "比单跑 QQQ 好" if r.夏普差 > 0 else "不如单跑 QQQ", "年化": r.年化, "回撤": r.回撤, "夏普": r.夏普, "换手": r.换手, "估计": r.夏普差, "估计是什么": "比单跑 QQQ 夏普高多少", "p": r.p})
R = pd.concat([R, pd.DataFrame(add)], ignore_index=True)
R.to_csv(HERE / "Experiment_Registry_Phase3.csv", index=False, encoding="utf-8-sig")
print(R.groupby(["组", "结论"]).size().to_string())
if miss or extra:
    sys.exit("登记和结果对不上")
