"""阶段十二：12 个版本放一张表。没通过登记标准的照样列出、标明，不当成改进。"""
import json

import numpy as np
import pandas as pd

import ev
from ev import RAW, V1
from exp import EXP, desk, s
from judge import after_tax, boot, psr, sharpe_diff, sr0
from s1_engine import setups
from s2_profit import QQQ, mix23

f = desk.rf[ev.START:ev.END]
S = setups(desk)
gld = pd.read_parquet(RAW / "s8_daily.parquet")["Df1"]
real = json.loads((RAW / "s1_quotes_bp.json").read_text())  # 盘口实测每边 bp
VER = {"A 半点整": (S["A 半点整"], "基准"), "B 六份": (S["B 六份"], "基准"), "C 全合": (S["C 全合"], "基准"), "B+ 修正版": ({}, "对照"), "只有波段": (S["只有波段（QQQM）"], "拆开看"), "只有日内": (S["只有日内（TQQQ）"], "拆开看"),
       "省成本版 A2（三份同意才动）": (EXP["A2"](), "可靠改进（按登记标准）"), "行情过滤版 R2（趋势效率低就停）": (EXP["R2"](), "没通过"), "风险优化版 Y3（高波动时波段减半）": (EXP["Y3"](), "没通过（p 差一点）")}
r, r2, rr, T_ = {}, {}, {}, {}
for k, (o, _) in VER.items():
    T_[k] = desk.run(**o)
    r[k], r2[k], rr[k] = T_[k].r, desk.run(**o, bp=2.0, fee=6e-5).r, desk.run(**o, bp=real).r
V, _ = V1.versions(bk := V1.Book())
leg, w, o = V["B+"]
r["B+ 线上原版（第一阶段旧引擎）"] = bk.run(leg, w, **o).reindex(f.index).fillna(0)
new = lambda x: .8 * (x - f) + .2 * (x - f).std() / (gld - f).std() * (gld - f) + f
r["加黄金 Df1（两成风险）"], r2["加黄金 Df1（两成风险）"], rr["加黄金 Df1（两成风险）"] = new(r["B+ 修正版"]), new(r2["B+ 修正版"]), new(rr["B+ 修正版"])
r["对照：一直拿 QQQ"], r["对照：三分之二 QQQ＋短债"] = QQQ, mix23()
note = {k: v[1] for k, v in VER.items()} | {"B+ 线上原版（第一阶段旧引擎）": "旧引擎，成本按三倍名义算，偏高", "加黄金 Df1（两成风险）": "没通过（t=1.8，不到 2）", "对照：一直拿 QQQ": "对照", "对照：三分之二 QQQ＋短债": "对照"}
qq = QQQ - f
sd = pd.concat([pd.read_parquet(RAW / f"exp_{k}_daily.parquet") for k in ("3", "4", "5", "5b", "6", "7")], axis=1)
sd = sd.loc[:, ~sd.columns.duplicated()].drop(columns="E1").sub(f, axis=0)
disp, Ntry = (sd.mean() / sd.std()).std(), 1000
wide = pd.read_csv(RAW / "s2_sets.csv", index_col=0).夏普.iloc[4:].std() / 252 ** .5
pbo = pd.read_csv(RAW / "s11_pbo.csv", index_col=0).PBO
ix = boot(len(f), 5000, 21, ev.SEED + 5)[:, :1260]
m23 = mix23() - f


def mdd(a):
    e = np.cumsum(np.log1p(a), 1)
    return (1 - np.exp(e - np.maximum(np.maximum.accumulate(e, 1), 0))).max(1)


out = {}
for k, x in r.items():
    T = T_.get(k)
    y = x - f
    q = ev.stats(x, desk.rf, T)
    e = (1 + x).cumprod()
    beta = np.cov(y, qq)[0, 1] / qq.var()
    v, h = np.sort(x), x.index < "2021"
    d = mdd(x.to_numpy()[ix])
    last = x.index >= "2024-06-01"
    half = x - .5 * (y.mean())  # 超额收益整体减半：每天少掉平均超额的一半，波动不变
    g = {"结论": note[k], "年化": q["年化"], "税后年化": after_tax(x, .2975), "最大回撤": q["回撤"], "盘中最大回撤": (1 - T.盘中最低 / T.盘中最高.cummax()).max() if T is not None else np.nan, "夏普": q["夏普"], "索提诺": y.mean() / np.sqrt((np.minimum(y, 0) ** 2).mean()) * 252 ** .5, "卡玛": q["卡玛"], "波动": q["波动"],
         "阿尔法": (y.mean() - beta * qq.mean()) * 252, "贝塔": beta, "CVaR95": -v[:int(len(v) * .05)].mean(), "换手": q.get("换手"), "成本年": q.get("成本年"), "最差滚动12月": (e / e.shift(252) - 1).min(), "最差滚动24月": (e / e.shift(504) - 1).min(),
         "最长恢复（交易日）": (e < e.cummax()).groupby((e >= e.cummax()).cumsum()).sum().max(), "2018年": (1 + x["2018"]).prod() - 1, "2022年": (1 + x["2022"]).prod() - 1, "夏普2016-20": y[h].mean() / y[h].std() * 252 ** .5, "夏普2021-26": y[~h].mean() / y[~h].std() * 252 ** .5,
         "2024-06以后年化": ev.stats(x[last])["年化"], "2024-06以后夏普": y[last].mean() / y[last].std() * 252 ** .5, "收益减半后年化": ev.stats(half)["年化"], "收益减半后夏普": (half - f).mean() / (half - f).std() * 252 ** .5,
         "成本翻倍年化": ev.stats(r2[k])["年化"] if k in r2 else np.nan, "盘口实测成本年化": ev.stats(rr[k])["年化"] if k in rr else np.nan, "盘口实测成本回撤": ev.stats(rr[k])["回撤"] if k in rr else np.nan, "盘口实测成本税后": after_tax(rr[k], .2975) if k in rr else np.nan, "盘口实测成本2022年": (1 + rr[k]["2022"]).prod() - 1 if k in rr else np.nan, "盘口实测成本夏普": ((rr[k] - f).mean() / (rr[k] - f).std() * 252 ** .5) if k in rr else np.nan,
         "模拟5年回撤中位": np.median(d), "模拟5年回撤P95": np.quantile(d, .95), "模拟5年回撤P99": np.quantile(d, .99), "DSR（同类小改动离散度，试 1000 次）": psr(y.to_numpy(), sr0(disp, Ntry)), "DSR（阶段二宽离散度，试 1000 次）": psr(y.to_numpy(), sr0(wide, Ntry))}
    a = sharpe_diff(y, r["B+ 修正版"] - f)
    b = sharpe_diff(y, m23)
    g |= {"对B+夏普差": a[0], "对B+差5%": a[2], "对B+差95%": a[3], "对B+单边p": a[1], "同风险胜过QQQ＋短债的把握": np.nan if note[k] == "对照" and k != "B+ 修正版" else 1 - b[1]}
    out[k] = g
t = pd.DataFrame(out).T
t["所在候选组 PBO"] = t.index.map({"省成本版 A2（三份同意才动）": pbo["只看换手优化（阶段三）"], "行情过滤版 R2（趋势效率低就停）": pbo["只看日内附加条件（阶段四、五）"], "风险优化版 Y3（高波动时波段减半）": pbo["只看波段与仓位（阶段六、七）"]})
t.to_csv(RAW / "s12_versions.csv", encoding="utf-8-sig")
pd.DataFrame(r).to_csv(RAW / "s12_daily.csv", encoding="utf-8-sig")
print(t.T.to_string(float_format=lambda v: f"{v:.3f}"))

# A2 结实不结实：六份里要几份同意（完整的一条线）、晚成交、换起点、逐年、阶梯成本。这是选定之后的检查，不改结论
rows, B = {}, {}
for lab, o in {"原样": {}, "晚 1 分钟": dict(delay=1), "晚 3 分钟": dict(delay=3), "每边 2bp": dict(bp=2.0, fee=6e-5), "每边 3bp": dict(bp=3.0, fee=9e-5), "盘口实测成本": dict(bp=real), "零成本": dict(bp=0.0, fee=0.0), "10 万美元": dict(money=1e5), "只跑日内": dict(w=np.zeros(s.n), bills=False)}.items():
    a, b = desk.run(thr=.4, **o).r, desk.run(**o).r
    d = sharpe_diff(a - f, b - f, runs=4000)
    rows[lab] = {"A2 年化": ev.stats(a)["年化"], "B+ 年化": ev.stats(b)["年化"], "夏普差": d[0], "p": d[1]}
for k_, th in ((1, 0.0), (2, .25), (3, .4), (4, .6), (5, .75), (6, .95)):
    a = desk.run(thr=th)
    q = ev.stats(a.r, desk.rf, a)
    rows[f"六份里至少 {k_} 份同时改主意才动"] = {"A2 年化": q["年化"], "夏普": q["夏普"], "换手": q["换手"], "回撤": q["回撤"]}
yr = pd.DataFrame({"A2": r["省成本版 A2（三份同意才动）"], "B+": r["B+ 修正版"]})
yr = (1 + yr).groupby(yr.index.year).prod() - 1
for y in yr.index:
    rows[f"{y} 年"] = {"A2 年化": yr.A2[y], "B+ 年化": yr["B+"][y]}
c = pd.DataFrame(rows).T
c.to_csv(RAW / "s12_A2_checks.csv", encoding="utf-8-sig")
print(c.to_string(float_format=lambda v: f"{v:.3f}"), "\nA2 强于 B+ 的年数", (yr.A2 > yr["B+"]).sum(), "/", len(yr))

# 相同风险下对 QQQ＋短债：把两边都缩到同样波动，配对重抽样
rows = {}
for k in ("B+ 修正版", "省成本版 A2（三份同意才动）", "只有波段", "只有日内"):
    x = r[k] - f
    y = qq * x.std() / qq.std()
    for lab, m in (("全部", slice(None)), ("去掉 2022", x.index.year != 2022), ("去掉 2018 和 2022", ~x.index.year.isin([2018, 2022]))):
        a, b = x[m] if not isinstance(m, slice) else x, y[m] if not isinstance(m, slice) else y
        d = sharpe_diff(a.to_numpy(), b.to_numpy(), runs=4000)
        rows[k, lab] = {"QQQ 占比": x.std() / qq.std(), "策略年化": ev.stats(a + f[a.index])["年化"], "同波动 QQQ＋短债年化": ev.stats(b + f[b.index])["年化"], "夏普差": d[0], "差5%": d[2], "差95%": d[3], "单边 p": d[1]}
c = pd.DataFrame(rows).T
c.to_csv(RAW / "s12_vs_same_risk_qqq.csv", encoding="utf-8-sig")
print(c.round(3).to_string())

# 震荡行情里谁最稳：昨收离 200 日线 3% 以内算震荡（和阶段六同一把尺）
c_ = s.sw.c
up = (c_ / c_.rolling(200).mean() - 1).shift().reindex(f.index)
st = np.select([up > .03, up < -.03], ["牛市", "熊市"], "震荡")
rows = {k: {f"{g} {n}": v for g in ("熊市", "震荡", "牛市") for y in [x[st == g] - f[st == g]] for n, v in (("年化算术%", y.mean() * 25200), ("夏普", y.mean() / y.std() * 252 ** .5), ("最差20天%", ((1 + x[st == g]).rolling(20).apply(np.prod, raw=True).min() - 1) * 100))} for k, x in r.items()}
c = pd.DataFrame(rows).T
c.attrs = {}
c["震荡天数"] = (st == "震荡").sum()
c.to_csv(RAW / "s12_states.csv", encoding="utf-8-sig")
print(c.round(2).to_string())
