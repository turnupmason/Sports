"""十本 Excel 和一个离线看板。只读 Raw_Results，不重算。
python3 export3.py [excel|dash]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parents[1]
RAW = HERE / "Raw_Results"
sys.path.insert(0, str(HERE / "Engine"))
import market as M  # noqa

csv = lambda f, **k: pd.read_csv(RAW / f, **k)
ix = lambda f, n: csv(f).rename(columns={"Unnamed: 0": n})
COST = json.loads((HERE / "configs/cost_model.json").read_text())
c_ = lambda s: f"{s} 平时 {COST['bp'][s]['normal']:.2f}、15:59 {COST['bp'][s]['flat_1559']:.2f}"
BASIS = ["历史 2016-02-01 至 2026-12-22；换标的从 2016-04-01 起；多资产组合从 2016-10-03 起。本金 1 万美元，整股，第三阶段事件引擎。没写明的都是税前。",
         "“实测成本”＝用真实历史买一卖一量出的每边成本（bp，1bp＝万分之一），见 configs/cost_model.json。主要几只：" + "；".join(map(c_, ("QQQ", "TQQQ", "QQQM", "SGOV"))) + "。规费、融资利息另算。",
         "这段历史的 QQQ 部分已经反复看过，全部是探索性证据。换到别的标的，规则没试过，但时间段是同一段，不是独立的未来数据。",
         "“夏普”扣了三个月国债利率。“正式”＝开跑前登记好标准的检验；“探索”＝没有登记标准或看过结果才加的，不能当证据。", "数字直接来自 Raw_Results/，没有手工改过。前向（2026-12-28 起）现在是 0 天。"]
PCT = ("年化", "回撤", "收益", "波动", "占比", "CVaR", "VaR", "成本年", "阿尔法", "比例", "胜率", "2018年", "2022年", "最差", "累计", "份额", "PBO", "期末亏本", "多亏", "损失", "贡献", "利息", "月比", "年比", "少了", "成本/年", "毛利/年", "留住", "主成分", "前3", "前5", "前10")
NOT = ("夏普", "倍", "bp", "%", "天", "美元", "百分点", "卡玛", "终值", "t")


def book(name, title, sheets):
    with pd.ExcelWriter(HERE / name, engine="openpyxl") as w:
        pd.DataFrame({title: BASIS + ["", "本文件的表："] + [f"{k}" for k in sheets]}).to_excel(w, sheet_name="说明", index=False)
        for k, d in sheets.items():
            d.rename(columns={c: "" if str(c).startswith("Unnamed") else c for c in d.columns}).to_excel(w, sheet_name=k[:31], index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            if ws.title != "说明":
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(ws.columns, 1):
                h = str(col[0].value or "")
                col[0].font, col[0].fill, col[0].alignment = Font(bold=True, color="0D3A70"), PatternFill("solid", fgColor="EAF2FC"), Alignment(wrap_text=True, vertical="top")
                size = max(sum(2 if ord(c) > 255 else 1 for c in (f"{x.value:.3f}" if isinstance(x.value, float) else str(x.value or ""))) for x in col[:80])
                ws.column_dimensions[get_column_letter(i)].width = 110 if ws.title == "说明" else min(max(size + 2, 9), 70)
                pct = any(p in h for p in PCT) and not any(p in h for p in NOT)
                for x in col[1:]:
                    if isinstance(x.value, float):
                        x.number_format = "0.00%" if pct and abs(x.value) < 20 else "0.0000" if abs(x.value) < 10 else "#,##0.00"
                    elif size > 68 or ws.title == "说明":
                        x.alignment = Alignment(wrap_text=True, vertical="top")
    print(name, len(sheets), "张表")


def periods():
    d = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
    out = {}
    for f, n in (("Y", "年"), ("M", "月")):
        x = []
        for v in ("T01", "T04", "T08", "T15", "T16"):
            z = pd.DataFrame({s: d[f"{s}|{v}"] for s in M.SYMS})
            z = (1 + z).groupby(z.index.to_period(f)).prod(min_count=1) - 1
            x.append(z.T.rename_axis("标的").reset_index().assign(版本=v))
        y = pd.concat(x)
        y.columns = y.columns.astype(str)
        out[n] = y[["版本", "标的"] + [c for c in y if c not in ("版本", "标的")]]
    return out


def excel():
    t = csv("c2_transfer.csv")
    m = t[t.成本 == "主"].dropna(axis=1, how="all")
    V, reg = ix("versions.csv", "版本"), pd.read_csv(HERE / "Experiment_Registry_Phase3.csv")
    Q = pd.read_csv(HERE / "Asset_Data_Quality.csv")
    per = periods()
    corr = {f"{a}{b}": ix(f"c5_corr_{a}_{c}.csv", "标的") for a in ("标的本身", "日内", "波段", "整套A2") for b, c in (("相关", "pearson"), ("秩相关", "spearman"))}
    names = pd.DataFrame({"版本": ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12", "T13", "T14", "T15", "T16"]}).assign(名称=lambda d: d.版本.map(t.drop_duplicates("版本").set_index("版本").名称))
    book("Phase3_Research_Results.xlsx", "第三阶段：主要结果总表", {"版本总表": V, "同一起点对照": ix("versions_common.csv", "版本"), "正式检验": csv("c11_all_p.csv"), "换标的检验": csv("c3_tests.csv"), "组合": csv("c6_portfolios.csv"), "成本": csv("p2_costs.csv"), "A2对照表": csv("p1_a2_table.csv"), "风控版本": csv("p4_risk_versions.csv"), "超限原因": csv("p4_over_reasons.csv"), "13条限制": csv("risk_limits.csv"), "故障测试": csv("risk_tests.csv"), "2x2执行": csv("c8_2x2.csv"), "执行工具": csv("c8_tools.csv"), "历史难关": csv("c9_history.csv"), "去掉年份": csv("c9_drop.csv"), "A2加长期持有（探索）": csv("c13_hold.csv"), "要观察多久": csv("forward_power.csv"), "每日收益": ix("../Raw_Results/versions_daily.csv", "日期") if (RAW / "versions_daily.csv").exists() else pd.read_parquet(RAW / "versions_daily.parquet").rename_axis("日期").reset_index().assign(日期=lambda d: d.日期.astype(str)), "实验登记": reg})
    book("Cross_Asset_Performance.xlsx", "44 只 ETF 逐只成绩（参数全部照搬 QQQ）", {"版本说明": names, "全部指标（实测成本）": m, "夏普一览": m.pivot(index="标的", columns="版本", values="夏普").reindex(M.SYMS).reset_index(), "年化一览": m.pivot(index="标的", columns="版本", values="年化").reindex(M.SYMS).reset_index().rename(columns=lambda c: c if c == "标的" else f"{c} 年化"), "回撤一览": m.pivot(index="标的", columns="版本", values="回撤").reindex(M.SYMS).reset_index().rename(columns=lambda c: c if c == "标的" else f"{c} 回撤"), "成本情景": t[t.成本.str.contains("bp|×2")].dropna(axis=1, how="all"), "去杠杆与波动目标": t[t.成本.str.contains("无杠杆|目标")].dropna(axis=1, how="all"), "逐年收益": per["年"].rename(columns=lambda c: c if c in ("版本", "标的") else f"{c} 收益"), "逐月收益": per["月"].rename(columns=lambda c: c if c in ("版本", "标的") else f"{c} 收益"), "数据质量": Q})
    book("Cross_Asset_Generalization.xlsx", "跨标的泛化检验", {"检验": csv("c3_tests.csv"), "过关比例": csv("c3_share.csv"), "分布": csv("c3_dist.csv"), "逐只检验": ix("c3_per_asset.csv", "标的"), "留一只": csv("c3_leave_one.csv"), "跨时间跨标的": csv("c3_walk.csv"), "A2阈值": csv("c12_thresholds.csv"), "A2机制": csv("c12_mechanism.csv"), "标的特征": ix("c4_features.csv", "标的"), "特征与结果": csv("c4_links.csv"), "按大盘涨跌": ix("c4_by_market.csv", "版本与标的")})
    al = pd.concat(csv(f"c6_alloc{i}.csv") for i in range(3))
    book("Multi_Asset_Portfolio.xlsx", "多资产组合", {"组合总表": csv("c6_portfolios.csv"), "分配方法": al, "本金与敞口上限": csv("c6_size.csv"), "每只贡献": csv("c6_contrib.csv"), "五只的份额": ix("c6_weights_P10.csv", "日期"), "三只的份额": ix("c6_weights_P09.csv", "日期"), "聚类组合的份额": ix("c6_weights_P15.csv", "日期"), "达标组合的份额": ix("c6_weights_P16.csv", "日期"), "A2加长期持有（探索）": csv("c13_hold.csv"), "重跑压力": csv("c9_rerun.csv"), "一夜冲击": csv("c9_shock.csv")})
    book("Asset_Correlation_Analysis.xlsx", "相关性与分散化", {**corr, "大跌时标的相关": ix("c5_corr_标的本身_down.csv", "标的"), "大跌时策略相关": ix("c5_corr_整套A2_down.csv", "标的"), "不同时候": csv("c5_when.csv"), "和QQQ逐只": csv("c5_pairs.csv"), "滚动相关": ix("c5_rolling.csv", "日期"), "主成分": csv("c5_pca.csv"), "聚类": ix("c5_clusters.csv", "标的"), "逐只加入": csv("c5_adding.csv")})
    bp = pd.DataFrame(COST["bp"]).T.rename_axis("代码").reset_index()
    for k, n in (("bp_low", "低95"), ("bp_high", "高95")):
        bp = bp.merge(pd.DataFrame(COST[k]).T.rename_axis("代码").add_suffix(f" {n}").reset_index(), "left")
    book("Execution_Cost_Analysis.xlsx", "真实成交成本", {"采用的成本（bp）": bp, "按订单类别": csv("p2_costs.csv"), "延迟秒数": csv("p2_delay.csv"), "每只ETF价差": csv("p2_etf_spreads.csv"), "执行工具": csv("c8_tools.csv"), "2x2": csv("c8_2x2.csv"), "2x2检验": csv("c8_exec_tests.csv"), "杠杆ETF跟踪": csv("c8_track.csv")})
    tax = {n: csv(f) for n, f in (("全程税后", "tax_full_period.csv"), ("滚动窗口", "tax_rolling.csv"), ("逐年税单", "tax_yearly_1万.csv"), ("延税价值", "tax_deferral.csv"), ("开关对照", "tax_switches.csv")) if (RAW / f).exists()}
    book("Tax_Efficiency_Analysis.xlsx", "税后收益（联邦 24%＋弗吉尼亚 5.75% 为主，另列其他档）", tax | {"税后净值": ix("tax_nav.csv", "日期")})
    book("Monte_Carlo_Results.xlsx", "蒙特卡洛（每格 10 万条路径，是条件估计，不是预测）", {"全部情景": csv("c10_mc.csv"), "分位数": ix("c10_quantiles.csv", "分位%"), "样例路径": csv("c10_paths.csv")})
    book("Statistical_Validation.xlsx", "统计可信度", {"正式检验与修正": csv("c11_all_p.csv"), "PBO": csv("c11_pbo.csv"), "DSR与最短历史": csv("c11_dsr.csv"), "White与SPA": csv("c11_spa.csv"), "HAC": csv("c11_hac.csv"), "逐只检验": ix("c3_per_asset.csv", "标的"), "执行检验": csv("c8_exec_tests.csv"), "要观察多久": csv("forward_power.csv")})
    rec = pd.read_csv(HERE / "configs/recommended.csv")
    book("Recommended_Portfolios.xlsx", "推荐进入前向观察的版本（没有部署）", {"推荐": rec, "版本总表": V, "组合总表": csv("c6_portfolios.csv").query("逻辑=='A2整套'"), "判定标准": pd.DataFrame([(k, json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v) for k, v in json.loads((HERE / "configs/acceptance.json").read_text()).items()], columns=["项", "内容"])})


f4 = lambda x, k=4: [None if pd.isna(i) else round(float(i), k) for i in x]


def dashboard():
    d = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
    v, pf, h = pd.read_parquet(RAW / "versions_daily.parquet"), pd.read_parquet(RAW / "c6_daily.parquet"), pd.read_parquet(RAW / "c13_daily.parquet")
    risk = pd.read_parquet(RAW / "p4_risk_daily.parquet")
    lev = pd.read_parquet(RAW / "c8_daily.parquet")
    TV = {"T01": "一直拿着", "T04": "六份日内", "T05": "A2 日内", "T08": "只有波段", "T15": "整套（B+ 规则）", "T16": "整套（A2 规则）"}
    ser = {}
    for k in v:
        ser[f"主要版本|{k}"] = v[k]
    for s in M.SYMS:
        for a, n in TV.items():
            ser[f"{s}（普通 ETF 成交）|{n}"] = d[f"{s}|{a}"]
            if a in ("T15", "T16", "T04", "T05"):
                ser[f"{s}（普通 ETF 成交）|{n}，零成本"] = d[f"{s}|{a}|0bp"]
                ser[f"{s}（普通 ETF 成交）|{n}，1bp"] = d[f"{s}|{a}|1bp"]
    nm = csv("c6_portfolios.csv").drop_duplicates("编号").set_index("编号").组合
    for k in pf:
        a, _, b = k.partition("|")
        ser[f"多资产组合|{a} {nm.get(a, '')}" + (f"，{b}" if b else "")] = pf[k]
    for k in risk:
        ser[f"风险预算|{k}"] = risk[k]
    for k in h:
        ser[f"A2＋长期持有（探索）|{k}"] = h[k]
    for k in lev:
        ser[f"执行工具：普通对杠杆|{k}"] = lev[k]
    ix_ = v.index
    wk = np.unique(np.r_[np.arange(0, len(ix_), 5), len(ix_) - 1])
    # 每周一个点的净值；月收益从日收益精确算
    mo = ix_.to_period("M")
    S = {}
    for k, r in ser.items():
        r = r.reindex(ix_)
        a = r.first_valid_index()
        e = (1 + r.fillna(0)).cumprod().where(ix_ >= a)
        dd = e / e.cummax() - 1
        x = (r - M.riskfree().reindex(ix_))
        rs = (x.rolling(252).mean() / x.rolling(252).std() * 252 ** .5)
        m = (1 + r).groupby(mo).prod(min_count=1) - 1
        n = r.dropna()
        S[k] = {"e": f4(e.iloc[wk]), "d": f4(dd.groupby(np.searchsorted(wk, np.arange(len(ix_)))).min(), 3), "s": f4(rs.iloc[wk], 2), "m": f4(m, 4), "v": f4((x.groupby(mo).sum()), 5), "q": f4((x ** 2).groupby(mo).sum() * 1e4, 4), "n": [int(i) for i in x.groupby(mo).count()]}
    t = csv("c2_transfer.csv")
    keep = ["标的", "类别", "版本", "成本", "年化", "回撤", "夏普", "阿尔法", "换手"]
    rk = t[t.成本.isin(["主", "主×2", "0bp", "1bp", "2bp", "3bp", "5bp", "无杠杆"]) & t.版本.isin(TV)][keep]
    clean = lambda D: D.astype(object).where(D.notna(), None).values.tolist()
    rn = lambda D: D.round(4)
    from scipy.cluster.hierarchy import leaves_list
    o = [M.SYMS[i] for i in leaves_list(np.load(RAW / "c5_link_整套A2.npy"))]
    C = {n: csv(f, index_col=0).loc[o, o].round(2).to_numpy().tolist() for n, f in (("标的自己的涨跌", "c5_corr_标的本身_pearson.csv"), ("日内策略", "c5_corr_日内_pearson.csv"), ("波段策略", "c5_corr_波段_pearson.csv"), ("整套 A2 策略", "c5_corr_整套A2_pearson.csv"), ("整套 A2，QQQ 跌超 1.5% 的日子", "c5_corr_整套A2_down.csv"))}
    mc = csv("c10_mc.csv")[["版本", "年数", "办法", "情景", "年化P5", "年化中位", "年化P95", "终值P5", "终值中位", "终值P95", "回撤P50", "回撤P95", "回撤P99", "期末亏本", "回撤超20%", "回撤超30%"]]
    st = json.loads((HERE / "Validation_Status.json").read_text()) if (HERE / "Validation_Status.json").exists() else {"阶段": []}
    L = csv("risk_limits.csv")[["限制", "当前阈值", "当前启用", "B+ 历史触发", "A2 历史触发", "建议值", "建议"]]
    sz = csv("c6_size.csv")
    data = {"days": [str(x.date()) for x in ix_[wk]], "months": [str(p) for p in mo.unique()], "S": S, "rank": clean(rn(rk)), "tv": TV, "syms": o, "C": C, "mc": clean(rn(mc)), "mch": list(mc), "lim": clean(L), "limh": list(L), "status": st, "size": clean(rn(sz[["编号", "组合", "试什么", "值", "年化", "回撤", "夏普"]])), "risk": clean(rn(csv("p4_risk_versions.csv")[["版本", "风控", "年化", "回撤", "夏普", "历史最高等效倍", "超1.9天数", "超2天数"]]))}
    s = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (HERE / "Phase3_Dashboard.html").write_text((HERE / "scripts/dashboard.html").read_text().replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", s))
    print("看板", round((HERE / "Phase3_Dashboard.html").stat().st_size / 1e6, 1), "MB", len(S), "条线")


if __name__ == "__main__":
    a = sys.argv[1:] or ["excel", "dash"]
    if "excel" in a:
        excel()
    if "dash" in a:
        dashboard()
