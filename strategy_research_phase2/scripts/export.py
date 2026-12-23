"""四本 Excel 和一个可交互网页。只读 Raw_Results，不重算。"""
import json

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from plotly.offline import get_plotlyjs

from ev import HERE, RAW

csv = lambda f, **k: pd.read_csv(RAW / f, **k)
reg = pd.read_csv(HERE / "Experiment_Registry.csv")
EXP7 = ("3", "4", "5", "5b", "6", "7")
BASIS = ["2016-02-01 至 2026-12-22，本金 1 万美元，修正后的事件引擎，整股。除写明外，每边滑点 1bp（按实际成交金额）、规费另算、借款 6.75%，都是税前。",
         "这段历史已经反复看过，全部属于探索性证据，不是独立样本外。", "“夏普”扣了三个月国债利率。“税后”按联邦 24%＋弗吉尼亚 5.75%，每年结清。",
         "“盘口实测”＝用真实买一卖一抽样量出的每边成本：TQQQ 1.77bp、QQQM 0.79、SGOV 0.49、QQQ 0.35。", "数字直接来自 Raw_Results/，没有手工改过。"]
ACCT = lambda t: "s1_account_" + t + ".csv"


def book(name, title, sheets):
    with pd.ExcelWriter(HERE / name, engine="openpyxl") as w:
        pd.DataFrame({title: BASIS + [""] + [f"{k}" for k in sheets]}).to_excel(w, sheet_name="说明", index=False)
        for k, d in sheets.items():
            d.rename(columns={c: "" if str(c).startswith("Unnamed") else c for c in d.columns}).to_excel(w, sheet_name=k, index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            if ws.title != "说明":
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(ws.columns, 1):
                h = str(col[0].value or "")
                col[0].font, col[0].fill, col[0].alignment = Font(bold=True, color="0D3A70"), PatternFill("solid", fgColor="EAF2FC"), Alignment(wrap_text=True, vertical="top")
                size = max(sum(2 if ord(c) > 255 else 1 for c in (f"{x.value:.3f}" if isinstance(x.value, float) else str(x.value or ""))) for x in col[:80])
                ws.column_dimensions[get_column_letter(i)].width = min(max(size + 2, 9), 70)
                pct = any(p in h for p in ("年化", "回撤", "收益", "波动", "2018年", "2022年", "占比", "滚动12月", "滚动24月", "CVaR", "成本年", "阿尔法", "减少", "保留", "PBO")) and not any(p in h for p in ("夏普", "倍", "bp", "%", "模拟5年回撤次"))
                for x in col[1:]:
                    if isinstance(x.value, float):
                        x.number_format = "0.00%" if pct and abs(x.value) < 20 else "0.0000" if abs(x.value) < 10 else "#,##0.00"
                    elif size > 68:
                        x.alignment = Alignment(wrap_text=True, vertical="top")


def excel():
    V = csv("s12_versions.csv").rename(columns={"Unnamed: 0": "版本"})
    ex = pd.concat([csv(f"exp_{k}.csv").assign(阶段=k) for k in EXP7]).rename(columns={"Unnamed: 0": "编号"})
    book("Phase2_Research_Results.xlsx", "第二阶段：全部实验结果", {
        "版本总表": V, "实验登记（92 个）": reg, "整套改法结果": ex, "第三种来源结果": csv("s8_third.csv"), "引擎修复前后": csv("s1_bridge.csv"), "各基准": csv("s1_baselines.csv"), "真实ETF对代理": csv("s1_real_vs_proxy.csv"), "TQQQ跟踪": csv("s1_tqqq_tracking.csv"), "成交延迟与容量": csv("s1_execution.csv"),
        "盈利来源组合（19 套）": csv("s2_sets.csv"), "集中度": csv("s2_concentration.csv"), "日内专项": csv("s4_questions.csv"), "日内滚动": csv("s4_rolling_summary.csv"), "日内衰减检验": csv("s4_decay.csv"), "六份各自": csv("s4_tranches.csv"),
        "特征单变量": csv("s5_univariate.csv"), "六种行情": csv("s5_regimes.csv"), "机器学习AUC": csv("s5_models_auc.csv"), "波段四规则": csv("s6_rules.csv"), "波段相关": csv("s6_corr.csv"), "同风险比较": csv("s7_same_risk.csv"), "敞口上限": csv("s7_caps.csv"), "回撤控制": csv("s7_drawdown_control.csv"),
        "均值回归交易": csv("s8_mr_trades.csv"), "均值回归归因": csv("s8_mr_why.csv"), "多重检验": csv("s11_multiple_testing.csv"), "PBO": csv("s11_pbo.csv"), "DSR": csv("s11_dsr.csv"), "嵌套往前滚": csv("s11_nested_wf.csv"), "往前滚每年挑谁": csv("s11_nested_picks.csv"),
        "各行情下各版本": csv("s12_states.csv"), "每日收益": csv("s12_daily.csv")})
    acct = csv(ACCT("Bplus_修正版"))
    acct["年"] = acct.t.str[:4]
    money = acct.groupby("年")[["日内毛利", "波段毛利", "短债毛利", "利息", "分红", "滑点", "规费"]].sum()
    money["净赚美元"] = acct.groupby("年").nav.last().diff().fillna(acct.groupby("年").nav.last().iloc[0] - 1e4)
    book("Profit_Attribution.xlsx", "B+ 的钱从哪来", {
        "归因": csv("s2_attribution.csv"), "归因细项": csv("s2_attribution_detail.csv"), "其他（分散化、税、杠杆）": csv("s2_attribution_misc.csv"), "公平分账（沙普利）": csv("s2_shapley.csv"), "B到B+": csv("s2_B_to_Bplus.csv"), "19 套组合": csv("s2_sets.csv"), "逐年美元账": money.reset_index(),
        "大跌与逐年": csv("s2_bear.csv"), "去掉某年": csv("s2_drop_years.csv"), "跑赢QQQ的把握": csv("s2_bootstrap_vs_qqq.csv"), "集中度": csv("s2_concentration.csv"), "日内每笔（合并）": csv("s2_trades_intraday_merged.csv"), "波段每笔": csv("s2_trades_swing.csv"), "B+每日账本": acct.drop(columns="年")})
    book("Transaction_Cost_Analysis.xlsx", "交易成本与换手", {
        "盘口实测": csv("s1_quotes.csv"), "TQQQ逐年半价差": csv("s1_quotes_tqqq_year.csv"), "成本敏感度": csv("s2_cost_sensitivity.csv"), "换手效率前沿": csv("s3_frontier.csv"), "交易分组": csv("s3_groups.csv"), "重点怀疑对象": csv("s3_waste.csv"), "省换手实验": csv("exp_3.csv"), "成交延迟与容量": csv("s1_execution.csv"), "A2检查": csv("s12_A2_checks.csv")})
    why = pd.read_csv(HERE / "configs/candidates.csv") if (HERE / "configs/candidates.csv").exists() else None
    book("Candidate_Comparison.xlsx", "全部候选版本的统一比较", {"版本总表（横）": V, "版本总表（竖）": V.set_index("版本").T.rename_axis("指标").reset_index(), **({"候选说明": why} if why is not None else {}), "各行情下": csv("s12_states.csv"), "同风险对QQQ＋短债": csv("s12_vs_same_risk_qqq.csv"), "A2检查": csv("s12_A2_checks.csv"), "多重检验": csv("s11_multiple_testing.csv")})


SHORT = {"省成本版 A2（三份同意才动）": "A2 省成本", "行情过滤版 R2（趋势效率低就停）": "R2 行情过滤", "风险优化版 Y3（高波动时波段减半）": "Y3 风险优化", "加黄金 Df1（两成风险）": "加黄金", "对照：一直拿 QQQ": "一直拿 QQQ", "对照：三分之二 QQQ＋短债": "2/3 QQQ＋短债", "B+ 线上原版（第一阶段旧引擎）": "B+ 旧引擎"}


def dashboard():
    d, v = csv("s12_daily.csv", index_col=0, parse_dates=True), csv("s12_versions.csv", index_col=0)
    nav = (1 + d).cumprod()
    wk = np.r_[np.arange(0, len(d) - 1, 5), len(d) - 1]
    yr = (1 + d).groupby(d.index.year).prod() - 1
    f4 = lambda x: [None if pd.isna(i) else round(float(i), 4) for i in x]
    r = reg.copy()
    data = {"names": [SHORT.get(k, k) for k in d], "days": [str(x.date()) for x in d.index[wk]], "nav": [f4(1e4 * nav[k].iloc[wk]) for k in d], "dd": [f4((nav[k] / nav[k].cummax() - 1).iloc[wk]) for k in d], "years": [str(y) for y in yr.index], "yr": [f4(yr[k]) for k in d],
            "roll": [f4((nav[k] / nav[k].shift(252) - 1).iloc[wk]) for k in d], "m": {c: [x if isinstance(x, str) else None if pd.isna(x) else round(float(x), 4) for x in v[c]] for c in v},
            "reg": r[["编号", "阶段", "方向", "设置", "结论", "夏普", "夏普差", "p", "Holm p", "年化", "回撤", "换手", "成本翻倍年化", "2022年", "备注"]].astype(object).where(r.notna(), None).values.tolist(), "base": float(v.换手["B+ 修正版"])}
    (HERE / "Phase2_Dashboard.html").write_text(HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))


HTML = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第二阶段研究看板</title>
<style>
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--mut:#5f5e5a;--line:#e1e0d9;--c0:#2a78d6;--c1:#eb6834;--c2:#1baf7a;--c3:#4a3aa7;--c4:#8a8983;--good:#006300;--bad:#c22f30;--warn:#8a5a00}
@media(prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--ink:#fff;--mut:#c3c2b7;--line:#2c2c2a;--c0:#3987e5;--c1:#d95926;--c2:#199e70;--c3:#9085e9;--c4:#898781;--good:#0ca30c;--bad:#ff7b7b;--warn:#fab219}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"PingFang SC","Microsoft YaHei","WenQuanYi Zen Hei",sans-serif}
main{max-width:1180px;margin:auto;padding:20px 16px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 8px}p{margin:4px 0 10px;color:var(--mut)}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}
.sl{display:inline-flex;gap:6px;align-items:center}.sl i{width:12px;height:12px;border-radius:3px}select,input{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 8px;max-width:190px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:14px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}.card h3{margin:0;font-size:15.5px}.card p{font-size:13px}.plot{height:340px}
.tw{overflow:auto;max-height:640px;background:var(--card);border:1px solid var(--line);border-radius:10px}table{border-collapse:collapse;width:100%;min-width:760px;font-size:13.5px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{position:sticky;top:0;background:var(--card);cursor:pointer}td{font-variant-numeric:tabular-nums}
.ok{color:var(--good);font-weight:600}.mid{color:var(--warn);font-weight:600}
</style><body><main><h1>第二阶段研究看板</h1><p>2016-02-01 至 2026-12-22，本金 1 万美元，修正后的引擎，每边 1bp，税前。这段历史反复看过，<b>都是探索性证据，不能当成以后的预测</b>。</p>
<div class="bar" id="bar"><span>比较：</span></div>
<h2>表现</h2><div class="grid"><div class="card"><h3>1 万美元变成多少</h3><p>对数刻度，斜率就是赚钱速度</p><div class="plot" id="nav"></div></div><div class="card"><h3>离最高点跌了多少</h3><p>按收盘算，每周一个点</p><div class="plot" id="dd"></div></div><div class="card"><h3>每年收益</h3><p>2016 从 2 月起，2026 到 12-22</p><div class="plot" id="yr"></div></div><div class="card"><h3>过去 12 个月的收益</h3><p>每一天往回看 252 个交易日</p><div class="plot" id="roll"></div></div></div>
<h2>指标对照</h2><div class="tw" id="met"></div>
<h2>全部 92 个实验</h2><p>左图每个点是一个整套改法，点上去看是哪个。灰线＝B+。右图只有第三种来源。点表头排序，框里打字筛选。</p>
<div class="grid"><div class="card"><h3>换手少了多少，夏普变了多少</h3><p>右上角才是好办法</p><div class="plot" id="sc"></div></div><div class="card"><h3>第三种来源：单独的夏普和年化</h3><p>要求夏普约 0.61 以上（t 过 2）且相关低，没有一个合格</p><div class="plot" id="th"></div></div></div>
<p style="margin-top:14px"><input id="q" placeholder="筛选：编号、方向、设置、结论" aria-label="筛选实验" style="max-width:320px;width:100%"></p><div class="tw" id="reg"></div>
</main><script>__PLOTLY__</script><script>
const D=__DATA__,$=s=>document.querySelector(s),css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim(),pc=(x,d=1)=>x==null?"—":(x*100).toFixed(d)+"%",esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const sel=["B+ 修正版","A2 省成本","B 六份","只有波段","一直拿 QQQ"].map(n=>D.names.indexOf(n));
sel.forEach((k,i)=>{const s=document.createElement("span");s.className="sl";s.innerHTML=`<i style="background:var(--c${i})"></i><select aria-label="第 ${i+1} 条线"><option value="-1">不显示</option>${D.names.map((n,j)=>`<option value="${j}" ${j==k?"selected":""}>${n}</option>`).join("")}</select>`;s.querySelector("select").onchange=e=>{sel[i]=+e.target.value;draw()};$("#bar").append(s)});
const lay=o=>{const m=css("--mut"),l=css("--line"),a={gridcolor:l,zerolinecolor:l,linecolor:l,automargin:true};return{margin:{l:52,r:14,t:8,b:36},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:m,size:12},hovermode:"x unified",hoverlabel:{bgcolor:css("--card"),font:{color:css("--ink")}},legend:{orientation:"h",y:-.14},...o,xaxis:{...a,...(o.xaxis||{})},yaxis:{...a,...(o.yaxis||{})}}},
P=(id,t,o={})=>Plotly.react(id,t,lay(o),{responsive:true,displayModeBar:false}),on=()=>sel.map((k,i)=>[k,i]).filter(([k])=>k>=0),
L=(key,f)=>on().map(([k,i])=>({x:D.days,y:D[key][k],name:D.names[k],mode:"lines",line:{color:css("--c"+i),width:2},hovertemplate:f}));
const usd=["最长恢复（交易日）"],raw=/夏普|索提诺|卡玛|贝塔|DSR|p$|换手|把握/;
function draw(){P("nav",L("nav","$%{y:,.0f}"),{yaxis:{type:"log",tickvals:[1e4,2e4,4e4,8e4,16e4],tickformat:"$,.0f"}});P("dd",L("dd","%{y:.1%}"),{yaxis:{tickformat:".0%"}});P("roll",L("roll","%{y:.1%}"),{yaxis:{tickformat:".0%"}});
P("yr",on().map(([k,i])=>({type:"bar",x:D.years,y:D.yr[k],name:D.names[k],marker:{color:css("--c"+i)},hovertemplate:"%{y:.1%}"})),{yaxis:{tickformat:".0%"},xaxis:{type:"category"}});
$("#met").innerHTML="<table><thead><tr><th>指标</th>"+on().map(([k])=>`<th>${D.names[k]}</th>`).join("")+"</tr></thead><tbody>"+Object.entries(D.m).map(([k,v])=>`<tr><td>${k}</td>`+on().map(([j])=>{const x=v[j];return `<td>${typeof x=="string"?x:x==null?"—":usd.includes(k)?x+" 天":raw.test(k)?x.toFixed(2):pc(x)}</td>`}).join("")+"</tr>").join("")+"</tbody></table>";
const col=r=>r[4]=="可靠改进"?css("--good"):r[4]=="有研究价值"?css("--c1"):css("--c0"),A=D.reg.filter(r=>r[1]!="8"&&String(r[1])!="8"&&r[6]!=null&&r[11]!=null),B=D.reg.filter(r=>String(r[1])=="8"&&r[5]!=null);
P("sc",[{x:A.map(r=>1-r[11]/D.base),y:A.map(r=>r[6]),text:A.map(r=>r[0]+" "+r[3]+"（"+r[4]+"）"),mode:"markers",marker:{size:10,color:A.map(col),line:{width:1.5,color:css("--card")}},hovertemplate:"%{text}<br>换手少 %{x:.0%}，夏普差 %{y:.3f}<extra></extra>"}],{hovermode:"closest",xaxis:{tickformat:".0%",title:{text:"换手减少"}},yaxis:{title:{text:"夏普差"}},shapes:[{type:"line",xref:"paper",x0:0,x1:1,y0:0,y1:0,line:{color:css("--mut"),width:1}}]});
P("th",[{x:B.map(r=>r[9]),y:B.map(r=>r[5]),text:B.map(r=>r[0]),customdata:B.map(r=>r[2]+"："+r[3]),mode:"markers+text",textposition:"top center",marker:{size:10,color:css("--c0")},hovertemplate:"%{customdata}<br>年化 %{x:.1%}，夏普 %{y:.2f}<extra></extra>"}],{hovermode:"closest",xaxis:{tickformat:".0%",title:{text:"单独做的年化"}},yaxis:{title:{text:"夏普"}}})}
const H=["编号","阶段","方向","设置","结论","夏普","夏普差","p","Holm p","年化","回撤","换手","成本翻倍年化","2022年","备注"];let so=[6,-1];
function reg(){const q=$("#q").value.trim(),[c,s]=so,R=D.reg.filter(r=>!q||r.some(x=>String(x??"").includes(q))).sort((a,b)=>a[c]==null?1:b[c]==null?-1:(a[c]>b[c]?1:a[c]<b[c]?-1:0)*s);
$("#reg").innerHTML="<table><thead><tr>"+H.map((h,i)=>`<th data-i="${i}">${h}${i==c?(s>0?" ↑":" ↓"):""}</th>`).join("")+"</tr></thead><tbody>"+R.map(r=>"<tr>"+r.map((x,i)=>`<td class="${i==4?(x=="可靠改进"?"ok":x=="有研究价值"?"mid":""):""}">${x==null?"—":[9,10,12,13].includes(i)?pc(+x):i>=5&&i<=8?(+x).toFixed(3):i==11?(+x).toFixed(0):esc(x)}</td>`).join("")+"</tr>").join("")+"</tbody></table>";
document.querySelectorAll("#reg th").forEach(t=>t.onclick=()=>{const i=+t.dataset.i;so=[i,so[0]==i?-so[1]:-1];reg()})}
$("#q").oninput=reg;matchMedia("(prefers-color-scheme:dark)").addEventListener("change",draw);draw();reg();
</script></body></html>"""

if __name__ == "__main__":
    excel()
    dashboard()
    print("4 本 Excel、1 个看板")
