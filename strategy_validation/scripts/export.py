"""把结果做成 Excel 和可交互的网页看板。只读 results/ 和 Validation_Status.json。"""
import json

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from plotly.offline import get_plotlyjs

import engine as E

R, H = E.RES, E.HERE
csv = lambda p, **k: pd.read_csv(R / p, **k)
S = json.loads((H / "Validation_Status.json").read_text())
VS = ("A", "B", "C", "B+")
NAME = {"A": "A 半点整", "B": "B 六份", "C": "C 全合", "B+": "B+ 线上版", "QQQ 一直拿": "QQQ 一直拿着"}


def excel():
    acc = pd.concat([pd.DataFrame(S["验收"][v]).T.assign(版本=NAME[v]).rename_axis("指标").reset_index() for v in "ABC"])[["版本", "指标", "数值", "及格", "优秀", "结果", "说明"]]
    score = pd.DataFrame({NAME[v]: {k: x["得分"] if x["得分"] is not None else "未验证" for k, x in S["评分"][v]["分项"].items()} | {"已验证得分（满分 95）": S["评分"][v]["已验证得分"], "分档": S["评分"][v]["分档"]} for v in "ABC"}).rename_axis("项目").reset_index()
    status = pd.DataFrame(S["测试状态"]).T.rename_axis("测试").reset_index()
    met = csv("baseline/metrics.csv")
    met = met.rename(columns={met.columns[0]: "指标"} | NAME)
    for c in met.columns[1:]:
        met[c] = pd.to_numeric(met[c], errors="coerce").where(pd.to_numeric(met[c], errors="coerce").notna(), met[c])
    sheets = {
        "测试状态": status, "验收": acc, "评分": score, "50项指标": met, "修正步骤": csv("baseline/bridge_B.csv"), "复现": csv("baseline/reproduction.csv"),
        "每年收益": csv("baseline/yearly.csv"), "每月收益": csv("baseline/monthly.csv"), "最差窗口": csv("baseline/worst_windows.csv"),
        "样本外汇总": csv("walk_forward/summary.csv"), "样本外窗口_4年": csv("walk_forward/windows_按当年流程重挑_训练4年.csv"), "样本外窗口_1987起": csv("walk_forward/windows_按当年流程重挑_日线从1987年起.csv"), "封存期": csv("walk_forward/sealed_samples.csv"),
        "单参数": csv("parameter_sensitivity/single.csv"), "参数排名": csv("parameter_sensitivity/ranking.csv"), "双参数": csv("parameter_sensitivity/pairs.csv"), "67组": csv("parameter_sensitivity/configs67.csv"),
        "30时刻": csv("time_sensitivity/each_of_30.csv"), "份数": csv("time_sensitivity/by_count.csv"), "平移": csv("time_sensitivity/shift.csv"),
        "PBO": csv("overfitting/pbo.csv"), "DSR": csv("overfitting/dsr.csv"), "现实检验": csv("overfitting/reality_check.csv"), "置信区间": csv("overfitting/bootstrap_ci.csv"),
        "蒙特卡洛": csv("monte_carlo/all_scenarios.csv"), "历史危机": csv("stress_test/periods.csv"), "市场状态": csv("stress_test/regimes.csv"), "跳空冲击": csv("stress_test/gap_shocks.csv"), "压力重跑": csv("stress_test/scenario_runs.csv"), "2016前代理": csv("stress_test/proxy_before_2016.csv"),
        "去掉最好的单": csv("profit_concentration/removal.csv"), "利润占比": csv("profit_concentration/share.csv"), "分组": csv("profit_concentration/segments.csv"),
        "成本": csv("transaction_cost/cost_grid.csv"), "打平线": csv("transaction_cost/break_even.csv"), "容量": csv("transaction_cost/capacity.csv"), "税": csv("transaction_cost/tax.csv"),
        "分钟延迟": csv("execution_failure/minute_delay.csv"), "报价延迟": csv("execution_failure/quote_delay.csv"), "故障": csv("execution_failure/failures.csv"), "机器人故障": pd.DataFrame(json.loads((R / "execution_failure/bot_faults_next.json").read_text())),
        "版本对比": csv("portfolio_analysis/comparison.csv"), "配对重抽": csv("portfolio_analysis/paired_bootstrap.csv"), "相关": csv("portfolio_analysis/corr_pearson.csv"), "留一法": csv("portfolio_analysis/leave_out.csv"),
        "逐笔核对100": csv("engine_audit/manual_100_trades.csv"), "每日收益": csv("baseline/daily_returns.csv"), "B逐笔": csv("baseline/trades_B.csv"), "问题清单": pd.DataFrame(S["问题清单"]), "数据不足": pd.DataFrame(S["数据不足"]),
    }
    pct = ("年化", "收益", "回撤", "概率", "比例", "波动", "PBO", "DSR", "占", "胜率", "率")
    not_pct = ("夏普", "索提诺", "卡玛", "倍", "bp", "天数", "月数", "次数", "敞口", "基点", "资金", "金额", "滚动效率")
    with pd.ExcelWriter(H / "reports/Strategy_Validation_Results.xlsx", engine="openpyxl") as w:
        intro = pd.DataFrame({"说明": ["QQQ 日内突破加波段策略审计：全部结果", "A 半点整；B 六份（重点）；C 全合；B+ 是线上版（信号同 B，日内换 TQQQ，闲钱买 SGOV）", "带“原始”两个字的列是原回测，其余都是审计修正版，两者不要混用", "没写明的都是税前；2026 是年初至今，不是完整年份", "数字直接来自 strategy_validation/results/，没有手工改过", f"更新时间（UTC）：{S['更新时间']}"]})
        intro.to_excel(w, sheet_name="说明", index=False)
        for k, d in sheets.items():
            d = d.rename(columns={c: "" for c in d.columns if str(c).startswith("Unnamed")})
            d.to_excel(w, sheet_name=k, index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(ws.columns, 1):
                head = str(col[0].value or "")
                col[0].font, col[0].fill = Font(bold=True, color="0D3A70"), PatternFill("solid", fgColor="EAF2FC")
                col[0].alignment = Alignment(wrap_text=True, vertical="top")
                p = any(x in head for x in pct) and not any(x in head for x in not_pct)
                size = max(sum(2 if ord(ch) > 255 else 1 for ch in (f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value or ""))) for c in col[:60])
                ws.column_dimensions[get_column_letter(i)].width = min(max(size + 2, 9), 60)
                if len(col) > 1 and size > 58:
                    for c in col[1:]:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
                for c in col[1:]:
                    if isinstance(c.value, float):
                        c.number_format = "0.0%" if p else "#,##0.00" if abs(c.value) >= .01 else "0.0000"
        ws = w.book["50项指标"]
        for r in ws.iter_rows(min_row=2):
            k = str(r[0].value)
            for c in r[1:]:
                if isinstance(c.value, (int, float)):
                    c.number_format = "$#,##0" if any(x in k for x in ("资金", "费", "总额", "净额")) else "#,##0" if "次数" in k else "0.00" if any(x in k for x in ("月数", "小时", "交易日", "敞口", "上限", "换手", "Profit", "盈亏比", "偏度", "峰度")) or k in ("Sharpe", "Sortino", "Calmar") else "0.00%"
    return len(sheets) + 1


def data():
    D = csv("baseline/daily_returns.csv", index_col=0, parse_dates=True).fillna(0)
    cols = [*VS, "QQQ 一直拿"]
    nav = (1 + D[cols]).cumprod() * 1e4
    dd = nav / nav.cummax() - 1
    roll = csv("baseline/rolling.csv", index_col=0)
    wk = np.r_[np.arange(0, len(D), 3), len(D) - 1]
    ser = lambda d: {v: [None if pd.isna(x) else round(float(x), 5) for x in d[v].to_numpy()[wk]] for v in cols}
    rs = pd.DataFrame({v: roll[f"{v}·12月夏普"] for v in cols})
    y = csv("baseline/yearly.csv", index_col=0)
    mo = csv("baseline/monthly.csv", index_col=0, parse_dates=True)
    M = csv("baseline/metrics.csv", index_col=0)
    keep = ["CAGR", "税后年化", "最大收盘回撤", "最大盘中回撤", "Sharpe", "Sortino", "Calmar", "最长水下月数", "胜率", "Profit Factor", "最差单日", "最差完整年", "最终资金"]
    C, MC = csv("transaction_cost/cost_grid.csv", index_col=0), csv("monte_carlo/all_scenarios.csv", index_col=0)
    C = C[(C.类型 == "成本倍数") & (C.值 <= 5)]
    MC = MC[~MC.情景.str.contains("整股")]
    dl, one, rm = csv("execution_failure/minute_delay.csv", index_col=0), csv("time_sensitivity/each_of_30.csv"), csv("profit_concentration/removal.csv", index_col=0)
    per, tax = csv("stress_test/periods.csv", index_col=0), csv("transaction_cost/tax.csv")
    tax.columns = ["税", "版本", *tax.columns[2:]]
    rnd = {v: csv(f"parameter_sensitivity/random_local{s}.csv") for v, s in (("A", "_A"), ("B", ""), ("C", "_C"))}
    f = lambda x: [round(float(v), 5) for v in x]
    return {
        "name": NAME, "days": [str(d.date()) for d in D.index[wk]], "nav": ser(nav), "dd": ser(dd), "roll": ser(rs),
        "years": [str(i) for i in y.index], "yearly": {v: f(y[v]) for v in cols}, "months": [str(d.date())[:7] for d in mo.index], "monthly": {v: f(mo[v]) for v in cols},
        "metrics": {k: {v: float(M.loc[k, v]) for v in VS} for k in keep},
        "cost": {v: [f(C[C.版本 == v].值), f(C[C.版本 == v].年化)] for v in VS}, "delay": {v: [f(dl[dl.版本 == v].每单晚几分钟), f(dl[dl.版本 == v].年化)] for v in "ABC"},
        "times": [[f"10:{i:02d}" for i in range(30)], f(one.年化)],
        "mc": {v: {s: g.set_index("年数")[["期末资金·P5", "期末资金·P50", "期末资金·P95", "年化·P50", "最大回撤·P50", "最大回撤·P95", "期末亏本概率"]].T.to_dict("list") | {"y": [int(i) for i in g.年数]} for s, g in MC[MC.版本 == v].groupby("情景", sort=False)} for v in VS},
        "remove": {v: [g.情形.tolist(), f(g.年化)] for v, g in rm.groupby("版本")},
        "stress": {v: [g.时期.tolist(), f(g.收益), f(g.最大回撤)] for v, g in per.groupby("版本")},
        "tax": {v: [g.税.tolist(), f(g.税后年化)] for v, g in tax.groupby("版本")},
        "scatter": {v: [f(d.最大回撤.iloc[:1500]), f(d.年化.iloc[:1500])] for v, d in rnd.items()},
        "score": S["评分"], "accept": S["验收"], "status": S["测试状态"], "findings": S["问题清单"], "missing": S["数据不足"], "updated": S["更新时间"],
    }


HTML = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>策略审计看板</title>
<style>
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--mut:#5f5e5a;--line:#e1e0d9;--A:#2a78d6;--B:#eb6834;--C:#1baf7a;--P:#4a3aa7;--Q:#8a8983;--good:#006300;--bad:#c22f30;--warn:#8a5a00}
@media(prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--ink:#fff;--mut:#c3c2b7;--line:#2c2c2a;--A:#3987e5;--B:#d95926;--C:#199e70;--P:#9085e9;--Q:#898781;--good:#0ca30c;--bad:#ff7b7b;--warn:#fab219}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"PingFang SC","Microsoft YaHei","WenQuanYi Zen Hei",sans-serif}
main{max-width:1180px;margin:auto;padding:20px 16px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 10px}p{margin:4px 0 10px;color:var(--mut)}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
.bar label{cursor:pointer;display:inline-flex;gap:6px;align-items:center;min-height:32px}.bar i{width:12px;height:12px;border-radius:3px}
select,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}.kpi div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.kpi b{display:block;font-size:23px;font-weight:600}.kpi span{color:var(--mut);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:14px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}.card h3{margin:0;font-size:15.5px}.card p{font-size:13px;margin:2px 0 4px}.plot{height:330px}
.tw{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}table{border-collapse:collapse;width:100%;min-width:700px;font-size:13.5px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--mut);font-weight:600;white-space:nowrap}td:first-child{min-width:110px}
.PASS,.EXCELLENT{color:var(--good);font-weight:600}.FAIL,.High{color:var(--bad);font-weight:600}.WARNING,.PENDING,.INSUFFICIENT,.Medium{color:var(--warn);font-weight:600}
</style><body><main>
<h1>策略审计看板</h1><p>QQQ 日内突破加波段。2016-02-01 至 2026-12-22，本金 1 万美元，审计修正版，没写明的都是税前。<b>建议：冻结策略，继续模拟盘，先不上真钱。</b></p>
<div class="bar" id="bar"><span>主看版本 <select id="main" aria-label="主看版本"></select></span><span id="boxes" style="display:contents"></span><span>蒙特卡洛情景 <select id="sc" aria-label="蒙特卡洛情景" style="max-width:260px"></select></span></div>
<div class="kpi" id="kpi"></div>
<h2>历史表现</h2><div class="grid" id="g1"></div>
<h2>稳不稳</h2><div class="grid" id="g2"></div>
<h2>以后可能怎样</h2><p>条件是“未来像过去”，或按所选情景变差。不是预测。</p><div class="grid" id="g3"></div>
<h2>验收：<span class="vn"></span></h2><div class="tw" id="acc"></div>
<h2>各项测试</h2><div class="tw" id="st"></div>
<h2>主要指标</h2><div class="tw" id="met"></div>
<h2>每年收益</h2><div class="tw" id="yr"></div>
<h2>发现的问题</h2><div class="tw" id="fd"></div>
<h2>没有数据、没法测的</h2><div class="tw" id="ms"></div>
</main><script>__PLOTLY__</script><script>
const D=__DATA__,ALL=["A","B","C","B+","QQQ 一直拿"],CSSV={A:"--A",B:"--B",C:"--C","B+":"--P","QQQ 一直拿":"--Q"},$=s=>document.querySelector(s),
css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim(),col=v=>css(CSSV[v]),pc=(x,d=1)=>x==null?"—":(x*100).toFixed(d)+"%",usd=x=>"$"+Math.round(x).toLocaleString("en-US");
let main="B",on=new Set(["A","B","C","QQQ 一直拿"]),sc=Object.keys(D.mc.B)[0];
$("#main").innerHTML=["A","B","C","B+"].map(v=>`<option value="${v}" ${v==main?"selected":""}>${D.name[v]}</option>`).join("");
$("#sc").innerHTML=Object.keys(D.mc.B).map(s=>`<option>${s}</option>`).join("");
$("#boxes").innerHTML=ALL.map(v=>`<label><input type="checkbox" value="${v}" ${on.has(v)?"checked":""}><i style="background:var(${CSSV[v]})"></i>${D.name[v]}</label>`).join("");
const cards={g1:[["nav","净值","1 万美元变成多少（对数刻度，斜率就是赚钱速度）"],["dd","离最高点跌了多少",""],["yearly","每年收益","2026 是年初至今"],["roll","滚动一年夏普","每承担一份波动换来多少收益，虚线是及格线 1.2"],["month","每月收益","只看主看版本"],["stress","遇到大事时","只看主看版本和 QQQ"]],
g2:[["cost","成本变成几倍，年化剩多少","现在按 1 倍算"],["delay","每单都晚几分钟成交","B+ 没单独测，信号和 B 一样"],["times","30 个看盘时刻各跑一遍","橙色是现在用的 6 个"],["scatter","参数在 ±50% 内随便改","每点一组参数；B+ 用 B 的"],["remove","去掉最赚的单","只看主看版本"],["score","评分","每项占满分的比例；B+ 用 B 的"]],
g3:[["mc","1 万美元拿几年","中位，以及十次里九次会落在的范围"],["mcdd","期间最大回撤","中位和不利时（20 次里最差那次）"],["tax","交完税剩多少","联邦税率不同，每年到手的年化；另加弗吉尼亚 5.75%"]]};
for(const g in cards)$("#"+g).innerHTML=cards[g].map(([k,t,p])=>`<div class="card"><h3>${t}</h3><p>${p}</p><div class="plot" id="p-${k}" role="img" aria-label="${t}"></div></div>`).join("");
const lay=(o={})=>{const ink=css("--mut"),ln=css("--line"),ax={gridcolor:ln,zerolinecolor:ln,linecolor:ln,automargin:true};return Object.assign({margin:{l:52,r:14,t:8,b:36},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:ink,size:12},hovermode:"x unified",hoverlabel:{bgcolor:css("--card"),font:{color:css("--ink")}},showlegend:false,bargap:.25,dragmode:false},o,{xaxis:Object.assign({},ax,o.xaxis),yaxis:Object.assign({},ax,o.yaxis)})},
draw=(k,t,l)=>Plotly.react("p-"+k,t,lay(l),{responsive:true,displayModeBar:false}),P={tickformat:".0%"},
line=(d,f)=>[...ALL].filter(v=>on.has(v)&&d[v]).map(v=>({x:D.days,y:d[v],name:D.name[v],mode:"lines",line:{color:col(v),width:v==main?2.4:1.6},hovertemplate:f})),
hb=(k,y,x,c,l={})=>draw(k,[{type:"bar",orientation:"h",y:y,x:x,marker:{color:c},text:x.map(v=>pc(v)),textposition:"auto",hovertemplate:"%{y}：%{x:.1%}<extra></extra>"}],Object.assign({hovermode:"closest",xaxis:P,yaxis:{autorange:"reversed"}},l));
function table(id,h,r){$(id).innerHTML="<table><thead><tr>"+h.map(x=>`<th>${x}</th>`).join("")+"</tr></thead><tbody>"+r.map(q=>"<tr>"+q.map(x=>{const w=String(x).split(" ")[0];return `<td class="${/^(PASS|EXCELLENT|FAIL|WARNING|PENDING|INSUFFICIENT|High|Medium)$/.test(w)?w:""}">${x}</td>`}).join("")+"</tr>").join("")+"</tbody></table>"}
const fm=(k,x)=>k=="最终资金"?usd(x):["Sharpe","Sortino","Calmar","Profit Factor"].includes(k)?x.toFixed(2):k.includes("月数")?x.toFixed(1)+" 个月":pc(x);
function render(){const b=main=="B+"?"B":main,m=D.metrics;
document.querySelectorAll(".vn").forEach(e=>e.textContent=D.name[b]);
$("#kpi").innerHTML=[["税前年化",pc(m.CAGR[main])],["税后年化（联邦 24%）",pc(m["税后年化"][main])],["最大回撤",pc(m["最大收盘回撤"][main])],["夏普",m.Sharpe[main].toFixed(2)],["1 万变成",usd(m["最终资金"][main])],["已验证得分"+(main=="B+"?"（B）":""),D.score[b]["已验证得分"]+" / 95"]].map(([a,x])=>`<div><span>${a}</span><b>${x}</b></div>`).join("");
draw("nav",line(D.nav,"$%{y:,.0f}"),{yaxis:{type:"log",tickformat:"$,.0f",tickvals:[5e3,1e4,2e4,5e4,1e5,2e5]}});draw("dd",line(D.dd,"%{y:.1%}"),{yaxis:P});
draw("roll",line(D.roll,"%{y:.2f}"),{shapes:[{type:"line",xref:"paper",x0:0,x1:1,y0:1.2,y1:1.2,line:{color:css("--mut"),dash:"dash",width:1}}]});
draw("yearly",ALL.filter(v=>on.has(v)).map(v=>({type:"bar",x:D.years,y:D.yearly[v],name:D.name[v],marker:{color:col(v)},hovertemplate:"%{y:.1%}"})),{yaxis:P,xaxis:{type:"category"}});
draw("month",[{type:"bar",x:D.months,y:D.monthly[main],name:D.name[main],marker:{color:col(main)},hovertemplate:"%{y:.1%}"}],{yaxis:P});
const sv=D.stress[main]?main:"B";draw("stress",[sv,"QQQ 一直拿"].map(v=>({type:"bar",orientation:"h",y:D.stress[v][0],x:D.stress[v][1],name:D.name[v],marker:{color:col(v)},hovertemplate:"%{x:.1%}"})),{hovermode:"y unified",xaxis:P,yaxis:{autorange:"reversed"}});
const xy=(k,l)=>draw(k,Object.keys(D[k]).filter(v=>on.has(v)||v==main).map(v=>({x:D[k][v][0],y:D[k][v][1],name:D.name[v],mode:"lines+markers",line:{color:col(v),width:2},marker:{size:8},hovertemplate:"%{y:.1%}"})),{yaxis:P,xaxis:{title:{text:l}}});xy("cost","成本倍数");xy("delay","晚几分钟");
draw("times",[{type:"bar",x:D.times[0],y:D.times[1],marker:{color:D.times[0].map((_,i)=>i%5?css("--Q"):css("--B"))},hovertemplate:"%{y:.1%}<extra></extra>"}],{yaxis:P,xaxis:{type:"category",nticks:6}});
draw("scatter",[{x:D.scatter[b][0],y:D.scatter[b][1],mode:"markers",marker:{size:8,color:col(b),opacity:.28},hovertemplate:"回撤 %{x:.1%}，年化 %{y:.1%}<extra></extra>"},{x:[m["最大收盘回撤"][b]],y:[m.CAGR[b]],mode:"markers+text",text:["现在"],textposition:"top center",marker:{size:13,color:css("--ink"),line:{color:css("--card"),width:2}},hovertemplate:"现在：回撤 %{x:.1%}，年化 %{y:.1%}<extra></extra>"}],{hovermode:"closest",xaxis:Object.assign({title:{text:"最大回撤"}},P),yaxis:Object.assign({title:{text:"年化"}},P)});
const rv=D.remove[main]?main:"B",ri=D.remove[rv][0].map((s,i)=>[s,D.remove[rv][1][i]]).filter(([s])=>/原样|1 笔|10 笔|20 笔$|0\.5%|1\.0%|1 天|1 个月|1 年|2 年/.test(s)&&!s.includes("最亏")).map(([s,v])=>[s.replace(/（.*/,""),v]);hb("remove",ri.map(x=>x[0]),ri.map(x=>x[1]),ri.map(x=>x[1]<0?css("--bad"):col(rv)));
const sk=Object.entries(D.score[b]["分项"]).filter(x=>x[1]["得分"]!=null);hb("score",sk.map(x=>x[0].replace(/\(.*/,"")),sk.map(x=>x[1]["得分"]/x[1]["满分"]),col(b),{xaxis:{tickformat:".0%",range:[0,1]}});
const mcv=D.mc[main][sc],yy=mcv.y.map(y=>y+" 年"),row=n=>mcv.y.map((_,j)=>mcv.v[n][j]);
draw("mc",[{x:yy,y:row(1),mode:"markers+text",marker:{size:12,color:col(main)},text:row(1).map(usd),textposition:"middle right",error_y:{type:"data",symmetric:false,array:row(2).map((v,j)=>v-row(1)[j]),arrayminus:row(0).map((v,j)=>row(1)[j]-v),color:col(main),thickness:2,width:8},customdata:row(0).map((v,j)=>[usd(v),usd(row(2)[j]),pc(row(6)[j])]),hovertemplate:"中位 $%{y:,.0f}<br>九成落在 %{customdata[0]} – %{customdata[1]}<br>亏本概率 %{customdata[2]}<extra></extra>"}],{hovermode:"closest",yaxis:{type:"log",tickformat:"$,.0f",tickvals:[5e3,1e4,2e4,5e4,1e5,2e5]},xaxis:{type:"category",range:[-.4,3.7]}});
draw("mcdd",[["中位",4,.45],["不利",5,1]].map(([n,j,o])=>({type:"bar",x:yy,y:row(j),name:n,marker:{color:col(main),opacity:o},text:row(j).map(v=>n+" "+pc(v,0)),textposition:"outside",hovertemplate:n+" %{y:.1%}<extra></extra>"})),{yaxis:Object.assign({rangemode:"tozero"},P),xaxis:{type:"category"}});
draw("tax",[main,"QQQ 拿到底再卖"].map(v=>({type:"bar",x:D.tax[v][0],y:D.tax[v][1],name:D.name[v]||"QQQ 拿到最后才卖",marker:{color:v==main?col(main):css("--Q")},text:D.tax[v][1].map(x=>pc(x)),textposition:"outside",hovertemplate:"%{y:.1%}"})),{yaxis:P,xaxis:{type:"category"},showlegend:true,legend:{orientation:"h",y:1.12}});
table("#acc",["指标","实际","及格线","优秀线","结果","说明"],Object.entries(D.accept[b]).map(([k,x])=>{const f=v=>/泄漏|重复|错误/.test(k)?v:["Sharpe","Sortino","Calmar"].includes(k)?v.toFixed(2):k.includes("月数")?v.toFixed(1):pc(v);return [k,f(x["数值"]),f(x["及格"]),f(x["优秀"]),x["结果"],x["说明"]]}));
table("#met",["指标",...["A","B","C","B+"].map(v=>D.name[v])],Object.entries(D.metrics).map(([k,x])=>[k,...["A","B","C","B+"].map(v=>fm(k,x[v]))]));
table("#yr",["年份",...ALL.map(v=>D.name[v])],D.years.map((y,j)=>[y.replace("YTD"," 至今"),...ALL.map(v=>pc(D.yearly[v][j]))]))}
table("#st",["测试","结果","说明"],Object.entries(D.status).map(([k,x])=>[k,x["结果"],x["说明"]]));
table("#fd",["编号","严重度","问题","影响","处理","状态"],D.findings.map(x=>["编号","严重度","问题","影响","处理","状态"].map(k=>x[k])));
table("#ms",["项目","标签","原因","替代","解决"],D.missing.map(x=>Object.values(x)));
$("#main").onchange=e=>{main=e.target.value;on.add(main);document.querySelectorAll("#boxes input").forEach(i=>i.checked=on.has(i.value));render()};$("#sc").onchange=e=>{sc=e.target.value;render()};
$("#boxes").onchange=e=>{e.target.checked?on.add(e.target.value):on.delete(e.target.value);render()};matchMedia("(prefers-color-scheme:dark)").addEventListener("change",render);render();
</script></body></html>"""


def dashboard():
    d = data()
    for v in d["mc"]:
        for s, x in d["mc"][v].items():
            y = x.pop("y")
            d["mc"][v][s] = {"y": y, "v": [[round(float(x[y[i]][j]), 4) for i in range(len(y))] for j in range(7)]}
    (H / "reports/Strategy_Validation_Dashboard.html").write_text(HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(d, ensure_ascii=False).replace("</", "<\\/")))


if __name__ == "__main__":
    print("Excel", excel(), "张表")
    dashboard()
    print("看板", round((H / "reports/Strategy_Validation_Dashboard.html").stat().st_size / 1e6, 1), "MB")
