"""看板：data＋calc.js＋结论表 → Phase3_复核看板.html（一个文件，断网也能开）。约 5 秒。"""
import json
import re
from html import escape

import numpy as np
import pandas as pd

import boot
from boot import HERE, M, OUT
from words import HOME, T, pct

D = pd.read_parquet(OUT / "main_daily.parquet")
S = pd.read_parquet(boot.RAW3 / "versions_daily.parquet")
h = pd.read_parquet(OUT / "h_daily.parquet")
# 颜色 1–8 给主角，灰色 0 给其余；同色靠虚实分开，每条线旁边都有名字
LINES = [("A2", D["A2"], 1, ""), ("B+", D["B+"], 2, ""), ("七成A2", D["七成A2"], 3, ""), ("A2用QQQ", D["A2用QQQ"], 1, "a"), ("H18 七成A2＋30%GLD（探索）", h.filter(like="H18").iloc[:, 0], 3, "a"), ("H20 七成A2＋15%GLD＋15%IEF（探索）", h.filter(like="H20").iloc[:, 0], 3, "b"),
         ("一直拿 QQQ", D["一直拿 QQQ"], 8, ""), ("一直拿 SPY", D["一直拿 SPY"], 7, ""), ("六成标普＋四成中期国债", D["六成标普＋四成中期国债"], 6, ""), ("三分之二 QQQ＋短债", D["三分之二 QQQ＋短债"], 8, "a"), ("40% QQQ＋短债（和 A2 跌得一样深）", D.filter(like="40% QQQ").iloc[:, 0], 8, "b"), ("只放三个月国债（SGOV）", D.filter(like="SGOV").iloc[:, 0], 0, ""), ("原版 A2（没修引擎，对数用）", S["A2（TQQQ＋短债）"], 0, "a")]
ix = D.index
data = {"dates": [str(d.date()) for d in ix], "rf": M.riskfree().reindex(ix).round(9).tolist(), "start": ["A2", "七成A2", "一直拿 QQQ", "一直拿 SPY", "六成标普＋四成中期国债"],
        "series": [{"name": n, "color": c, "dash": d, "r": r.reindex(ix).fillna(0).round(9).tolist()} for n, r, c, d in LINES]}
home = "".join(f'<div class="card"><h3>{t}</h3><ul>{"".join(f"<li>{x}</li>" for x in xs)}</ul></div>' for t, xs in HOME())


def tab(title, note, df, src, op=False):
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df)
    body = "".join("<tr>" + "".join(f'<td class="{"t" if isinstance(x, str) and len(x) > 14 else ""}">{escape(str(x))}</td>' for x in r) + "</tr>" for r in df.itertuples(index=False))
    return f'<details{" open" if op else ""}><summary>{title}</summary><p class="sub">{note}</p><div class="card wrap"><table><tr>{head}</tr>{body}</table></div><p class="src">来源：{src}</p></details>'


tables = "<h2>其余各项结果</h2>" + "".join(tab(*x) for x in T())
t = (HERE / "dashboard/template.html").read_text(encoding="utf-8")
meta = f"研究样本 {data['dates'][0]} 到 {data['dates'][-1]}，{len(ix):,} 个交易日。历史回测，不是实盘成绩，也不保证以后。只看修正后的引擎；没下单、没碰账户。"
for k, v in {"__META__": meta, "__HOME__": home, "__TABLES__": tables, "__CALC__": re.sub(r"\nif \(typeof module.*", "", (HERE / "dashboard/calc.js").read_text(encoding="utf-8")), "__DATA__": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}.items():
    t = t.replace(k, v)
f = HERE / "Phase3_复核看板.html"
f.write_text(t, encoding="utf-8")
print(f, f"{f.stat().st_size / 1e6:.1f} MB")
