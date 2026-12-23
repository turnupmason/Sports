"""交付前检查：文件齐全、PDF 有字有图、Excel 能开、报告数字和原始结果一致、版本没混。任何一条不过就报错退出。"""
import json
import re
import subprocess

import openpyxl
import pandas as pd

import engine as E
from common import cagr, drawdown

H, R, D = E.HERE, E.RES, E.HERE / "reports"
bad = []


def check(name, ok, note=""):
    print("过" if ok else "不过", name, note)
    ok or bad.append(name)


need = ["README.md", "Reproduction_Guide.md", "Validation_Status.json", "requirements.txt", "run_all_tests.py", "forward_testing/README.md", *[f"reports/{x}" for x in ("Strategy_Validation_Report_CN.pdf", "Strategy_Validation_Report_CN.md", "Strategy_Validation_Results.xlsx", "Strategy_Validation_Dashboard.html", "Executive_Summary_CN.md", "Audit_Findings.md")]]
check("交付文件齐全", all((H / x).stat().st_size > 100 if (H / x).exists() else False for x in need), str([x for x in need if not (H / x).exists()]))
check("40 张图", len(list((H / "charts").glob("*.png"))) == 40)
pdf = str(D / "Strategy_Validation_Report_CN.pdf")
text = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
md = (D / "Strategy_Validation_Report_CN.md").read_text()
check("PDF 有 22 章", all(re.search(rf"^\s*{i}\. ?\S", text, re.M) for i in range(1, 23)), f"{text.count(chr(12))} 页")
imgs = subprocess.run(["pdfimages", "-list", pdf], capture_output=True, text=True).stdout
check("PDF 图都在", len({l.split()[10] for l in imgs.splitlines()[2:] if l.split()[2] == "image"}) >= 40)
check("PDF 中文没变方块", "□" not in text and "\ufffd" not in text and len(re.findall(r"[\u4e00-\u9fff]", text)) > 15000)
check("报告引用的图都存在", all((D / x).exists() for x in re.findall(r"\]\((\.\./charts/[^)]+)\)", md)))
check("报告没有空值", not re.search(r"\bnan\b|\bNone\b|NaN", md))
wb = openpyxl.load_workbook(D / "Strategy_Validation_Results.xlsx", read_only=True)
check("Excel 能开、每张表都有内容", all(ws.max_row > 1 for ws in wb.worksheets), f"{len(wb.sheetnames)} 张表")

# 从每日收益重新算一遍，对报告、状态文件、Excel
daily = pd.read_csv(R / "baseline/daily_returns.csv", index_col=0)
S = json.loads((H / "Validation_Status.json").read_text())
met = pd.read_csv(R / "baseline/metrics.csv", index_col=0)
xl = pd.read_excel(D / "Strategy_Validation_Results.xlsx", sheet_name="50项指标", index_col=0)
names = {"A": "A 半点整", "B": "B 六份", "C": "C 全合", "B+": "B+ 线上版"}
row = next(l for l in md.splitlines() if l.startswith("| CAGR |"))
for i, v in enumerate(names):
    r = daily[v].dropna()
    c, dd = cagr(r), drawdown(r).max()
    check(f"{v} 年化、回撤：重算和结果文件一致", abs(c - float(met.loc["CAGR", v])) < 1e-6 and abs(dd - float(met.loc["最大收盘回撤", v])) < 1e-6, f"{c:.4%} {dd:.4%}")
    check(f"{v} 报告表和 Excel 用的是同一个数", f"{c:.2%}" == row.split("|")[i + 2].strip() and abs(float(xl.loc["CAGR", names[v]]) - c) < 1e-9)
    if v in S["验收"]:
        check(f"{v} 状态文件夏普一致", abs(S["验收"][v]["Sharpe"]["数值"] - float(met.loc["Sharpe", v])) < 1e-9)
check("评分加起来对得上", all(abs(sum(x["得分"] or 0 for x in S["评分"][v]["分项"].values()) - S["评分"][v]["已验证得分"]) < .06 for v in "ABC"))
rep = pd.read_csv(R / "baseline/reproduction.csv", index_col=0)
check("原始数字没被修正版覆盖", rep.一致.all() and abs(rep.loc["B", "税前年化·复现"] - .2311) < 1e-3)
check("没有密钥", not subprocess.run(["grep", "-rlE", "PK[A-Z0-9]{18}|APCA-API-[A-Z]", str(H), "--include=*.py", "--include=*.json", "--include=*.md", "--include=*.html", "--include=*.csv"], capture_output=True, text=True).stdout)
assert not bad, bad
