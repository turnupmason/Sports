"""输入输出清单.csv（谁读什么、谁写什么、大小、指纹）、复核_全部结果.xlsx、逐日逐单明细.zip。约 15 秒。"""
import hashlib
import re
import zipfile

import pandas as pd

from boot import HERE, OUT, ROOT

NOTE = {"main_table": "主表：和各种拿法比", "main_pairs": "两两相减和区间", "main_scenarios": "引擎改正前后和情景", "fallback_34": "34 次回退逐笔", "stuck_overnight": "日内仓平不掉的隔夜损失", "order_states": "订单终态汇总", "borrow_sensitivity": "借券费敏感性", "cap_methods": "三种限仓办法", "long_swing": "波段规则 1987 年起",
        "quote_quality": "两列报价的缺失和年龄", "cost_weights": "成本三种加权", "cost_restated": "早期报价按新标准重算", "cost_sensitivity": "换成本口径后的年化", "tests_general": "G1 G2 G3 A2G 全部口径", "verdict_general": "按登记标准的结论", "four_questions": "四个问题", "per_etf": "43 只逐只", "direction_tests": "方向有没有看对", "frozen_t16": "冻结 A2 逐年逐类", "tests_exec": "两个执行检验", "tests_all22": "22 个正式检验一起修正",
        "lookahead": "偷看检查 54 种", "late_open": "开盘晚成交", "split_checks": "拆并股", "port_tables": "17 个组合三张表", "port_contrib": "收益和风险各占多少", "h_table": "H18 H19 H20", "h_pairs": "H 组配对", "gold_two_things": "黄金两种做法", "iex_effect": "行情来源的影响", "iex_signal_diff": "信号不同的比例", "iex_by_year": "逐年", "forward_1223_rebuild": "12-23 逐时刻归因", "forward_days": "每天算哪一类", "forward_day_counts": "六种天数",
        "risk_tests_c": "风控新加的场景", "power": "要多少天", "dsr_sensitivity": "运气检验敏感性", "tax_full": "全程税后", "tax_compare": "新旧税表对照", "tax_yearly": "逐年交税", "tax_rolling": "按月换起点税后", "mc": "五年路径", "mc_pairs": "五年路径两两比", "missing_data": "缺数据的项目", "test_results": "测试逐条"}


def main():
    w = pd.ExcelWriter(HERE / "复核_全部结果.xlsx", engine="openpyxl")
    pd.DataFrame([(v[:28], k + ".csv") for k, v in NOTE.items()], columns=["表", "来自 results/"]).to_excel(w, sheet_name="目录", index=False)
    for k, v in NOTE.items():
        d = pd.read_csv(OUT / f"{k}.csv")
        name = re.sub(r"[\\/*?:\[\]]", " ", v)[:28]
        d.to_excel(w, sheet_name=name, index=False, freeze_panes=(1, 1))
        for i, c in enumerate(d.columns):
            w.sheets[name].column_dimensions[w.sheets[name].cell(1, i + 1).column_letter].width = min(max(len(str(c)) * 2, *(len(str(x)) for x in d[c].head(30)), 9) + 1, 46)
    w.close()
    with zipfile.ZipFile(HERE / "逐日逐单明细.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f, n in (("main_daily", "逐日收益_主版本和各种拿法"), ("main_ledger", "逐日账本_净值费用敞口"), ("main_orders", "逐单_主版本全部单子"), ("cost_orders", "逐单_成本拆分"), ("h_daily", "逐日收益_H18H19H20"), ("port_daily", "逐日收益_17个组合"), ("cost_daily", "逐日收益_各种成本口径")):
            z.writestr(n + ".csv", "\ufeff" + pd.read_parquet(OUT / f"{f}.parquet").to_csv(index=not f.endswith("orders"), float_format="%.8g"))
    src = {p.name: p.read_text(encoding="utf-8") for p in [*HERE.glob("*.py"), *HERE.glob("tests/*.py")]}
    who = lambda s, me: "、".join(n for n, t in src.items() if s in t and n not in (me, "manifest.py"))
    rows = [("输入", str(f.relative_to(ROOT)), "行情缓存，不进仓库" if "cache/" in str(f) else "第三阶段原文件，只读", f) for f in [*sorted((ROOT / "cache/us").glob("phase3_*")), ROOT / "strategy_research_phase3/configs/cost_model.json", ROOT / "strategy_research_phase3/configs/acceptance.json", ROOT / "strategy_research_phase3/Raw_Results/versions_daily.parquet", ROOT / "strategy_research_phase3/Raw_Results/c2_daily.parquet"] if f.is_file()]
    out = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in str(p) and ".pytest_cache" not in str(p) and p.name != "输入输出清单.csv"]
    rows += [("输出" if p.suffix in (".csv", ".parquet", ".pdf", ".md", ".html", ".xlsx", ".zip", ".png") else "代码和配置", str(p.relative_to(ROOT)), NOTE.get(p.stem, "") or ("提到它的脚本：" + who(p.stem, p.name) if who(p.stem, p.name) else ""), p) for p in sorted(out)]
    pd.DataFrame([(a, b, c, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for a, b, c, p in rows], columns=["类", "文件", "说明", "字节", "sha256"]).to_csv(HERE / "输入输出清单.csv", index=False, encoding="utf-8-sig")
    print(len(rows), "个文件")


if __name__ == "__main__":
    main()
