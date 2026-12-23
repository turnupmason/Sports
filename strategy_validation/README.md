# 策略验证

独立审计，不改原策略。标准先冻结（`configs/config.json`），再跑测试。

- 先看 `reports/Executive_Summary_CN.md`，全文是 `reports/Strategy_Validation_Report_CN.pdf`。
- `reports/Strategy_Validation_Dashboard.html` 用浏览器打开，可以切换版本。
- `reports/Strategy_Validation_Results.xlsx` 是全部数字；`reports/Audit_Findings.md` 是问题清单；`Validation_Status.json` 给程序读。
- 重跑：`python3 run_all_tests.py`，说明见 `Reproduction_Guide.md`。
- 每天对账：见 `forward_testing/README.md`。

**更正（2026-12-23）**：本目录报告里“没有未来数据泄漏”的说法不对，15:51 的波段仓位用到了 15:59 的盈亏；TQQQ 滑点也多收了两倍。更正和最新数字见 `../strategy_research_phase2/`，这里的文件按原样保留。
