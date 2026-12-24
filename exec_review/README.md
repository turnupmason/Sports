# 可执行性复核（2026-12-24）

先看 `一页结论.pdf`，再看 `复核报告.pdf`。

| 想看什么 | 文件 |
|---|---|
| 事先写死的场景和标准 | `config/登记.json`，指纹 `config/指纹.json` |
| 每张表 | `results/*.csv`，合在 `可执行性_全部结果.xlsx` |
| 逐日、逐单 | `逐日逐单明细.zip`（不进仓库，`python3 scripts/pack.py` 重新出） |
| 43 只 ETF 的逐日收益、费用、利率 | `export/43只ETF逐日.zip` |
| 引擎改了什么 | `scripts/engine_x.diff`（对 `phase3_review/engine_fix.py`） |
| 第二版记录程序（2026-12-23 已启用，2026-12-28 起记） | `forward/recorder.py`、`recorder.diff`、`enable.sh`、`disable.sh` |
| 测试 | `tests/`，逐条结果 `results/测试结果.csv` |
| 每个文件的指纹 | `输入输出清单.csv`，依赖版本 `config/环境.json` |

重跑：`bash exec_review/run_all.sh`。没有行情缓存先 `bash exec_review/run_all.sh 取数`。

原始报价和逐笔成交不进仓库，只放由它们算出的成本。这里的程序都不下单。
