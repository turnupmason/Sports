# 第三阶段纠错与独立复核

先看 `一页结论.pdf`，再开 `Phase3_复核看板.html`（一个文件，断网也能开），细节在 `复核报告.pdf`。

| 文件 | 是什么 |
|---|---|
| `一页结论.pdf`、`.md` | 推翻了什么、还信什么、为什么、缺什么 |
| `复核报告.pdf`、`.md` | 12 项逐项结果，每节末尾写了表名 |
| `Phase3_复核看板.html` | 选时段、换拿法、导出逐日数据 |
| `复核_全部结果.xlsx` | 所有结果表，第一页是目录；成本、税都在里面 |
| `逐日逐单明细.zip` | 逐日收益、逐日账本、逐单明细、逐单成本（不进仓库，`python3 manifest.py` 生成） |
| `engine3.diff` | 成交引擎和原版的差异 |
| `results/test_results.csv` | 测试逐条结果 |
| `results/missing_data.csv` | 还缺的数据 |
| `输入输出清单.csv` | 每个文件是谁算的、大小、指纹 |

## 怎么重跑

    bash run_all.sh         # 用已有行情缓存，约 10 分钟
    bash run_all.sh 取数     # 没有缓存时，先取只读行情，另需约 30 分钟

单独跑一项：`python3 r_cost.py`、`python3 r_main.py` 等，每个脚本第一行写了它管第几项、要多久。
只跑测试：`python3 run_tests.py`。只核对原始文件没动：`python3 originals.py verify`。

需要 Python 3.13（numpy、pandas、numba、matplotlib、markdown、openpyxl、pytest）、Node 和 Playwright（只用来出 PDF）。种子固定在 `config/review.json`。

## 边界

- 原来三个阶段的目录一个字没改；新东西都在这里。
- 只读历史行情，没有下单，没有碰账户，13 条风控开关仍是 `confirmed=false`。
- 行情原文留在 `cache/us/`，不进仓库。例外是 `results/fallback_34.csv` 里 34 次回退当时的买一卖一，用来当证据。
- `forward_status.py` 只是写好、测过的记录工具，没有接到正在跑的机器人上。
