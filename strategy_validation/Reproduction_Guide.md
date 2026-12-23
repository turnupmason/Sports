# 复现说明

## 准备

- Python 3.13，`pip install -r strategy_validation/requirements.txt`；生成 PDF 要 Node 和 Playwright 的 Chromium，检查 PDF 要 poppler（`pdftotext`、`pdfimages`）；中文字体用文泉驿正黑。
- 原始行情不进仓库（券商不许转发）。先放好模拟盘密钥文件 `cache/alpaca.curl`，再跑 `python3 strategy_validation/scripts/fetch.py` 把 QQQ、TQQQ、SPY 分钟线和分红取下来。指数和利率日线由原来的研究脚本取，在 `cache/long/`。
- 数据哈希在 `frozen_strategy/manifest.json`，对得上才会得到完全一样的数字。券商偶尔会修正旧行情，差几个万分点属于正常。

## 跑

```
python3 strategy_validation/run_all_tests.py          # 全部，约 1.5 小时（4 核），中断后再跑会接着来
python3 strategy_validation/run_all_tests.py 10 01    # 只跑某几项
python3 strategy_validation/run_all_tests.py --force  # 全部重来
```

编号：00 基准，01–12 对应报告里的测试，20 报价抽样，30 冻结清单，31 评分，41–46 图，50 Excel 和看板，60 报告，70 完整性检查。

单独的检查：

```
python3 strategy_validation/audit/independent_replay.py       # 独立审计员重写的账本
python3 strategy_validation/audit/test_replay_matches_bot.py  # 和机器人的信号逐点对
python3 strategy_validation/tests/test_bot_faults.py . next   # 给机器人注入故障
```

## 约定

- 随机种子 20261223。标准和评分公式在 `configs/config.json`，先于全部测试提交。
- `checkpoints/` 是中间结果，可以删，会重算。
- 原策略文件在仓库根目录，没有改过；审计用的是 `scripts/engine.py`。
