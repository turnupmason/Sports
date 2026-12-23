# 复现说明

```bash
cd strategy_research_phase2
pip install -r ../strategy_validation/requirements.txt lightgbm hmmlearn pytest
python3 scripts/fetch.py        # 第一次要下载行情，需要 Alpaca 模拟账户的钥匙，放在 ../cache/alpaca.curl
python3 run_phase2.py           # 全部重跑，4 核约 3 分钟
python3 run_phase2.py s5 report # 只跑名字以这些开头的步骤
```

- 不连券商账户，不下单。原始行情按数据商规定不放进仓库和压缩包。
- `scripts/quotes.py` 抽样历史报价要联网约 20 分钟，默认不重抽，直接用 `Raw_Results/s1_quotes_bp.json`。
- 随机数种子固定，重跑数字应完全一样。
- 每步的屏幕输出在 `logs/`。

| 目录或文件 | 内容 |
|---|---|
| `configs/` | 参数、事先写死的判断标准、候选说明 |
| `Experiment_Registry.csv` | 92 个实验，成功失败都在 |
| `scripts/ev.py` | 事件引擎 |
| `scripts/exp.py` | 每个编号对应的改法 |
| `Raw_Results/` | 全部原始结果 |
| `Tests/` | 89 个测试和独立重放程序 |
| `Risk_Management/` | 安全版机器人（没有部署） |
| `Forward_Testing/` | 每天对账，收盘后跑 `python3 forward.py` |
