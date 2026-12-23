# 复现说明

```bash
cd strategy_research_phase3
pip install -r requirements.txt
python3 configs/frozen.py verify   # 核对前两个阶段的 149 个文件没变
python3 run_phase3.py              # 从结果表开始全部重跑，4 核约半小时
python3 run_phase3.py c6 figs3     # 只跑名字以这些开头的步骤
```

- 不连券商账户，不下单。
- 原始行情按数据商规定不放进仓库和压缩包。要从头下载，先把 Alpaca 模拟账户的钥匙放在 `../cache/alpaca.curl`，再跑 `scripts/fetch3.py`、`scripts/prep.py`、`scripts/quotes3.py`（联网，几个小时）。
- 随机数种子固定，重跑数字应完全一样。

| 位置 | 内容 |
|---|---|
| `configs/` | 标的池、参数、及格线（看到结果之前提交）、成本 |
| `Engine/` | 多标的事件引擎 |
| `scripts/c0`–`c15` | 各项实验，文件开头写了用途 |
| `Experiment_Registry_Phase3.csv` | 全部实验 |
| `Raw_Results/` | 全部原始结果 |
| `Tests/` | 自动测试：`python3 -m pytest -q Tests` |
| `Forward_Testing/` | 每天收盘后跑 `python3 forward3.py` |
| `Risk_Management/` | 安全版机器人和推荐配置，没有启用 |
