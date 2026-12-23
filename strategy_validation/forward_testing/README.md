# 前向测试怎么用

只读。它不下单、不改仓位，只从模拟盘取当天的单，再用冻结的策略重算“今天该怎么做”，逐单对账。

1. 机器人照常跑：`python3 -u daybot.py`（只连模拟盘）。
2. 每天美东 16:20 以后：`python3 strategy_validation/scripts/t12_forward.py`。漏了几天没关系，会自动补上。
3. 结果在 `strategy_validation/results/forward_testing/`：
   - `daily.csv`：每天的净值、理论收益、差多少、平均滑点、异常。
   - `orders.csv`：每一单的信号时间、看到的数据截止时间、理论价、下单时间、成交价、买一卖一、滑点、状态。
4. 改过机器人之后先跑自检：`python3 strategy_validation/scripts/t12_forward.py selfcheck`，过去 5 天要逐日一致。

过关条件和报警线在 `configs/forward.json`。规则冻结在 `frozen_strategy/`，改任何规则都要从头计时。

三个月够看执行质量，不够判断策略好坏；后者大约要两年。
