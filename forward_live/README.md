# 当场记录（2026-12-28 起）

`recorder.py` 和机器人同时跑，各看各的行情。它不下单，也不改 `daybot.py`；它停了，机器人照常交易。

- 四本影子账 B、C（A2）、D（A2 直接买卖 QQQ）、F（QQQ 两份加短债一份）都从 10,000 美元起，同一时刻判断，按同一刻挂着的买一卖一成交。
- 报价只有 IEX 一家交易所的，比全市场略宽；四本账一样吃亏，比较仍然公平。真实模拟盘那本账在 `strategy_research_phase2/Forward_Testing/records`。
- `records/日期.jsonl` 每次判断一行，一天 74 个时刻 × 4 本。当场写，不能补写。错过的时刻就是缺，那天算故障日，不会从统计里拿掉。
- `python3 recorder.py sum` 收盘后归类，写 `days.csv`（每天算不算合格）和 `nav.csv`（每天净值）。
- `python3 -m pytest forward_live`：和回测引擎逐单对过 2024-01 到 2026-12，单子完全一样。
