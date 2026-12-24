# 当场记录（2026-12-28 起）

`recorder.py` 和机器人同时跑，各看各的行情。它不下单，也不改 `daybot.py`；它停了，机器人照常交易。

- 现在用的是第二版（用户 2026-12-23 同意换，还没开始正式记录就换好；第一版在 `v1/`，退回用 `sh exec_review/forward/disable.sh`）。
- 六本影子账 B（B+）、C（A2）、D（A2 直接买卖 QQQ）、E（七成 A2）、F（QQQ 两份加短债一份）、G（A2＋月末国债＋15:59 一起换仓）都从 10,000 美元起，同一时刻判断，按同一刻挂着的买一卖一成交。
- 2026-12-28 起模拟盘机器人 `daybot.py` 跑的就是 G（用户 2026-12-23 同意从 B+ 换过来）。收盘后拿 G 和模拟盘真实成交逐单对，写 `reconcile_paper.csv`。B+ 的旧机器人在 `strategy_validation/frozen_strategy/daybot_v2.py`，要退回就把它拷回 `daybot.py`，并在 `forward_config.json` 里加一行版本。
- 报价只有 IEX 一家交易所的，比全市场略宽；六本账一样吃亏，比较仍然公平。真实模拟盘那本账在 `strategy_research_phase2/Forward_Testing/records`。
- `records/日期.jsonl` 每次判断一行，一天 74 个时刻 × 6 本，另记借券、购买力、保证金和故障。当场写，不能补写。错过的时刻就是缺，那天算故障日，不会从统计里拿掉。
- `python3 recorder.py sum` 收盘后归类，写 `days.csv`（每天算不算合格）和 `nav.csv`（每天净值）。每周比较六本都看。
- `python3 -m pytest forward_live`：和回测引擎逐单对过 2024-01 到 2026-12，单子完全一样。
