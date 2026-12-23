# daybot_v3：安全加固版（没有部署）

买什么、什么时候买、买多少，全部直接调用冻结版 `strategy_validation/frozen_strategy/daybot_v2.py`，一条没改。v3 只管单子怎么下、出事怎么停。测试 `test_same_orders_as_v2_all_day` 让两版在同一个假券商上各跑一整天，下的单（代码、方向、股数、几点几分）完全一样。

## 怎么用
1. 用户看过 `risk_config.json` 每一条，同意后把 `confirmed` 改成 `true`。没改之前程序不开工。
2. `python3 daybot_v3.py` 跑当天；`python3 daybot_v3.py look` 只看不下单。钥匙读 `/home/user/sports/cache/alpaca.curl`。
3. **切换那天，旧机器人必须先停，并且第二天才开 v3**：当天有旧版下的单，v3 会认为“另一个机器人在跑”，不开新仓。
4. 退出码：0 正常，1 有报警，2 已经有一个在跑。报警在 `state/alerts/日期.txt`，不接任何外部通知。
5. 测试：`cd ../Tests && python3 test_risk.py`，或 `python3 -m pytest -q test_risk.py`，约 10 秒，不联网。

## 紧急停机
在 `daybot_v3.py` 旁边建一个空文件 `STOP`，正常 5 秒内生效（正卡在一次网络请求里时，要等那次请求结束，最长 40 秒）：
- 自己挂着的单全撤；TQQQ 马上平；程序退出，退出码 1。
- **波段 QQQM 和短债 SGOV 原样留着，不买也不卖。** 它们本来就过夜，慌乱中市价清仓不一定对，要不要卖由人决定，去 Alpaca 网页点。
- 文件不删，重启也不开工。停机时如果已经收盘，TQQQ 平不了，会报警要人工处理。

## 哪些一直生效，哪些只提醒
- **一直生效**：停机文件、进程锁、订单编号、三方对账、撤单确认、没开市不下单、账户被券商限制、没有价格、净值算出来是负数或空值、账户地址不是模拟盘。
- **13 条阈值默认只报警**，见 `risk_config.json`，每条写了依据；`enabled` 改成 `true` 才拦。拦的只是新开仓和加仓，减仓平仓不拦。例外是三条行情检查，启用后那一次看盘整个跳过。

## 27 条检查
函数都在 `daybot_v3.py`，测试都在 `Tests/test_risk.py`。

| # | 检查 | 做了什么 | 函数 | 测试 |
|---|---|---|---|---|
| 1 | 防重复启动 | 本机靠锁；别的机器或旧版机器人在跑，靠“今天有不是本机发的 ea- 单”认出来，不开新仓，平仓照做 | `main` `strangers` | `test_lock_blocks_second_copy` `test_other_robot_blocks_opening` |
| 2 | 进程锁 | 系统文件锁，程序死了自动松开 | `main` | `test_lock_blocks_second_copy` |
| 3 | 订单幂等 | 编号＝`ea-日期-时刻-代码-目标`，如 `ea-20270113-1000-TQQQ-L20`（L 多 S 空），重启重算还是同一个。前一张撤了或拒了还没到位，才用 `-r2` | `order` | `test_order_id_is_deterministic` `test_restart_main_cancels_leftover_orders` |
| 4 | 防重复下单 | 有活着的单就不再下；持仓和成交对不上（比如持仓更新慢）先等 10 秒，还不对就不下 | `order` | `test_position_lag_no_double` `test_restart_with_live_order_adopts_it` `test_old_live_order_cancelled_before_new` |
| 5 | 撤单确认 | 撤完反复查，10 秒还没撤掉就报警，不下新单 | `cancel` | `test_stuck_cancel_blocks_new_order` |
| 6 | 部分成交 | 剩下的撤掉并报警，下次只补差额 | `settle` | `test_partial_fill_then_topped_up` |
| 7 | 超时订单 | 30 秒不成交就撤，撤完再看一次是不是刚好成交 | `settle` | `test_halt` |
| 8 | 网络中断恢复 | 查询重试 3 次；下单没回话，先查到了没有，没到才用**同一个编号**重发 | `call` `order` | `test_reply_lost_no_double` `test_request_dropped_is_resent_same_id` `test_outage_midday_recovers` |
| 9 | API 异常 | 券商故障、限速、残缺回答都重试；钥匙错、拒单不重试，马上报警 | `call` `order` | `test_get_retries_then_recovers` `test_garbage_json` `test_reject_raises_alert` |
| 10 | 持仓对账 | 开工、收工核四只基金；每次下单前核要动的那只。对不上不加仓；平仓只平自己买的那部分 | `reconcile` `order` | `test_reconcile` `test_only_closes_own_shares` |
| 11 | 现金和购买力 | 这单要的保证金和券商剩的比（阈值）；账户被限制交易就停 | `gate` `account` | `test_limits_warn_or_block` `test_account_blocked` |
| 12 | 实际保证金 | 按每只基金的比例算占用，券商给的更高就用券商的；比例在配置里 | `margin` `gate` | `test_margin_by_hand` `test_limits_warn_or_block` |
| 13 | 实际杠杆 | QQQM＋3×TQQQ 折成几倍 QQQ（阈值） | `gate` | `test_limits_warn_or_block` |
| 14 | 行情过期 | QQQ 分钟线晚几分钟；要买的基金多久没报价（阈值） | `today_bars` `gate` | `test_stale_and_missing_bars` `test_halt` |
| 15 | 时间同步 | 开工和每次开仓都和券商 `/clock` 比（阈值） | `market` `skew` | `test_clock_skew` |
| 16 | 分红和拆股 | 拆股前的成交、分红换算成现在的股数和价；换算后和券商对不上就报警、不加仓 | `ratio` `tidy` `payouts` | `test_split_and_dividend` |
| 17 | 缺失行情 | 分钟线缺几根、昨天的日线在不在（阈值）；没有价格直接不做；TQQQ 没有今天开盘价不定仓位 | `today_bars` `closes` `snapshot` `full_size` | `test_stale_and_missing_bars` `test_missing_daily_bar` `test_no_price` |
| 18 | 熔断和停牌 | 券商说没开市就不下单；标记不可交易、不可借（阈值）；没成交的单撤掉，复牌不会突然成交 | `order` `gate` `settle` | `test_halt` `test_not_borrowable` |
| 19 | 收盘没平掉 | 不管程序怎么结束，都再查一遍 TQQQ：开着市就平，收了市就报警；第二天开盘先平，半天市也平 | `close_out` | `test_not_flat_at_close` `test_overslept_flat_is_reported` `test_leftover_sold_on_half_day` `test_crash_flattens` |
| 20 | 日志永久保存 | `state/logs/日期.jsonl`，只追加，每次请求和结果都记；很长的行情只记长度 | `record` `call` | `test_log_appends_every_request` |
| 21 | 异常报警 | 写 `state/alerts/日期.txt`，退出码变 1 | `alert` `main` | `test_reject_raises_alert` `test_outage_midday_recovers` |
| 22 | 紧急停机 | 见上 | `nap` `main` `close_out` | `test_stop_file` |
| 23 | 净值异常 | 负数、空值直接不做；比上个交易日少 6% 或多 13% 报警（阈值） | `sane` `jump` | `test_equity_jump` |
| 24 | 单笔最大金额 | 1.6 倍本金（阈值） | `gate` | `test_limits_warn_or_block` |
| 25 | 每日最多次数 | 45 单（阈值） | `gate` | `test_limits_warn_or_block` |
| 26 | 恢复未完成订单 | 重启先撤掉半路的单，再按实际仓位接着做；当天满仓股数存盘，重启不变 | `main` `cancel` `full_size` | `test_restart_main_cancels_leftover_orders` `test_restart_midday_same_day_plan` |
| 27 | 本地账本一致 | 发单前先写 `state/orders.jsonl`，再和券商的单逐张对 | `note` `sent` `reconcile` | `test_reconcile` |

## 冻结版 daybot_v2 自身的缺陷
“实测”＝在假券商上跑出来的；行号是 `strategy_validation/frozen_strategy/daybot_v2.py`。

| # | 严重 | 行号 | 什么时候出事 | 后果 | v3 |
|---|---|---|---|---|---|
| 1 | 高 | 171、238–244、249–257 | 下单时没收到回话（40 秒超时），单其实挂在券商那边。`move()` 在 `order()` 就跳出，没走到会撤单的 `settle()` | 每 5 分钟又下一张。实测：该 20 股变 60 股；收盘平仓连发 10 张，多 20 股变成**空 180 股**。第一阶段 F04 的修法只管住了“下单有回话”的情形 | 已防 |
| 2 | 高 | 156 | 部分成交后撤单，券商没给 `filled_at`。v2 自己的 `settle()` 就会造出这种单，模拟盘约 10% 的单会部分成交 | 账本直接崩（实测 TypeError），而且以后每次都崩：日内当天没开始的做不了，波段从此不调。Alpaca 是否真给空值未查到，要拿真实记录看 | 已防 |
| 3 | 中 | 199、206、313 | 15:51 波段加仓时 TQQQ 还没平，按 2 块算额度，实际是 3 倍敞口 | 说好最多 1.9 倍，历史回放 99 天超过 1.95（至少 71 天是这个原因，其余是价格涨跌带出来的），最高 **2.40 倍**，每次约 8 分钟 | 只报警（规则不许改） |
| 4 | 中 | 294–295 | 电脑从 15:55 前睡到 16:00 后，或网络卡住 | 15:59 平仓被 `continue` 悄悄跳过，TQQQ 过夜，没有警告，退出码 0（实测） | 报警；下次开盘先平 |
| 5 | 中 | 272–273、287 | 昨天漏平，今天是半天市 | 直接退出，三倍基金再拿一天到几天（实测）。明天 12-24 就是半天市 | 已防 |
| 6 | 中 | 146–163、168 | QQQM 或 SGOV 拆股 | 账本还是旧股数、价格已减半，净值凭空少一大块（实测满仓时 10,000 变 5,000），仓位跟着算错 | 已防 |
| 7 | 中 | 213–214 | 用户在同一账户自己买了 QQQM、SGOV 或 TQQQ | 说明写“账户里别的不碰”，实际会当成自己的卖掉（实测卖了 30 股） | 已防 |
| 8 | 中 | 256、289 | 早上补平昨天漏平的，10 次都失败 | `sys.exit` 整个退出，当天日内和波段都不做，要靠外面重新启动 | 报警，仍会退出 |
| 9 | 低 | 250–257 | 每次最多等 35 秒，10 次要 6 分钟 | 16:00 后还在下市价单，会排到第二天开盘。平时 30 秒后撤掉；撤单失败就真的会成交 | 已防 |
| 10 | 低 | 315–316 | 盘中重启 | 说明写“中途重启也一样”，其实满仓股数按新净值重算，会多补一两股 | 已防 |
| 11 | 低 | 40 | 券商回话 200 但内容残缺 | 不在重试范围，开工阶段碰上直接崩 | 已防 |

另外没证实、v3 会盯着的一条：第 115 行取日线时 `end` 只写了日期，文档没写清楚昨天那根算不算在内。如果不算，波段四条规则一直少看一天。v3 每天 15:51 核对，缺了报警。

## 要知道的
- **比 v2 慢一点。** 开仓前多查约 10 次（共 14 次请求，v2 是 3 次），平仓共 9 次。每次多快没有实测。第一阶段测过晚 1 到 60 秒成交，平均成本没有变大，但上线前应在模拟盘量一次。
- **程序中途崩溃会先把 TQQQ 平掉**，因为没人看着三倍基金更危险。之后重启会按规则再建回来，多一次来回的成本。用 Ctrl+C 或系统强杀不会平，重启后接着做。
- 模拟盘不处理拆股：拆股后 v3 会一直报对不上、不再加仓，要重置模拟账户。
- `STOP` 建了以后，外面的定时启动每次都会再写一条报警，这是正常的。
- 锁用 `fcntl`，Mac 和 Linux 能用，Windows 不行。
- `state/` 目录不要删，尤其盘中：删了会把自己今天的单当成别人的，当天不再开新仓。
