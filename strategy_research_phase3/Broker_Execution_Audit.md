# 券商交易机制和实际限制（查询日期 2026-12-23）

**来源限制。** 这台机器打不开 finra.org、sec.gov、irs.gov、alpaca.markets 等网站，下面每一条都是**搜索服务读到的摘录**，没有一条是我亲自打开官方原页核对的。“官方”指摘录来自该机构自己的网页，“第三方”指论坛或别的网站。标 ★ 的，上真钱前请自己打开看一眼。

## 一、结论

| | 本金 3,000 美元 | 本金 10,000 美元 |
|---|---|---|
| 能不能天天日内交易 | **能。** 25,000 美元门槛已取消，现在只要 2,000 | **能** |
| 能不能融资、做空 | 能，但离 2,000 美元底线只有 1,000。从 3,000 亏掉三分之一，融资和做空就都没了，两条腿一起停 | 能，要亏掉 80% 才碰底线 |
| 正在跑的 `daybot.py`（QQQ 日内＋QQQM 波段） | **规则上能跑，太粗。** QQQ 669 美元一股，2024 年起用 3,000 重跑，43% 的日内单只有 1 股或更少。成绩差得不多（2023 年起年化 33.5% 对 33.6%） | **能跑** |
| B+、A2（TQQQ＋QQQM＋SGOV） | **能跑。** 2023 年起年化：B+ 33.8% 对 34.1%，A2 35.8% 对 36.4%，零头股数损失不到 1 个百分点 | **能跑，推荐的最低本金** |
| 保证金够不够 | 够。下单时最多占用本金的 95%；TQQQ 就算被要求 100% 保证金也够 | 同左 |
| 最可能让它停下来的事 | 跌破 2,000；TQQQ 哪天借不到股票 | TQQQ 哪天借不到股票 |

**一句话：两种本金现在都合规。3,000 只适合小额试单，要长期跑用 10,000。** 两种本金都要先改机器人里的本金数（现在写死 10,000），这次没有改。

历史回测里 B+ 自高点最深跌 15.3%，3,000 会剩 2,540，还在线上；第二阶段模拟的五年最坏 5% 情形约跌 22%，剩 2,340，也还在。但再遇到一次 33% 以上的下跌就出局，10,000 没有这个问题。

## 二、这次新查到、要处理的

1. **判断能不能做空的字段要换。** Alpaca 2026-10-01 起在文档里把 `easy_to_borrow` 标成弃用，改看 `borrow_status`。`daybot_v3.py` 第 310 行还在读旧字段。哪天旧字段被拿掉，机器人会认为 TQQQ 不能借，所有空单都不做。不会亏大钱，但日内那条腿少了一半，而且不容易发现。上真钱前要改。
2. **第二阶段没弄清的 TAF 费，查清了。** 当时一次读到每股 0.000195 美元，一次读到 0。两个都对：FINRA 申请 2026-10-01 到 12-31 暂停收，2027 年 1 月恢复 0.000195。现在做预算要按 0.000195 算。
3. **收盘竞价单基本用不上。** Alpaca 文档写截止 15:50，而且一篇官方教程说只有 Elite 智能路由用户能用。15:51 才定仓位，赶不上。现在用普通市价单是对的。
4. **美股 2026-12-06 起有夜盘**（21:00–4:00），常规时段 9:30–16:00 和 16:00 收盘价没变，机器人不受影响。夜盘只收限价单。

## 三、逐条规则

### 1. 日内交易规则（PDT）
| 内容 | 来源 | 性质 |
|---|---|---|
| “5 天 4 次”认定和 25,000 美元最低净值**整套取消**，2026-06-04 生效；券商可以过渡到 2027-10-20 | [FINRA 26-10](https://www.finra.org/rules-guidance/notices/26-10)、[通知 PDF](https://www.finra.org/sites/default/files/2026-04/Regulatory-Notice-26-10.pdf)、[联邦公报](https://www.federalregister.gov/documents/2026/04/17/2026-07485/self-regulatory-organizations-financial-industry-regulatory-authority-inc-notice-of-filing-of) | 官方，摘录 |
| Alpaca 同日执行；净值 2,000 以上就有 4 倍日内购买力；会造成保证金缺口的单，下单前就拒掉 | [Alpaca 公告](https://alpaca.markets/blog/finra-retires-the-pdt-rule-introducing-alpacas-new-intraday-margin-framework/) | 官方，摘录 |
| 缺口小于 1,000 美元或净值 5%（取小）一般不追。3,000 本金是 150 美元，10,000 是 500 美元 | [日内保证金说明](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule) | 官方，摘录 |
| 五个工作日没补上、又经常这样，最长 90 天不许加空、不许新借钱 | 同上 | 官方，摘录 |
| `pattern_day_trader`、`daytrade_count` 两个字段 2026-07-06 起拿掉（三份机器人都没用到） | [更新记录](https://docs.alpaca.markets/us/changelog/2026-06-03-pdt-f3c04da) | 官方，摘录 |

### 2. 最低 2,000 美元
净值不到 2,000：不许融资、不许做空，购买力只有 1 倍。[Alpaca 融资与做空](https://docs.alpaca.markets/us/docs/margin-and-short-selling)（官方，摘录）。

### 3. 保证金
FINRA 的算法：普通 ETF 多 25%、空 30%，乘以杠杆倍数；做多最多 100%，做空不封顶。[FINRA 4210 解释](https://www.finra.org/rules-guidance/guidance/interps-4210)（官方，摘录；[2026-06-04 新版](https://www.finra.org/rules-guidance/guidance/interps-4210-202606)的全文没读到）。

| 基金 | 倍数 | 做多维持 | 做空维持 | 说明 |
|---|---|---|---|---|
| QQQ、QQQM、SPY、IWM、SGOV | 1 | 30% | 30% | Alpaca 表，股价 6 美元以上 |
| QLD、SSO、UWM | 2 | 50% | 60% | 做多是 Alpaca 表；做空 Alpaca 没单列，按 FINRA 算 |
| TQQQ、UPRO、TNA、SOXL | 3 | 75% | 90% | 同上 ★ |

- 初始保证金最低 50%，但不会比维持还低。
- Alpaca 可以不提前通知就提高。2024 年有员工在论坛说 TQQQ、SOXL 要 100%（第三方性质）。
- 每只的实际数看 `/v2/assets/代码` 的 `margin_requirement_long`、`margin_requirement_short`。这次没有查账户，**实际数没核对** ★。

### 4. 做空和借股票
| 内容 | 来源 | 性质 |
|---|---|---|
| 容易借（ETB）的 5,000 多只：预约费、借股费都是 0 | [零借股费公告](https://alpaca.markets/blog/zero-borrow-fees-on-short-selling-etb-stock-shares-alpaca-trading-api.md) | 官方，摘录 |
| 难借（HTB）的：要先预约，预约费不退；按收盘还拿着的空头收借股费，不足 100 股按 100 股算；周五拿着算三天 | [费用说明](https://alpaca.markets/support/short-selling-fees)、[HTB 上线](https://alpaca.markets/blog/htb-trading-api-locates/) | 官方，摘录 |
| 一天当中 ETB 可能变成 HTB | 同上 | 官方，摘录 |
| 市场上的借股年费参考：TQQQ 约 0.8–0.9%，UPRO 约 1.0%，SOXL 2.5–11.6%（波动大，股数少） | [CurvedTrading](https://curvedtrading.com/stocks/tqqq/)，数据取自盈透 | 第三方，不是 Alpaca 的价 |
| TNA、UWM、SSO、QLD 的借股费 | — | **没查到** |

日内空仓当天平掉，不收按天的借股费。**这五六只今天在 Alpaca 算不算“容易借”没查到** ★。SOXL 最可能变难借，不宜当作稳定能做空的工具。

### 5. 融资利率
- 收费表（约 12 天前更新）：普通账户 **6.75%**，存 10 万以上的 Elite 5.25%，除以 360 按天收。[收费表](https://files.alpaca.markets/disclosures/library/BrokFeeSched.pdf)（官方，摘录）。
- 文档页（约 29 天前更新）还写 6.50% 和 5.00%，并说以收费表为准。第三方 BrokerChooser 写 6.25%。
- **回测继续用 6.75%。** 当天买卖不收，只看收盘时的欠款。

### 6. 规费（都只收卖出，CAT 除外）
| 项 | 数 | 2027 年 | 来源 |
|---|---|---|---|
| SEC 31 条 | 每 100 万美元 20.60 | 继续有效，直到 2027 财年拨款法通过满 60 天；**新费率还没公布** | [SEC 2026-2](https://www.sec.gov/rules-regulations/fee-rate-advisories/2026-2)，官方，摘录 |
| FINRA TAF | 每股 0.000195，一笔最多 9.79 | 2026 年 10–12 月暂停收；2027、2028 按 2026 费率。原定下次上调是 2029 年 0.000232 | [暂停 2026-021](https://www.finra.org/rules-guidance/rule-filings/sr-finra-2026-021)、[推迟上调 2026-020](https://www.finra.org/sites/default/files/2026-09/SR-FINRA-2026-020.pdf)、[费率表](https://www.finra.org/rules-guidance/rule-filings/sr-finra-2024-019/fee-adjustment-schedule)，官方，摘录。申报即生效，没看到 SEC 后续文件 ★ |
| CAT | 每股 0.000003，买卖都收 | 没查到 | Alpaca 收费表 |
| 取整 | 每种费按账户**每天合计**，再向上取到一分 | | 收费表；第二阶段这条没查到，现在有了 |

用实际订单（2024 年起，每天按当时本金缩放）重算，一年要付：

| | 3,000 本金 | 10,000 本金 | 回测里按 0.3bp 扣的（3,000／10,000） |
|---|---|---|---|
| B+ | 10.4 美元 | 25.7 美元 | 8.6／28.6 |
| A2 | 9.2 美元 | 22.3 美元 | 7.4／24.7 |

回测对 10,000 略微多扣，对 3,000 每年少扣不到 2 美元。都可以忽略。

### 7. 碎股
- **碎股不能做空**，碎股卖单一律当成卖出已有的股票。只能用当日有效（DAY）的单，不能进收盘竞价。[碎股说明](https://docs.alpaca.markets/us/docs/fractional-trading)（官方，摘录）。
- 所以日内那条腿必须整股。QQQM、SGOV 可以用碎股，但机器人现在都用整股。

### 8. 收盘竞价和 15:59
| 内容 | 来源 | 性质 |
|---|---|---|
| Alpaca 收盘竞价单（CLS）15:50 截止，15:50–19:00 拒收，19:00 后排到第二天 | [下单文档](https://docs.alpaca.markets/us/reference/postorder) | 官方，摘录 |
| 开盘竞价单（OPG）9:28 截止 | 同上 | 官方，摘录 |
| OPG、CLS 只给 Elite 智能路由用户 | [官方教程](https://alpaca.markets/learn/start-paper-trading) | 官方，摘录；其他文档页没写这条限制 ★ |
| 交易所自己的截止：纳斯达克 15:55（限价收盘单 15:58），NYSE Arca 15:59，NYSE 15:50 | [纳斯达克](https://www.nasdaqtrader.com/content/technicalsupport/specifications/TradingProducts/openclosequickguide.pdf)、[2021 年 Cboe 申报](https://www.federalregister.gov/documents/2021/04/09/2021-07274/self-regulatory-organizations-cboe-bzx-exchange-inc-notice-of-filing-of-a-proposed-rule-change-to)、[NYSE](https://www.nyse.com/publicdocs/nyse/NYSE_Auctions_Closing_Process_Fact_Sheet.pdf) | 官方，摘录，有的较旧 |
| 16:00 后发的当日市价单会排到**第二天开盘** | [下单文档](https://docs.alpaca.markets/us/docs/orders-at-alpaca) | 官方，摘录 |

**15:59 发市价单可行。** 没有查到任何禁止规定，盘中市价单到 16:00 前都会成交。要小心的只有一件事：如果一直没平掉、重试拖过 16:00，单子会排到第二天开盘。正在跑的 `daybot.py` 每次最多等 35 秒、重试 10 次，约 6 分钟，会拖过去；`daybot_v3.py` 已经防了（第二阶段 README 第 9 条）。

### 9. 模拟盘和真钱的差别
- 不看盘口有多少股，再大的单也按卖一、买一价全成交。
- 随机让 10% 的单部分成交；员工说成交几乎没有延迟，真钱通常要 50–100 毫秒。
- 不算：市场冲击、滑点、规费、借股费、分红，也不处理拆股。
- 价格改善也没算，这一项真钱反而可能更好。
- 收盘竞价单在模拟盘按当时买一价成交，不按竞价价格（用户论坛，第三方）。
- 来源：[模拟盘文档](https://docs.alpaca.markets/us/docs/paper-trading)（官方，摘录）、[论坛](https://forum.alpaca.markets/t/does-a-paid-account-give-more-accurate-paper-market-fills/14303)。
- **所以模拟盘只能证明程序不出错，证明不了成本。** 滑点要靠真钱小额试单，或者下单时同时记盘口。

### 10. 接口次数
- 交易接口每个账户每分钟 200 次，模拟和真钱分开算；超了返回 429。[Alpaca 支持页](https://alpaca.markets/support/usage-limit-api-calls)（官方但有 6 年了）、[论坛员工答复](https://forum.alpaca.markets/t/trading-api-limitations/9743)（约 9 个月内有同样说法）★。
- 机器人每天平均 3 到 9 单，最多 38 单，离上限很远。以后多只 ETF 同一分钟一起下单，按每单下单＋等成交约 30 次查询算，**同一分钟超过 6 只就可能碰线**，要改成一次查全部持仓。
- 防自买自卖：同一账户有反方向的挂单时，新单会被拒（403）。模拟盘也一样。[用户保护](https://docs.alpaca.markets/us/docs/user-protection)（官方，摘录）。多策略共用一个账户、交易同一只时要先合并成净单。

### 11. 半天市和休市
| 日期 | 安排 |
|---|---|
| **2026-12-24（明天）** | 13:00 收市。机器人看到不是 16:00 收市会直接不做 |
| 2026-12-25 | 休市 |
| 2027-07-05 | 休市（7 月 4 日是周日）。2027 年 7 月没有半天市 |
| 2027-11-26 | 13:00 收市 |
| 2027-12-24 | **全天休市**，不是半天市 |

来源：[NYSE 日历](https://www.nyse.com/trade/hours-calendars)、[NYSE 2027–2029 公告](https://ir.theice.com/press/news-details/2026/NYSE-Group-Announces-2027-2028-and-2029-Holiday-and-Early-Closings-Calendar/default.aspx)（官方，摘录）。夜盘：[Axios](https://axios.com/2026/12/04/overnight-trading-stocks-sec)（第三方）、[NYSE](https://www.nyse.com/trade/equities/extended-hours-trading)（官方，摘录）。

## 四、没查到的
1. TQQQ、UPRO、TNA、SOXL、QLD、SSO、UWM 今天在 Alpaca 是不是“容易借”，以及各自实际的保证金数。要用账户查 `/v2/assets`。
2. 三倍基金在 4 倍日内购买力里具体怎么扣。
3. 模拟盘执不执行日内保证金新规。
4. SEC 31 条费 2027 财年的新费率（官方还没公布）。
5. `easy_to_borrow` 字段哪天正式拿掉。
