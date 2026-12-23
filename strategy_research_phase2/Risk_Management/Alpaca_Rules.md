# Alpaca 规则核对（查阅日期 2026-12-23）

**先说来源的限制。** 这台机器的网络不许直接打开 docs.alpaca.markets、alpaca.markets、finra.org（代理返回 403），下面的内容是通过搜索服务读到的这些官方页面的摘录，不是我自己打开原页面逐字抄的。引号里的英文是搜索服务给出的原文片段。上真钱前，请照着网址把标 ★ 的几条亲眼看一遍，并用 `/v2/assets/TQQQ` 看实际数字。

## 一、直接回答

| 问题 | 答案 | 把握 |
|---|---|---|
| TQQQ 做多要多少 | 维持保证金 **75%**。初始：法规最低 50%，但不会比维持还低，按 **75%** 算 | 75% 是 Alpaca 现行文档的表 ★；初始按 75% 是我的推断 |
| TQQQ 做空要多少 | Alpaca 的表**没有单列杠杆 ETF 空头**。按 FINRA 规则，三倍 ETF 空头是 30%×3＝**90%**，初始也按 90% 算 | FINRA 的倍数算法有原文；90% 是照公式算的，不是 Alpaca 写的数 ★ |
| 有没有更高的说法 | 有。Alpaca 员工 2024 年在论坛说 TQQQ 这类“100% margin requirements” | 旧、非正式，但说明实际可能更高 |
| “TQQQ 一块算两块额度”对不对 | **偏保守，方向安全。** 两倍额度下“一块算两块”＝按 100% 保证金算；公开的数字是多 75%（合 1.5 块）、空 90%（合 1.8 块），都没超过。就算真是 100% 也刚好够。代码注释说“做空要全额”没有查到 Alpaca 现行文档依据 | 高 |
| 1 万美元能不能天天这样日内交易 | **能。** 25,000 美元门槛和“5 天 4 次”限制 2026-06-04 起取消，Alpaca 同日执行；现在的最低是 2,000 美元。但任何时候都不能出现保证金缺口 | 高（FINRA 26-10＋Alpaca 公告） |
| TQQQ 日内做空借不借得到、收不收费 | 属于“容易借”（ETB）就能直接空，借券费和预约费都是 0，而且借券费按收盘时还拿着的空头收，当天平掉不收。**TQQQ 今天是不是 ETB 没查到**，要看 `/v2/assets/TQQQ` 的 `easy_to_borrow`；会变，v3 每次开空都查 | ETB 免费：高；TQQQ 是 ETB：未查到 |
| 模拟盘没模拟什么 | 分红、规费、借券费、滑点、市场冲击、排队位置、价格改善；借款利息（Alpaca 的文章说不收）；**拆股也不处理**（员工在论坛答复） | 高 |

## 二、逐条摘录

### 1. 初始和维持保证金
- <https://docs.alpaca.markets/us/docs/margin-and-short-selling>
  - “Alpaca applies a minimum initial margin requirement of 50% for marginable securities and 100% for non-marginable securities per Regulation T”
  - “Alpaca uses the following table to calculate the overnight maintenance margin applied to each security held in an account.”
  - 多头：股价低于 2.50 美元 100%；2.50–6.00 美元 50%；6.00 美元以上 30%；两倍杠杆 ETF 50%；**三倍杠杆 ETF 75%**。
  - 空头：5 美元以下，每股 2.50 美元和 100% 取大；5 美元以上，“Greater of $5.00/share or 30%”。没有杠杆 ETF 空头这一行。
  - 单一股票占股票市值 70% 以上，**并且**借款 10 万美元以上，维持比例升到 50%。1 万美元账户碰不到。
- FINRA 4210 解释，<https://www.finra.org/rules-guidance/guidance/interps-4210-202606>（2026-06-04 起有效）：杠杆 ETF 按倍数放大，举例两倍标普基金“50% (2x 25%)”做多、“60% (2x 30%)”做空；做多封顶 100%，做空不封顶。三倍照算：多 75%、空 90%。（搜索服务有一次把封顶读成多空都封 100%，两次说法不一；90% 没到 100%，不影响结论。）
- 每只基金的实际要求：`/v2/assets/{代码}` 的 `margin_requirement_long`、`margin_requirement_short`，是百分数字符串，例子是“100 for long and 30 for short”：<https://docs.alpaca.markets/us/changelog/2026-08-28-margin-requirement-4638459>
- 论坛，Alpaca 员工谈 TQQQ：“Leveraged ETFs such as TQQQ and SOXL have 100% margin requirements”，并建议拿杠杆 ETF 时把隔夜购买力除以 2、日内购买力除以 4：<https://forum.alpaca.markets/t/error-placing-oto-order-with-some-stocks/14648>
- QQQM、SGOV 的单独规定：**未查到**，按普通股票 50%／30% 算。

### 2. 购买力
- <https://docs.alpaca.markets/us/docs/margin-and-short-selling>：“a Reg T Margin Account with $2,000 or greater equity can further be allowed to use up to 4x intraday buying power.”隔夜仍是 2 倍。
- <https://docs.alpaca.markets/us/docs/account-plans>：`multiplier` 是 1、2 或 4；4 的意思是日内 4 倍、隔夜 2 倍。“(last_equity - (last) maintenance_margin) * 4”。
- <https://docs.alpaca.markets/us/docs/orders-at-alpaca>：市价做空单按卖一价加 3% 估值。v3 照此加 3%。
- 三倍 ETF 在 4 倍购买力里具体扣多少：**未查到**。

### 3. 日内保证金新规（FINRA 26-10）
- FINRA 通告，2026-04-20：<https://www.finra.org/rules-guidance/notices/26-10>。整套替换旧的日内交易规则，包括“pattern day trader”认定和 25,000 美元最低净值；2026-06-04 生效，券商过渡期到 2027-10-20。
- Alpaca 公告：<https://alpaca.markets/blog/finra-retires-the-pdt-rule-introducing-alpacas-new-intraday-margin-framework/>：“for leverage-enabled accounts, the minimum equity requirement for 4x intraday buying power has been lowered from $25,000 to $2,000”；“Pre-Trade Checks will reject orders that would put your account into a margin deficit”。
- Alpaca 说明：<https://docs.alpaca.markets/us/docs/understanding-finras-new-intraday-margin-rule-and-the-end-of-pdt>。最低净值一栏：“Eliminated (Standard $2,000 Reg T/Rule 4210 Minimum applies)”。
- 缺口怎么算：<https://docs.alpaca.markets/us/docs/the-intraday-margin-rule>。只有买入、开空、取款这类动作之后出现负数才算缺口，单纯行情跌出来的不算。缺口长期不补，可能 90 天不许新借钱、新开空；小于 1,000 美元或本金 5%（取小的那个）有豁免。

### 4. 做空和借券
- 容易借（ETB）：“$0 locate and borrow fees on all ETB shares for Trading API users”：<https://alpaca.markets/blog/zero-borrow-fees-on-short-selling-etb-stock-shares-alpaca-trading-api/>
- 难借（HTB）：要先申请、按 100 股整数、申请费不退，当天只要拿过就收一天费：<https://alpaca.markets/support/short-selling-fees>、<https://alpaca.markets/blog/htb-trading-api-locates/>。机器人没有申请流程，TQQQ 一旦变成 HTB，空单会被拒，日内那一半就做不了。
- 净值低于 2,000 美元不许借钱、不许做空：<https://alpaca.markets/support/determine-margin-account>

### 5. 规费和利息
| 项 | 数 | 出处 |
|---|---|---|
| SEC 费（只收卖出） | 成交额 × 0.0000206 | <https://files.alpaca.markets/disclosures/library/BrokFeeSched.pdf> |
| FINRA TAF（只收卖出） | 每股 0.000195 美元，封顶 9.79 | 同上。另一次搜索把这一栏读成 0，★ 请核对 |
| CAT（买卖都收） | 每股 0.000003 美元 | 同上 |
| 不到一分怎么算 | 向上取到一分 | <https://docs.alpaca.markets/us/docs/regulatory-fees> |
| 借款利率 | 6.75%（存 10 万以上的 Elite 5.25%），÷360 | 收费表 2026-12-11 版；文档页还写着旧的 6.50% |
| 当天买卖 | 不收利息，只看收盘时的欠款 | <https://docs.alpaca.markets/us/docs/margin-and-short-selling> |

核对机器人的两个数：利率 6.75%／360，**对**。卖出规费 0.3bp：卖 54 股 50 美元的 TQQQ（2,700 美元），SEC 0.0556＋TAF 0.0105＋CAT 0.0002＝0.066 美元＝0.25bp，**略往多里算，对**。但“向上取到一分”如果是每单算，小单会贵：卖 150 美元收 1 分＝0.67bp。按单还是按天取整，**未查到**。

### 6. 模拟盘和真账户的差别
- <https://docs.alpaca.markets/us/docs/paper-trading>：不模拟“Market impact of your orders, information leakage of your orders, price slippage due to latency, order queue position (for non-marketable limit orders), price improvement received, regulatory fees, dividends”；借券费标着“Coming Soon”；成交不看盘口有多少股；“partial fills for a random size 10% of the time”。
- 拆股：员工答复模拟盘“doesn't implement corporate actions including stock splits”，价变了、股数不变，一般只能重置账户：<https://forum.alpaca.markets/t/paper-account-nvda-stock-split-issue/14412>、<https://forum.alpaca.markets/t/ped-reverse-split-not-handled-in-paper-accounts/18569>
- 模拟盘执行不执行日内保证金新规：**未查到**。

### 7. 和程序有关的
- `client_order_id` 最长 128 字，重复会被拒（422 “client_order_id must be unique”）：<https://docs.alpaca.markets/us/reference/postorder>、<https://alpaca.markets/learn/how-to-fix-common-trading-api-errors-at-alpaca>。帮助页说的是和**还活着的**单重复，已了结的能不能重用没写清，所以 v3 重发前一定先查。
- 停牌：“Open orders are held in a pending state during a halt and are not automatically canceled.”所以 v3 自己撤。
- 请求频率上限、部分成交后撤单的 `filled_at` 是不是空：**未查到**。

## 三、手算验证（用 `margin()` 算过，测试 `test_margin_by_hand`）

本金 10,000；QQQM 275 元 40 股＝11,000（1.1 倍）；TQQQ 50 元空 54 股＝2,700；SGOV 100 元 26 股＝2,600。SGOV 2,600 正好是 v2 公式允许的上限：19,000－11,000－2×2,700。

| | 市值 | 初始 | 维持 |
|---|---|---|---|
| QQQM | 11,000 | ×50%＝5,500 | ×30%＝3,300 |
| TQQQ 空 | 2,700 | ×90%＝2,430 | ×90%＝2,430（每股 5 元的下限是 270，用不上） |
| SGOV | 2,600 | ×50%＝1,300 | ×30%＝780 |
| **合计** | 16,300 | **9,230，够，剩 770** | **6,510，够，剩 3,490** |

- 换成做多 54 股：TQQQ 75%＝2,025，初始合计 8,825，维持 6,105，够。
- 万一 TQQQ 按 100%：初始 9,500，还是够，剩 500。
- 如果错当成“TQQQ 只要 QQQ 三分之一的保证金”（2,700×50%＝1,350），会少算 1,080 到 1,350 美元。省的是本金占用，不是保证金比例：同样 8,100 美元的 QQQ 敞口，直接空 QQQ 要 4,050（50%），用 TQQQ 要 2,430，实际省四成，不是省三分之二。
- 离追缴很远：做多那种组合，QQQ 要一天跌约 40% 才碰到维持线。

**结论：v2 的额度算法在 1 万美元账户上够用，不会因为保证金被拒，前提是 TQQQ 的实际要求不超过 100%、QQQM 和 SGOV 不超过 50%。** 上真钱前用 `/v2/assets` 核对这三只。
