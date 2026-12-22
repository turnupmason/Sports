# EA

MT5 自动交易，两种模式，都只该先跑模拟盘：

- **持有模式**（默认）：只做多股指和黄金，按波动控制仓位。
- **三合一**（`HoldOnly=false`）：外汇快线、外汇利差、持有股指黄金，各占三分之一风险。

外汇快线用 10 个货币对的 5 分钟线，由树模型预测之后 1–8 小时的涨跌，预期收益超过来回成本 2 倍才进场。

## 成绩（扣点差、佣金、隔夜成本，夏普）

| 策略 | 封存期 | 结果（及格线 0.5） |
|---|---|---|
| 组合 C：外汇趋势、利差、股指趋势 | 2019–2026 | 0.35，不及格 |
| 组合 D：小时线机器学习、黄金周五 | 2020–2025.6 | 0.37，不及格 |
| 外汇快线（每年用以前的数据重训） | 2020–2026 | **0.41，不及格**，毛 1.27 |

| EA 模式，零售成本 | 2015–2019 | 2020–2025.6 | 全段 | 最大回撤 |
|---|---|---|---|---|
| 三合一 | 1.15 | 0.74 | 0.94，年化 9.9% | 29% |
| 三合一，快线晚 5 分钟成交 | 1.07 | 0.65 | 0.86 | 28% |
| 三合一，快线佣金加滑点每边 0.5bp | 0.82 | 0.56 | 0.69 | 26% |
| 只要外汇两条腿（快线、利差） | 0.84 | 0.46（到 2026） | 0.66 | 23% |

三合一这张表不是盲测：三条腿是看过 2020 年以后的成绩才选到一起的，股指和黄金是事后知道涨得好的品种。封存期都已打开过，以后只能靠模拟盘验证。

没有扣完成本还显著赚钱的：143 条分钟级剥头皮和新闻规则（`minute.py`）、852 个时段（`clock.py`、`session.py`）、63 个日线因子、58 种常见 EA 思路，以及网格马丁（`grid.py`，18 组参数里 12 组爆仓）。

## 装 EA

1. 把 `MultiStrategy.mq5` 和 `Model.mqh` 放进 MT5 的 `MQL5/Experts` 同一个文件夹，在 MetaEditor 里编译。
2. 按平台改 `Symbols`、`CarryPairs` 和后缀 `Suffix`。平台没有股指或黄金就把 `Symbols` 留空。
3. 挂到模拟账户的任意一张图上。三合一要让 MT5 一直开着，并在“工具→选项→图表”把最大柱数设到 2 万以上。

- 真实账户默认拒绝运行。
- 净值从最高点回撤 15% 就全平停机，要手动删除全局变量才能重启。三合一在 2015–2025 年触发 2 次。出金也会被算成回撤。
- 快线对成本敏感：每边佣金加滑点超过 0.3bp 就明显变差，要用低点差账户。`FeePerSide` 按平台填。
- MT5 每根线只记一个点差，和训练用的数据不完全一样；测试器按“平台时间＝纽约时间加 7 小时”算。
- `Model.mqh` 用到 2026-12-18 的数据训练，每年要重训一次。

## 复现

```bash
pip install -r requirements.txt
python3 ea.py                                      # 两种模式的回测，要先跑下面的快线
python3 fast.py prepare 2026 && python3 fast.py fit 2015 2026 && python3 fast.py report 2020 2026
python3 export.py fit                              # 重训并导出 Model.mqh
python3 factors.py; python3 portfolio.py; python3 intraday.py; python3 learn.py; python3 minute.py; python3 clock.py
python3 test_fx.py && python3 test_ea.py
```

## 数据

- FRED：日线汇率、利率、股指，自动下载。
- FXCM 公开小时线和分钟线，仅限个人使用，不进 git。地址 `https://candledata.fxcorporate.com/{H1|m1}/{品种}/{年}/{周}.csv.gz`，存成 `cache/{h1|m1}/{品种}_{年}_{周}.csv.gz`。
- 黄金小时线：[FeziweMelvin/XAUUSD-Gold-Price](https://github.com/FeziweMelvin/XAUUSD-Gold-Price)，路径见 `hourly.py`。

旧的体育预测代码在 git 历史 `7b030e2`。
