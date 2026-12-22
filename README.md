# EA

MT5 自动交易。默认是**持有模式**：只做多股指和黄金，按波动控制仓位。所有主动策略都没通过封存期考试。先用模拟盘。

```bash
pip install -r requirements.txt
python3 ea.py                # EA 两种模式的回测
python3 factors.py           # 日线外汇因子（63 个）
python3 portfolio.py         # 日线组合，--final 为 2019 年以后
python3 intraday.py          # 58 种 EA 思路 × 3 类市场，小时线
python3 night.py             # 夜盘剥头皮挂单版
python3 grid.py              # 网格马丁的结局
python3 learn.py             # 机器学习组合，--final 为 2020 年以后
python3 test_fx.py && python3 test_ea.py
```

## 封存期成绩（扣完成本，夏普，及格线 0.5）

| 策略 | 封存期 | 结果 |
|---|---|---|
| 组合 C：外汇趋势、利差、股指趋势 | 2019–2026 | 0.35，不及格 |
| 组合 D：机器学习直盘、机器学习黄金、黄金周五 | 2020–2025.6 | 0.37，不及格 |

封存期都已经打开过，以后改规则只能靠模拟盘验证。

持有模式 2005–2025 年夏普 0.68，最大回撤 27%。它不是盲测：纳指和黄金是事后知道涨得好的品种。

## 装 EA

1. 把 `MultiStrategy.mq5` 放进 MT5 的 `MQL5/Experts`，在 MetaEditor 里编译。
2. 按你的平台改 `Symbols` 里的品种名。
3. 挂到模拟账户的任意一张图上。每 7 天调一次仓。

- 真实账户默认拒绝运行。
- 净值从最高点回撤 15% 就全平停机，要手动删除全局变量才能重启。回测里 21 年触发 5 次。出金也会被算成回撤。
- `HoldOnly=false` 切换到三策略组合，要在 `Symbols` 里加外汇品种。MT5 测试器用今天的隔夜利息，历史成绩以 `ea.py` 为准。

## 数据

- FRED：日线汇率、利率、股指，自动下载。
- FXCM 公开小时线，仅限个人使用，不进 git。地址 `https://candledata.fxcorporate.com/H1/{品种}/{年}/{周}.csv.gz`，存成 `cache/h1/{品种}_{年}_{周}.csv.gz`。
- 黄金小时线：[FeziweMelvin/XAUUSD-Gold-Price](https://github.com/FeziweMelvin/XAUUSD-Gold-Price)，路径见 `hourly.py`。

旧的体育预测代码在 git 历史 `7b030e2`。
