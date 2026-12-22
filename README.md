# Sports

拿 Pinnacle 去水后的价格当公平价，找其他 book 和 Kalshi/Polymarket 上的 +EV，先模拟下注，用 CLV 验证有没有 edge。不自动下单。

```bash
python3 test_ev.py                      # 自检
ODDS_API_KEY=... python3 ev.py snap basketball_nba
python3 ev.py scan basketball_nba       # 最新快照里的机会
python3 ev.py report basketball_nba     # 模拟注单的 CLV
```

`.github/workflows/snap.yml` 每天抓四次并存进 `data/`。要先在 repo 的 Settings → Secrets and variables → Actions 里加 `ODDS_API_KEY`（the-odds-api.com 免费申请），且 workflow 在 main 上才会定时跑。

上真钱的门槛：模拟满 500 注，且平均 CLV 的 95% 区间下限大于 0。

## NBA 比分模型

```bash
pip install -r requirements.txt
python3 main.py update                                  # 下载比赛数据
python3 main.py predict --out "Shai Gilgeous-Alexander" # 今天的比分，手动标伤停
python3 main.py grade                                   # 给记录过的预测打分
python3 main.py backtest                                # 2021–2026 赛季和收盘盘口比
python3 main.py mine                                    # 因子挖掘报告
python3 test_nba.py                                     # 防偷看测试
```

两层：`score_model` 只用赛前基本面和因子预测比分；`edge_model` 再预测盘口会错多少分。
每个赛季的预测只用更早的赛季训练。加新因子：在 `factors.py` 的 `team` 或 `row` 里加一行，再跑 `mine` 和 `test_nba.py`。

比赛数据来自 [sportsdataverse/hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data)（CC BY 4.0）。
