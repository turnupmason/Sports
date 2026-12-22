# Sports

拿 Pinnacle 去水后的价格当公平价，找其他 book 和 Kalshi/Polymarket 上的 +EV，先模拟下注，用 CLV 验证有没有 edge。不自动下单。

```bash
python3 test_ev.py                      # 自检
ODDS_API_KEY=... python3 ev.py snap basketball_nba
python3 ev.py scan basketball_nba       # 最新快照里的机会
python3 ev.py report basketball_nba     # 模拟注单的 CLV
```

`.github/workflows/snap.yml` 每天跑四次（两次早盘、两次收盘），把赔率和信号存进 `data/`。要先在 repo 的 Settings → Secrets and variables → Actions 里加 `ODDS_API_KEY`（the-odds-api.com 免费申请），且 workflow 在 main 上才会定时跑。

上真钱的门槛：模拟满 500 注，且平均 CLV 的 95% 区间下限大于 0。

## NBA 模型

```bash
pip install -r requirements.txt
python3 main.py update        # 下载比赛数据
python3 main.py predict       # 今天的比分和 ★ 信号，首发伤停自动获取，可用 --out/--in 改
python3 main.py prices 2027   # 抓本赛季已赛场次的真实价格
python3 main.py grade         # 给记录过的信号打分
python3 main.py profit 2027   # 用真实价格回测
python3 main.py backtest      # 和收盘盘口比
python3 main.py mine          # 因子挖掘报告
python3 test_nba.py           # 防偷看测试
```

两种信号，都只是模拟：

- **早盘**（当天 10 点前）：模型和 DraftKings 早盘差 3 分以上。回测有收盘优势，待实时验证。
- **临场**（10 点后）：对 Pinnacle 的盘口偏差模型。2026-27 赛季用真实价格回测没有盈利，只作对照。

加新因子：在 `factors.py` 的 `team` 或 `row` 里加一行，再跑 `mine` 和 `test_nba.py`。

比赛数据来自 [sportsdataverse/hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data)（CC BY 4.0）。
