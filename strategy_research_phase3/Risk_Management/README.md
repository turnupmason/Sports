# 安全版的独立验证环境（没有部署）

第二阶段的 `daybot_v3.py` 是冻结的，一个字没改。`daybot_v3_safe.py` 在外面包一层，补 6 个洞。买卖规则仍然全部走冻结的 `daybot_v2.py`。

| 文件 | 做什么 |
|---|---|
| `daybot_v3_safe.py` | 安全版。`confirmed=false`，所以只能 `look`，不会开工 |
| `recommended_risk_config.json` | 推荐配置。13 条里 11 条拦开仓，2 条只报警，每条写了依据。**`confirmed` 由用户本人改** |
| `replay_limits.py` | 把限制放进 2016-02 至 2026-12 的回放，算触发次数和代价 |
| `../Tests/test_risk3.py` | 故障注入，用第二阶段的假券商，不联网 |

## 怎么跑
```
python3 Risk_Management/replay_limits.py   # 约 15 秒，写 Raw_Results/risk_limits.csv 和 risk_limits_replay.csv
python3 Tests/test_risk3.py                # 约 35 秒，写 Raw_Results/risk_tests.csv
```

## 注意
- 紧急停机：在 `daybot_v3_safe.py` 旁边建空文件 `STOP`。
- 日志和锁在本目录 `state/`，和第二阶段的不是同一把锁。**两版不能同时跑，也不能和正在跑的 `daybot.py` 同时跑。**
- 换到这一版要用户同意，还要先让旧机器人停一天（第二阶段 README“怎么用”第 3 条）。
- 每条限制的结论见 `../Risk_Management_Audit.md`。
