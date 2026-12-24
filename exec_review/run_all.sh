#!/usr/bin/env bash
# 从头重算，约 8 分钟。行情缓存在 cache/us/（不进仓库）；没有时先跑“取数”，只读免费接口，约 2 小时，可中断续跑。
# 不下单，不碰正在跑的机器人和 forward_live。
set -euo pipefail
cd "$(dirname "$0")/scripts"
par() { local p=() c; for c in "$@"; do python3 $c & p+=($!); done; for c in "${p[@]}"; do wait "$c"; done; }  # 同时跑，有一个失败就停
if [ "${1:-}" = "取数" ]; then python3 get_exec.py quotes; python3 get_exec.py trades; python3 get_exec.py bplus; fi
python3 seal.py verify                      # 登记和输入一个没变
python3 ../../phase3_review/originals.py verify   # 旧阶段文件一个没变
python3 patch_engine.py                     # 从旧引擎生成 engine_x.py，差异在 engine_x.diff
par "s12_base.py" "s3_short.py fixed"
python3 s3_short.py random
python3 s3_short.py window
par "s4_exec.py" "s5_risk.py minute" "export43.py" "s6_forward.py"
par "s5_risk.py mc" "s5_risk.py tax"
python3 tests_run.py
python3 x_report.py
python3 pack.py
