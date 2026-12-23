#!/usr/bin/env bash
# 从头重算。行情缓存在 cache/us/（不进仓库），没有缓存时先跑“取数”那三行，只读、免费接口。总共约 10 分钟。
set -euo pipefail
cd "$(dirname "$0")"
par() { local p=() c; for c in "$@"; do python3 $c & p+=($!); done; for c in "${p[@]}"; do wait "$c"; done; }  # 同时跑，有一个失败就停
if [ "${1:-}" = "取数" ]; then
  python3 r_fallback.py    # 34 次回退的真实报价和成交
  python3 quotes_r.py      # 两列报价，约 25 分钟，可中断续跑
  python3 iex_get.py       # QQQ 单交易所分钟线
fi
python3 originals.py verify
python3 r_cross.py                                   # 44 只 ETF × 4 种成本（吃满 4 核，单独跑）
par "r_main.py" "r_general.py" "r_port.py"
par "r_stats.py" "r_iex.py" "r_forward.py" "forward_status.py"
par "r_cost.py" "r_tax.py full" "r_extra.py"
par "r_mc.py" "r_lookahead.py"
python3 r_tax.py roll
python3 build_dash.py
python3 run_tests.py
python3 report.py
python3 manifest.py
