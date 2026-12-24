#!/bin/sh
# 启用第二版记录程序：只换 forward_live/recorder.py 这一个文件，旧的原样留在 forward_live/v1/。不碰机器人、定时任务和已有记录。
# 只在休市时跑；定时任务每天本来就会启动 forward_live/recorder.py，不用另改。
set -e
cd "$(dirname "$0")/../.."
L=${LIVE:-forward_live}
test ! -e "$L/v1/recorder.py" || { echo "已经启用过了"; exit 1; }
ls "$L"/records/20*.jsonl >/dev/null 2>&1 && { echo "已经有第一版的正式记录，不能中途换（换了要另起一个开始日）"; exit 1; }
mkdir -p "$L/v1" && cp -p "$L/recorder.py" "$L/v1/recorder.py"
cp exec_review/forward/recorder.py "$L/recorder.py"
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$L/recorder.py"
echo "启用了第二版：六本影子账，从 $(grep -o 'START, MONEY.*= "[0-9-]*"' "$L/recorder.py" | grep -o '20[0-9-]*') 起记"
