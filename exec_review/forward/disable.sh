#!/bin/sh
# 停用第二版：把第一版原样放回去。已经记下的行一条不删。
set -e
cd "$(dirname "$0")/../.."
L=${LIVE:-forward_live}
test -e "$L/v1/recorder.py" || { echo "没有启用过"; exit 1; }
cp -p "$L/v1/recorder.py" "$L/recorder.py" && rm "$L/v1/recorder.py" && rmdir "$L/v1"
echo "已放回第一版"
