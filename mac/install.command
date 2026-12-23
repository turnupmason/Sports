#!/bin/bash
# 双击安装：把机器人装进“用户目录/EA”，每个交易日自动开工。再双击一次就是升级。
set -eu
SRC="$(cd "$(dirname "$0")/.." && pwd)"
APP="$HOME/EA"   # 不放“下载”或“文稿”，后台程序读不了那两个文件夹
JOB="$HOME/Library/LaunchAgents/com.ea.daybot.plist"
trap 'echo; echo "没装成，把上面的字截图发过来。"; read -r -p "按回车关闭" _ || true' ERR

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
  echo "这台 Mac 还没有 Python。会弹出安装窗口，点“安装”，装完再双击一次本文件。"
  xcode-select --install || true
  exit 0
fi
mkdir -p "$APP/cache" "$HOME/Library/LaunchAgents"
cp "$SRC/daybot.py" "$APP/daybot.py"
command -v python3 > "$APP/python.txt"  # 后台启动时找不到别处装的 Python，记下位置

if [ ! -s "$APP/cache/alpaca.curl" ]; then
  echo "粘贴 Alpaca 模拟盘的 API Key（PK 开头），回车："
  read -r KEY
  echo "粘贴 Secret（不会显示出来），回车："
  read -r -s SECRET
  case "$KEY$SECRET" in *[!A-Za-z0-9/+=]*|"") echo "钥匙里有奇怪的字符，重新双击再来一次。"; false;; esac
  case "$KEY" in PK*) ;; *) echo "这不是模拟盘的钥匙（要 PK 开头）。"; false;; esac
  (umask 077; printf 'header = "APCA-API-KEY-ID: %s"\nheader = "APCA-API-SECRET-KEY: %s"\n' "$KEY" "$SECRET" > "$APP/cache/alpaca.curl")
fi

# 每 5 分钟看一次：美东工作日 9:00–15:55 没在跑就启动，所以断电、崩溃、睡醒都会自己接上
cat > "$APP/run.sh" <<'RUN'
#!/bin/bash
cd "$(dirname "$0")"
now=$(TZ=America/New_York date +%u%H%M)
[ "${now:0:1}" -le 5 ] && [ "${now:1}" -ge 0900 ] && [ "${now:1}" -le 1555 ] || exit 0
today=$(TZ=America/New_York date +%F)
[ "$(cat done.txt 2>/dev/null)" = "$today" ] && exit 0
echo "== $today $(TZ=America/New_York date +%T)" >> log.txt
caffeinate -i "$(cat python.txt)" -u daybot.py >> log.txt 2>&1
tail -1 log.txt | grep -q "不开市" && echo "$today" > done.txt
exit 0
RUN
cat > "$APP/看状态.command" <<'RUN'
#!/bin/bash
cd "$(dirname "$0")"
python3 daybot.py look
echo; echo "最近记录："; tail -20 log.txt 2>/dev/null || echo "还没跑过"
read -r -p "按回车关闭" _
RUN
cat > "$APP/停止.command" <<'RUN'
#!/bin/bash
launchctl bootout "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.ea.daybot.plist" 2>/dev/null
rm -f "$HOME/Library/LaunchAgents/com.ea.daybot.plist"
echo "机器人已停。手上的仓位不会自动卖，要平仓请到 Alpaca 网页点。再双击安装文件就能重新开。"
read -r -p "按回车关闭" _
RUN
chmod +x "$APP/run.sh" "$APP/看状态.command" "$APP/停止.command"
cat > "$JOB" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>com.ea.daybot</string>
<key>ProgramArguments</key><array><string>/bin/bash</string><string>$APP/run.sh</string></array>
<key>StartInterval</key><integer>300</integer>
<key>RunAtLoad</key><true/>
</dict></plist>
PLIST
echo "试连一下账户……"
(cd "$APP" && python3 daybot.py look)
launchctl bootout "gui/$(id -u)" "$JOB" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$JOB"
echo
echo "装好了。交易日自动开工，Mac 要插电、不合盖、不关机。"
echo "看状态、停止都在 $APP 里，双击就行。"
read -r -p "按回车关闭" _ || true
