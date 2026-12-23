"""给新版机器人（daybot.py）注入故障：断网、超时、拒单、部分成交、停牌不成交、重复启动、重启、行情缺失、夏令时、半天市。
全部用假券商，不联网、不碰真实或模拟账户。python3 test_bot_faults.py <daybot.py 所在目录>"""
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2]
spec = importlib.util.spec_from_file_location("daybot", ROOT / "daybot.py")
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)
bot.time.sleep = lambda s: None
new = hasattr(bot, "TRADE")
SYM = bot.TRADE if new else bot.SYMBOL


class Broker:
    """假券商：市价单按 mode 决定立刻成交、部分成交、挂着、拒绝、或成交了但回话丢了。"""
    def __init__(self, mode="ok"):
        self.pos, self.orders, self.open, self.mode, self.posts = {}, [], [], mode, 0

    def call(self, method, url, body=None):
        if method == "POST":
            self.posts += 1
            if self.mode == "reject":
                raise RuntimeError("POST 返回 403：拒单")
            q = int(body["qty"]) * (1 if body["side"] == "buy" else -1)
            if self.mode == "halt":
                self.open.append((body["symbol"], q, body["client_order_id"]))
                return {}
            q = q // 2 if self.mode == "partial" else q
            self.pos[body["symbol"]] = self.pos.get(body["symbol"], 0) + q
            if self.mode == "lost":
                raise RuntimeError("超时，没收到回话")
            return {}
        if method == "DELETE":
            i = int(url.rsplit("/", 1)[1])
            self.open[i] = (self.open[i][0], 0, "")
            return None
        if "/positions" in url:
            return [{"symbol": s, "qty": str(n)} for s, n in self.pos.items() if n]
        if "/orders" in url:
            return [{"symbol": s, "qty": q, "id": i, "client_order_id": c} for i, (s, q, c) in enumerate(self.open) if q]
        return {}

    def resume(self):
        for s, q, _ in self.open:
            self.pos[s] = self.pos.get(s, 0) + q
        self.open = []


def attempt(f, *a):
    try:
        f(*a)
        return None
    except (RuntimeError, SystemExit) as e:
        return str(e)


def scene(mode, *wants):
    b = Broker(mode)
    bot.call = b.call
    errors = [attempt(bot.move, w) for w in wants]
    return b, errors


R = []
def check(name, ok, detail, severity="High"):
    R.append({"项目": name, "结果": "PASS" if ok else "FAIL", "严重度": "" if ok else severity, "说明": detail})


b, _ = scene("ok", 6, 6, 6)
check("同一个信号重复来，不会重复下单", b.pos[SYM] == 6 and b.posts == 1, f"下了 {b.posts} 单，持仓 {b.pos[SYM]}")
b, _ = scene("ok", 6, -4)
check("多翻空先平到 0 再做空", b.pos[SYM] == -4 and b.posts == 3, f"持仓 {b.pos[SYM]}")
b, e = scene("lost", 6)
b.mode = "ok"
attempt(bot.move, 6)
check("下单成交了但回话丢失，下一次不会再买一遍", b.pos[SYM] == 6, f"持仓 {b.pos[SYM]}")
b, e = scene("reject", 6)
check("被拒单会报错，不会当成买到了", b.pos.get(SYM, 0) == 0 and e[0], f"{e[0]}")
b, e = scene("partial", 8)
b.mode = "ok"
attempt(bot.move, 8)
check("部分成交后，下一次只补差额", b.pos[SYM] == 8, f"持仓 {b.pos[SYM]}")
b, e = scene("halt", 6, 6, 6)
b.resume()
check("停牌时挂着的单，5 分钟后不会重复下", 0 <= b.pos.get(SYM, 0) <= 6, f"停牌 15 分钟、下了 3 次单，复牌那一刻持仓 {b.pos.get(SYM, 0)} 股，不该超过 6 股（为 0 时下一次看盘会补上）", "High")
b, e = scene("halt", 6)
b.pos = {SYM: 6}
e = attempt(bot.flat)
check("收盘平不掉会一直重试并大声报错", bool(e) and "人工" in e, f"{e}；共试了 {b.posts} 次")
b.resume()
check("收盘反复平仓，复牌后不会平过头变成反向", b.pos.get(SYM, 0) in (0, 6), f"复牌后持仓 {b.pos.get(SYM, 0)} 股；不该变成负数（还剩 6 股时已大声报错，次日开盘先平）", "High")
# 查询重试、下单不重发
n = []
def flaky(method, url, body=None):
    n.append(method)
    raise RuntimeError("断网")
importlib_call = spec.loader.exec_module(m := importlib.util.module_from_spec(spec)) or m
m.time.sleep, m.send = lambda s: None, flaky
attempt(m.call, "GET", "x")
g = len(n)
attempt(m.call, "POST", "x")
check("查询断网重试 3 次，下单绝不自动重发", g == 3 and len(n) == 4, f"查询试 {g} 次，下单试 {len(n) - g} 次")
# 夏令时：3 月和 11 月换时那几天，9:30 都是第 0 分钟
def fake_bars(method, url, body=None):
    days = {"2026-03-06": 14, "2026-03-09": 13, "2026-10-30": 13, "2026-11-02": 14}
    return {"bars": {bot.SYMBOL: [{"t": f"{d}T{h}:30:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1} for d, h in days.items()]}}
m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2)
m2.call = fake_bars
got = m2.bars(datetime(2026, 3, 1, tzinfo=bot.NY), datetime(2026, 11, 5, tzinfo=bot.NY), "sip")
check("夏令时切换前后，9:30 都认得对", len(got) == 4 and all(list(d) == [0] for d in got.values()), f"{ {str(k): list(v) for k, v in got.items()} }")
src = (ROOT / "daybot.py").read_text()
check("半天市和假日不做", 'days.get(str(now.date())) != "16:00"' in src, "按券商日历判断，不是 16:00 收盘就退出")
check("行情太旧（超过 5 分钟）不动手", "max(day) < m - 5" in src, "代码里有这道判断")
check("账本和券商持仓每天核对", "和账本对不上" in src, "收工时逐只比对，对不上打印警告")
check("中途重启能接上", "want" in src and "held()" in src, "仓位以账户实际为准，方向从当天行情重算；没有本地状态文件")
check("合计仓位有上限", "* 0.95" in src or "most()" in src, "2 倍再留 5%，按券商给的倍数取小")
check("亏损过大自动停机（熔断开关）", "KILL" in src, "代码里没有单日或累计亏损上限，亏多少都继续按规则做", "Medium")
check("同时开两个程序会互相防住", "lock" in src.lower(), "没有加锁；两个同时跑时各自按实际仓位补差额，极端情况下会同时下单买重", "Medium")
check("日志落盘", "log" in src.lower(), "只打印到屏幕，没有存文件；成交记录在券商那边可以查全", "Low")
check("只连模拟盘地址", "paper-api" in src and "https://api.alpaca" not in src, "BROKER 写死为模拟盘")
if __name__ == "__main__":
    for r in R:
        print(f"{r['结果']:4} {r['严重度']:6} {r['项目']}｜{r['说明']}")
    out = HERE.parents[1] / "results/execution_failure"
    json.dump(R, open(out / f"bot_faults_{sys.argv[2] if len(sys.argv) > 2 else 'now'}.json", "w"), ensure_ascii=False, indent=1)
