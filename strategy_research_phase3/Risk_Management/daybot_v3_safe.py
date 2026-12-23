"""安全版的安全版：第二阶段冻结的 daybot_v3.py 一个字不改，在外面补 6 个洞（见 ../Risk_Management_Audit.md 第三节）。只用于验证，没有部署。
买什么、买多少仍然全部走冻结的 daybot_v2。配置读本目录的 recommended_risk_config.json（confirmed=false，所以不会开工）。
python3 daybot_v3_safe.py look   只看不下单"""
import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("daybot_v3", HERE.parents[1] / "strategy_research_phase2/Risk_Management/daybot_v3.py")
v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v3)
bot = v3.bot
v3.HERE, v3.STATE, v3.STOP = HERE, HERE / "state", HERE / "STOP"
v3.CFG = json.loads((HERE / "recommended_risk_config.json").read_text(encoding="utf-8"))

old = SimpleNamespace(limit=v3.limit, gate=v3.gate, call=v3.call, close_out=v3.close_out, flat=bot.flat, run=bot.subprocess.run)
BARS = ("bars_behind_minutes", "bars_missing_minutes", "daily_bars_missing_days")
BLIND = {}  # 现在有什么看不清：有就不许开仓、加仓，减仓平仓照做
CORP = {}  # 分红拆股：一天只问一次，平仓那一刻不再依赖行情服务器


def limit(name, bad, text):
    """洞 1：三条行情检查原来一启用就整次跳过，连减仓也不做。改成只记下来，由 gate() 拦开仓。"""
    if name not in BARS:
        return old.limit(name, bad, text)
    BLIND.pop(name, None)
    if bad:
        on = v3.CFG["limits"][name]["enabled"]
        v3.alert(text + ("，只许减仓" if on else "（阈值未启用，只记录）"))
        if on:
            BLIND[name] = text


def corp(url):
    try:
        CORP[url] = old.call("GET", url)
        BLIND.pop("分红拆股", None)
    except v3.NETWORK as e:
        CORP[url] = {"corporate_actions": {}}
        BLIND["分红拆股"] = f"分红拆股查不到：{e}"
        v3.alert(BLIND["分红拆股"] + "，只许减仓")


def call(method, url, body=None):
    """洞 2：原来每次平仓前都要去行情服务器查分红，那边一断，平仓就下不出去。"""
    if not url.startswith(bot.PAYOUT):
        return old.call(method, url, body)
    if url not in CORP:
        corp(url)
    return CORP[url]


def gate(symbol, have, want, orders):
    bad = [text for name, text in BLIND.items() if not (name == "daily_bars_missing_days" and symbol == v3.TRADE)]  # 日线只管波段
    if "分红拆股" in BLIND:  # 再问一次，好了下次就能开
        for url in list(CORP):
            corp(url)
        v3.S["splits"].clear()
    if bad:
        raise RuntimeError(f"不开新仓：{bad}")
    old.gate(symbol, have, want, orders)


def market():
    """洞 3：券商时钟查不到时，按本机钟判断开没开市，只许减仓。顺带：查询本身花的时间不算本机钟的错。"""
    t0 = v3.now()
    try:
        c = call("GET", f"{v3.BROKER}/clock")
    except v3.NETWORK as e:
        BLIND["时钟"] = f"券商时钟查不到：{e}"
        v3.alert(BLIND["时钟"] + "，只许减仓")
        return {"is_open": t0.weekday() < 5 and 570 <= t0.hour * 60 + t0.minute < 960, "next_open": (t0 + timedelta(days=1)).isoformat()}, 0.0
    BLIND.pop("时钟", None)
    t = v3.stamp(c["timestamp"])
    return c, max((t0 - t).total_seconds(), 0) + min((v3.now() - t).total_seconds(), 0)


def flat():
    """洞 4：没成交的开仓单还挂着、持仓是 0 时，原来的平仓直接返回，单子随后成交就过夜。先撤再平。"""
    try:
        v3.cancel([v3.TRADE])
    except v3.NETWORK as e:
        v3.alert(f"平仓前撤单出错：{e}")
    old.flat()


def close_out():
    """洞 5：收尾平仓原来只试一轮，断网就带着仓位退出。改成反复再来，直到真的空了或今天收市。"""
    while True:
        try:
            old.close_out()
            v3.cancel([v3.TRADE])
            if not v3.old.held() or not bot.ledger()[1][v3.TRADE]:  # 空了，或者剩下的不是自己买的
                return
        except (Exception, SystemExit) as e:
            v3.alert(f"收尾平仓出错：{e}")
        c, t = market()[0], v3.now()
        if not c["is_open"] and v3.stamp(c["next_open"]).astimezone(bot.NY).date() != t.date():
            return v3.alert(f"！！收市了，{v3.TRADE} 还没确认平掉，要人工去 Alpaca 看")
        v3.nap(5 if (t.hour, t.minute) >= (15, 58) else 60)


def run(cmd, **k):
    """洞 6：平仓从 15:59:03 开始，离收盘 57 秒，原来一个请求最多等 40 秒。除了拉行情，别的最多等 10 秒。"""
    if not any(x.startswith(bot.DATA) for x in cmd):
        cmd = list(cmd)
        cmd[cmd.index("-m") + 1] = "10"
    return old.run(cmd, **k)


for _k, _f in {"limit": limit, "call": call, "gate": gate, "market": market, "close_out": close_out}.items():
    setattr(v3, _k, _f)
bot.call, bot.flat = call, flat
bot.subprocess = SimpleNamespace(run=run, CalledProcessError=v3.subprocess.CalledProcessError)

if __name__ == "__main__":
    sys.exit(v3.main(sys.argv[1:] == ["look"]))
