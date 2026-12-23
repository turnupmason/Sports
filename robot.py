"""自动交易：每月算一次该买哪些 ETF、各买多少，在 Alpaca 模拟盘下单。
60% 股票（一半给近一年涨得最强的 5 个行业，一半给四个因子 ETF），20% 国债，20% 黄金。规则来自 stocks.py，用 1963–2004 年选定。
python robot.py              只看计划，不下单
python robot.py go           开盘时下单，同一个月重复运行不会重复买
python robot.py backtest     用真实 ETF 价格回测（2016 年起）
登录信息放在 cache/alpaca.curl（不进仓库）；没有这个文件就靠环境的网络代理加上。"""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

BROKER = "https://paper-api.alpaca.markets/v2"  # 只有模拟盘。上真钱是另一个地址，要先由用户决定
DATA = "https://data.alpaca.markets/v2/stocks/bars"
INDUSTRY = {"SMH": "半导体", "IGV": "软件", "FDN": "互联网", "IYZ": "电信", "IBB": "生物科技", "XPH": "制药", "IHI": "医疗器械", "IHF": "医疗服务", "KRE": "地区银行",
            "KIE": "保险", "IAI": "券商", "XRT": "零售", "ITB": "建房", "XOP": "油气开采", "OIH": "油田服务", "XME": "采矿", "GDX": "金矿", "ITA": "军工航空", "IYT": "运输",
            "XLU": "公用事业", "XLP": "日用品", "IYR": "房地产", "XLB": "化工材料", "SLX": "钢铁", "PEJ": "休闲", "PBJ": "食品"}  # 都在 2006 年以前上市，不是看今天的涨幅挑的
FACTOR = {"MTUM": "动量", "VLUE": "便宜", "QUAL": "赚钱能力", "USMV": "低波动"}
SAFE = {"IEF": 0.20, "GLD": 0.20}
STOCKS, TOP = 0.60, 5
NAMES = INDUSTRY | FACTOR | {"IEF": "国债", "GLD": "黄金"}
KEYS = Path(__file__).parent / "cache" / "alpaca.curl"
IGNORE = 0.01  # 差不到本金 1% 的不动


def call(method, url, body=None):
    cmd = ["curl", "-sS", "-m", "40", "-X", method, "-w", "\n%{http_code}", url]
    if KEYS.exists():
        cmd += ["-K", str(KEYS)]
    if body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(body)]
    text, code = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.rsplit("\n", 1)
    if not code.startswith("2"):
        raise RuntimeError(f"{method} {url.split('?')[0]} 返回 {code}：{text[:300]}")
    return json.loads(text) if text else None


def closes(start):
    """每天的收盘价，已算进分红和拆股。"""
    rows, token = [], None
    end = (pd.Timestamp.now("UTC") - pd.Timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")  # 免费版要晚 15 分钟
    while True:
        q = {"symbols": ",".join(NAMES), "timeframe": "1Day", "start": start, "end": end, "adjustment": "all", "limit": 10000}
        page = call("GET", f"{DATA}?{urlencode(q | ({'page_token': token} if token else {}))}")
        rows += [(k, b["t"][:10], b["c"]) for k, v in page["bars"].items() for b in v]
        token = page.get("next_page_token")
        if not token:
            break
    d = pd.DataFrame(rows, columns=["品种", "日", "价"])
    d["日"] = pd.to_datetime(d.日)
    return d.pivot(index="日", columns="品种", values="价").reindex(columns=list(NAMES))


def targets(month):
    """month：每个月底的收盘价，最后一行是最近一个走完的月。返回 {品种: 占本金}。"""
    score = (month[list(INDUSTRY)].iloc[-2] / month[list(INDUSTRY)].iloc[-13] - 1).dropna()  # 近一年涨幅，跳过最近一个月
    if len(score) < 20 or month[list(FACTOR) + list(SAFE)].iloc[-1].isna().any():
        raise RuntimeError("价格不全，不交易")
    best = score.nlargest(TOP).index
    return dict.fromkeys(best, STOCKS / 2 / TOP) | dict.fromkeys(FACTOR, STOCKS / 2 / len(FACTOR)) | SAFE


def orders(want, have, equity):
    """have：{品种: (股数, 市值)}。先卖后买；不在计划里的全部卖掉。返回 [(品种, 方向, {股数或金额})]。"""
    sell, buy = [], []
    for k in sorted(set(want) | set(have)):
        qty, value = have.get(k, (0, 0.0))
        gap = want.get(k, 0) * equity - value
        if k not in want:
            sell.append((k, "sell", {"qty": str(qty)}))
        elif abs(gap) >= max(IGNORE * equity, 1) or not qty:
            (buy if gap > 0 else sell).append((k, "buy" if gap > 0 else "sell", {"notional": f"{abs(gap):.2f}"}))
    return sell + buy


def finished(d, today):
    """只留走完的月份的月底价。"""
    return d[d.index < today.replace(day=1)].ffill(limit=5).resample("ME").last()


def trade(go):
    today = pd.Timestamp.now("America/New_York").tz_localize(None).normalize()
    d = closes(f"{today - pd.Timedelta(days=430):%Y-%m-%d}")
    if d.index[-1] < today - pd.Timedelta(days=6):
        raise RuntimeError(f"价格只到 {d.index[-1].date()}，太旧，不交易")
    want = targets(finished(d, today))
    equity = float(call("GET", f"{BROKER}/account")["equity"])
    have = {p["symbol"]: (p["qty"], float(p["market_value"])) for p in call("GET", f"{BROKER}/positions")}
    todo = orders(want, have, 0.99 * equity)  # 留 1% 现金，免得价格一动最后一笔买不进
    print(f"模拟账户 {equity:,.0f} 美元")
    for k, w in want.items():
        print(f"  {k:5}{NAMES[k]}：目标 {w:.1%}，现在 {have.get(k, (0, 0))[1] / equity:.1%}")
    print("要做的：", "；".join(f"{'买' if s == 'buy' else '卖'} {k} {x.get('notional') or x['qty'] + ' 股'}" for k, s, x in todo) or "不用动")
    if not go or not todo:
        return
    if not call("GET", f"{BROKER}/clock")["is_open"]:
        sys.exit("现在没开盘，没有下单")
    if call("GET", f"{BROKER}/orders?status=open"):
        sys.exit("还有没成交的单子，没有下单")
    used = {o["client_order_id"] for o in call("GET", f"{BROKER}/orders?status=all&limit=500")}
    for side in ("sell", "buy"):
        for k, s, x in todo:
            tag = f"{today:%Y%m}-{side}-{k}"  # 同一个月同一样只下一次
            if s == side and tag not in used:
                call("POST", f"{BROKER}/orders", {"symbol": k, "side": s, "type": "market", "time_in_force": "day", "client_order_id": tag} | x)
        for _ in range(30):  # 卖完有了现金再买
            left = call("GET", f"{BROKER}/orders?status=open")
            if not left:
                break
            time.sleep(2)
        else:
            sys.exit(f"还有 {len(left)} 张单子没成交，先停下")
    print("全部成交")


def backtest():
    d = closes("2016-01-01")
    m = finished(d, pd.Timestamp.now().normalize())
    r = d.ffill(limit=5).pct_change(fill_method=None)
    out, have = [], pd.Series(0.0, d.columns)
    for i in range(13, len(m) + 1):
        want = pd.Series(targets(m.iloc[:i])).reindex(d.columns).fillna(0)
        days = r[(r.index > m.index[i - 1]) & (r.index <= m.index[i - 1] + pd.offsets.MonthEnd(1))]
        for j, (t, x) in enumerate(days.fillna(0).iterrows()):
            gain = (have * x).sum()
            have = have * (1 + x) / (1 + gain)
            if j == 0:  # 下个月头一天收盘成交
                gain -= (want - have).abs().sum() * 0.0005
                have = want
            out.append((t, gain))
    x = pd.Series(dict(out)).iloc[1:]
    level = (1 + x).cumprod()
    print(f"{x.index[0].date()} 到 {x.index[-1].date()}：年化 {level.iloc[-1] ** (252 / len(x)) - 1:+.1%}，波动 {x.std() * 252 ** 0.5:.1%}，最大回撤 {(level / level.cummax() - 1).min():.1%}")
    print("每年", ((1 + x).groupby(x.index.year).prod() - 1).map("{:+.1%}".format).to_dict())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    backtest() if what == "backtest" else trade(what == "go")
