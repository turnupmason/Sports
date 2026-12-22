"""NBA/MLB 赔率比价与模拟下注。用法：
  python ev.py snap basketball_nba    抓一次赔率存进 data/（需要环境变量 ODDS_API_KEY）
  python ev.py scan basketball_nba    列出最新一次快照里的 +EV 机会
  python ev.py report basketball_nba  从全部快照重算模拟注单和 CLV
"""
import gzip
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist, mean, stdev

DATA = Path(__file__).parent / "data"
SHARP = "pinnacle"
# 免费版能拿到的；Caesars、Fanatics 要付费。超过 10 家额度翻倍
BOOKS = [SHARP, "draftkings", "fanduel", "betmgm", "betrivers", "espnbet",
         "kalshi", "polymarket", "polymarket_us"]
MARKETS = ["h2h", "spreads", "totals"]
# 交易所吃单费率，每份合约收 费率*p*(1-p)。polymarket_us 的费率未核实，暂按国际版
FEES = {"kalshi": 0.07, "polymarket": 0.05, "polymarket_us": 0.05}
MIN_EV = 0.02
MAX_EV = 0.10  # 再高多半是盘口过期或数据错，不当机会
MAX_STALE = timedelta(minutes=15)  # 两边报价时间差太多，比出来的 EV 是假的
CLOSE_WINDOW = timedelta(hours=2)  # 开赛前这段时间内的快照才算收盘价
# shortcut: 盘口移动后用正态分布换算收盘概率，标准差是经验值；攒够赛果后用真实数据拟合
SD = {"basketball_nba": {"spreads": 12.0, "totals": 18.0},
      "baseball_mlb": {"totals": 4.4}}
Z = NormalDist()


def when(text):
    return datetime.fromisoformat(text)


def devig(decimals):
    """幂法去水：解 k 使 sum(p**k)=1。按比例去水会高估冷门。"""
    raw = [1 / d for d in decimals]
    lo, hi = 0.1, 10.0
    for _ in range(60):
        k = (lo + hi) / 2
        if sum(p ** k for p in raw) > 1:
            lo = k
        else:
            hi = k
    return [p ** k for p in raw]


def net_decimal(book, decimal):
    p = 1 / decimal
    return 1 / (p + FEES.get(book, 0) * p * (1 - p))


def fair_lines(game):
    """{市场: {(队名或 Over/Under, 盘口): (公平概率, 报价时间)}}，以 Pinnacle 去水为准。"""
    lines = {}
    for book in game["bookmakers"]:
        if book["key"] != SHARP:
            continue
        for m in book["markets"]:
            if m["key"] in MARKETS and len(m["outcomes"]) == 2:
                probs = devig([o["price"] for o in m["outcomes"]])
                lines[m["key"]] = {(o["name"], o.get("point")): (p, when(m["last_update"]))
                                   for o, p in zip(m["outcomes"], probs)}
    return lines


def find_bets(snapshot):
    """每场每个市场最多留 EV 最高的一注，避免同一判断重复计数。"""
    taken, best = when(snapshot["taken_at"]), {}
    for game in snapshot["games"]:
        if when(game["commence_time"]) <= taken:
            continue  # 接口会混入进行中的比赛
        fair = fair_lines(game)
        for book in game["bookmakers"]:
            if book["key"] == SHARP:
                continue
            for m in book["markets"]:
                for o in m["outcomes"]:
                    side = (o["name"], o.get("point"))
                    if side not in fair.get(m["key"], {}):
                        continue
                    prob, updated = fair[m["key"]][side]
                    if abs(when(m["last_update"]) - updated) > MAX_STALE:
                        continue
                    price = net_decimal(book["key"], o["price"])
                    ev = prob * price - 1
                    key = (game["id"], m["key"])
                    if MIN_EV <= ev <= MAX_EV and ev > best.get(key, {"ev": 0})["ev"]:
                        best[key] = {"ev": ev, "taken": taken, "book": book["key"],
                                     "market": m["key"], "name": o["name"], "point": o.get("point"),
                                     "price": price, "fair": prob,
                                     "game": f'{game["away_team"]} @ {game["home_team"]}',
                                     "start": game["commence_time"]}
    return best


def closing_prob(sport, bet, lines):
    """收盘时这一注的公平概率；盘口动过就换算到下注时的盘口，换不了返回 None。"""
    for (name, point), (prob, _) in lines.get(bet["market"], {}).items():
        if name != bet["name"]:
            continue
        if point == bet["point"]:
            return prob
        sd = SD.get(sport, {}).get(bet["market"])
        if sd is None:
            return None
        gain = point - bet["point"] if name == "Over" else bet["point"] - point
        return Z.cdf(Z.inv_cdf(prob) + gain / sd)
    return None


def replay(sport, snapshots):
    """按时间重放快照：首次出现的机会记为一注，再拿收盘价算 CLV。"""
    bets, close = {}, {}
    for snap in snapshots:
        for key, bet in find_bets(snap).items():
            bets.setdefault(key, bet)
        taken = when(snap["taken_at"])
        for game in snap["games"]:
            if timedelta(0) < when(game["commence_time"]) - taken <= CLOSE_WINDOW:
                for market, lines in fair_lines(game).items():
                    close[game["id"], market] = (taken, {market: lines})
    for key, bet in bets.items():
        taken, lines = close.get(key, (bet["taken"], {}))
        # 下注和收盘是同一张快照时没有信息量
        prob = closing_prob(sport, bet, lines) if taken > bet["taken"] else None
        bet["clv"] = None if prob is None else prob * bet["price"] - 1
    return list(bets.values())


def load(sport):
    files = sorted((DATA / sport).glob("*.json.gz"))
    if not files:
        sys.exit(f"还没有 {sport} 的快照，先运行 snap")
    for f in files:
        yield json.loads(gzip.decompress(f.read_bytes()))


def snap(sport):
    query = urllib.parse.urlencode({"bookmakers": ",".join(BOOKS), "markets": ",".join(MARKETS),
                                    "oddsFormat": "decimal"})
    request = urllib.request.Request(f"https://api.the-odds-api.com/v4/sports/{sport}/odds?{query}",
                                     headers={"x-api-key": os.environ["ODDS_API_KEY"]})
    with urllib.request.urlopen(request, timeout=30) as r:
        games, left = json.load(r), r.headers.get("x-requests-remaining")
    print(f"{sport}: {len(games)} 场，本月剩余额度 {left}")
    if not games:
        return
    seen = {b["key"] for g in games for b in g["bookmakers"]}
    print("没有返回的 book：", ", ".join(b for b in BOOKS if b not in seen) or "无")
    if SHARP not in seen:
        print(f"警告：没有 {SHARP}，这次快照算不出公平价")
    now = datetime.now(timezone.utc)
    out = DATA / sport / f"{now:%Y%m%dT%H%M%SZ}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps({"taken_at": now.isoformat(), "games": games}).encode()))


def scan(sport):
    *_, last = load(sport)
    print("快照时间", last["taken_at"])
    for b in sorted(find_bets(last).values(), key=lambda b: -b["ev"]):
        point = "" if b["point"] is None else f' {b["point"]:g}'
        print(f'{b["ev"]:+.1%}  {b["book"]:<15}{b["market"]:<8}{b["name"]}{point} @ {b["price"]:.3f}'
              f'（公平概率 {b["fair"]:.1%}） {b["game"]} {b["start"]}')


def report(sport):
    bets = replay(sport, load(sport))
    clv = [b["clv"] for b in bets if b["clv"] is not None]
    print(f"模拟注数 {len(bets)}，其中有收盘价可比 {len(clv)}")
    if len(clv) > 1:
        print(f"平均 CLV {mean(clv):+.2%} ± {1.96 * stdev(clv) / len(clv) ** 0.5:.2%}（95% 区间），"
              f"优于收盘 {mean(c > 0 for c in clv):.0%}")
    print("满 500 注且区间下限大于 0，才考虑上真钱。")


if __name__ == "__main__":
    commands = {"snap": snap, "scan": scan, "report": report}
    if len(sys.argv) != 3 or sys.argv[1] not in commands or sys.argv[2] not in SD:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2])
