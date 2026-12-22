"""每场比赛开赛前的真实价格：DraftKings 开盘和收盘（来自 ESPN），Polymarket 开赛前一分钟。存进 data/prices.csv。"""
import json
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import ev
import nba

FILE = ev.DATA / "prices.csv"
SLUG = dict(zip(range(1, 31), "atl bos nop chi cle dal den det gsw hou ind lac lal mia mil min bkn nyk orl phi phx "
                               "por sac sas okc uta was tor mem cha".split()))


def get(url, **query):
    request = urllib.request.Request(url + "?" + urllib.parse.urlencode(query), headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 2:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise


def decimal(american):
    if american in (None, "OFF"):
        return None
    a = 100.0 if american == "EVEN" else float(american)
    return 1 + (a / 100 if a > 0 else 100 / -a)


def draftkings(game_id):
    data = get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary", event=game_id) or {}
    out = {}
    for book in data.get("pickcenter") or []:
        for when in ("open", "close"):
            side = lambda market, who: (book.get(market, {}).get(who) or {}).get(when) or {}
            number = lambda x: float(x["line"].lstrip("ou")) if x.get("line") not in (None, "OFF") else None
            out |= {f"dk_{when}_spread": number(side("pointSpread", "home")), f"dk_{when}_total": number(side("total", "over")),
                    f"dk_{when}_home": decimal(side("pointSpread", "home").get("odds")),
                    f"dk_{when}_away": decimal(side("pointSpread", "away").get("odds")),
                    f"dk_{when}_over": decimal(side("total", "over").get("odds")),
                    f"dk_{when}_under": decimal(side("total", "under").get("odds")),
                    f"dk_{when}_ml_home": decimal(side("moneyline", "home").get("odds")),
                    f"dk_{when}_ml_away": decimal(side("moneyline", "away").get("odds"))}
        break
    return out


def polymarket_event(g):
    found = get("https://gamma-api.polymarket.com/events",
                slug=f"nba-{SLUG[g.away_id]}-{SLUG[g.home_id]}-{g.game_date:%Y-%m-%d}")
    return found[0] if found else None


def ladder(event, home_name):
    """[(类型, 主队让分或总分, 主队/大分的 token, 市场)]。让分统一换成主队角度。"""
    out = []
    for m in event["markets"]:
        kind = m.get("sportsMarketType")
        if kind not in ("moneyline", "spreads", "totals") or (kind != "moneyline" and m.get("line") is None) \
                or not m.get("clobTokenIds"):
            continue
        names, tokens = json.loads(m["outcomes"]), json.loads(m["clobTokenIds"])
        if kind == "totals":
            out.append(("total", float(m["line"]), tokens[names.index("Over")], m))
        elif home_name in names:
            i = names.index(home_name)
            line = None if kind == "moneyline" else float(m["line"]) * (1 if i == 0 else -1)
            out.append(("ml" if kind == "moneyline" else "spread", line, tokens[i], m))
    return out


def polymarket(g, spread, total):
    """取离 DraftKings 收盘线最近的那一档，开赛前一分钟的价格。"""
    event, out = polymarket_event(g), {}
    if not event:
        return out
    options, moment = ladder(event, g.home_display_name.split()[-1] if g.home_id != 22 else "Trail Blazers"), int(g.start.timestamp()) - 60
    for kind, target in (("ml", None), ("spread", spread), ("total", total)):
        same = [o for o in options if o[0] == kind]
        if not same or (kind != "ml" and pd.isna(target)):
            continue
        _, line, token, _ = same[0] if kind == "ml" else min(same, key=lambda o: abs(o[1] - target))
        page = get("https://data-api.polymarket.com/v2/prices-history", tokenId=token, asOf=moment)
        point = next(iter(page.get("items") or page.get("history") or page.get("data") or []), None)
        if point:
            stamp = point.get("timestamp", point.get("t"))
            out |= {f"pm_{kind}": float(point.get("price", point.get("p"))), f"pm_{kind}_line": line,
                    f"pm_{kind}_age": moment - stamp / (1000 if stamp > 1e11 else 1)}
    return out


def one(g):
    row = {"game_id": g.game_id, **draftkings(g.game_id)}
    return row | polymarket(g, row.get("dk_close_spread"), row.get("dk_close_total"))


def update(season):
    games = nba.load()[0]
    old = pd.read_csv(FILE) if FILE.exists() else pd.DataFrame({"game_id": []})
    games = games[(games.season == season) & games.status_type_completed.eq(True) & ~games.game_id.isin(old.game_id)]
    for i in range(0, len(games), 100):  # 分批存，断了可以接着跑
        with ThreadPoolExecutor(8) as pool:
            old = pd.concat([old, pd.DataFrame(pool.map(one, games[i:i + 100].itertuples()))])
        old.to_csv(FILE, index=False)
        print(f"{season} 赛季 {min(i + 100, len(games))}/{len(games)}", flush=True)
