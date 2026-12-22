"""当天首发（NBA 官方）和伤停（ESPN）。两边都拿不到时返回空，由调用方退回上一场名单。"""
import re
import unicodedata

import prices


def plain(name):
    """去掉重音、标点和 Jr./III，两边写法才对得上。"""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", text))


def injured():
    """确定缺阵的球员 ESPN 编号。Day-To-Day 不算，等官方首发。"""
    feed = prices.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries") or {}
    links = [i["athlete"]["links"][0]["href"] for t in feed.get("injuries", []) for i in t["injuries"]
             if i["status"] == "Out" and i["athlete"].get("links")]
    return {int(m[1]) for m in (re.search(r"/id/(\d+)", x) for x in links) if m}


def starters(date):
    """{球队 ESPN 编号: ([首发姓名], 是否已确认)}"""
    feed = prices.get(f"https://stats.nba.com/js/data/leaders/00_daily_lineups_{date:%Y%m%d}.json") or {}
    team = {v.upper(): k for k, v in prices.SLUG.items()}
    out = {}
    for g in feed.get("games", []):
        for side in ("homeTeam", "awayTeam"):
            five = [p for p in g[side]["players"] if p["position"] and p["rosterStatus"] == "Active"]
            if len(five) == 5:
                out[team[g[side]["teamAbbreviation"]]] = ([p["playerName"] for p in five],
                                                          all(p["lineupStatus"] == "Confirmed" for p in five))
    return out
