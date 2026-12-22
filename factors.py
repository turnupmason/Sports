"""NBA 因子库，以及逐个检验因子能不能解释收盘盘口的误差（python main.py mine）。
2021–2023 赛季挑因子，2024–2026 赛季验证；用 Benjamini-Hochberg 控制“试得多总会碰巧中几个”。
"""
import re
from collections import defaultdict
from datetime import timedelta
from math import asin, cos, log1p, radians, sin, sqrt
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import nba
import prices

E, C, M, P = "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"
# ESPN 球队编号: (纬度, 经度, 时区)
CITY = {1: (33.76, -84.40, E), 2: (42.37, -71.06, E), 3: (29.95, -90.08, C), 4: (41.88, -87.67, C),
        5: (41.50, -81.69, E), 6: (32.79, -96.81, C), 7: (39.75, -105.01, M), 8: (42.34, -83.06, E),
        9: (37.77, -122.39, P), 10: (29.75, -95.36, C), 11: (39.76, -86.16, E), 12: (33.95, -118.34, P),
        13: (34.04, -118.27, P), 14: (25.78, -80.19, E), 15: (43.05, -87.92, C), 16: (44.98, -93.28, C),
        17: (40.68, -73.98, E), 18: (40.75, -73.99, E), 19: (28.54, -81.38, E), 20: (39.90, -75.17, E),
        21: (33.45, -112.07, "America/Phoenix"), 22: (45.53, -122.67, P), 23: (38.58, -121.50, P),
        24: (29.43, -98.44, C), 25: (35.46, -97.52, C), 26: (40.77, -111.90, M), 27: (38.90, -77.02, E),
        28: (43.64, -79.38, E), 29: (35.14, -90.05, C), 30: (35.23, -80.84, E)}
ALTITUDE = {7: 1.6, 26: 1.3}  # 公里
ZONES = [-1, 4, 10, 16, 23.7, 200]  # 英尺：篮下、近、中、远两分、三分（底角另判）
DISCOVER, CONFIRM = (2021, 2022, 2023), (2024, 2025, 2026)


def km(a, b):
    (la, lo, _), (lb, lp, _) = CITY[a], CITY[b]
    la, lo, lb, lp = map(radians, (la, lo, lb, lp))
    return 12742 * asin(sqrt(sin((lb - la) / 2) ** 2 + cos(la) * cos(lb) * sin((lp - lo) / 2) ** 2))


class Factors:
    """接在 nba.build 上：row 在开赛前调用，learn 在当天比赛全部结束后调用。"""

    def __init__(self, games, lines, officials, shots={}, bodies={}):
        self.shots, self.bodies = shots, bodies
        self.zone = np.array([1.2, 0.85, 0.85, 0.85, 1.08])  # 各区域联盟平均每次出手得分，边走边更新
        self.rating, self.scoring, self.edge_home, self.level = defaultdict(float), defaultdict(float), 2.0, 225.0
        self.log = defaultdict(list)
        self.h2h = {}
        self.season = None
        self.lines = lines
        self.crew = officials.groupby("game_id").official_display_name.apply(list).to_dict()
        self.refs = defaultdict(lambda: np.zeros(4))
        self.league = np.array([210.0, 40.0, 2.5])
        self.next = {}
        regular = games[games.season_type == 2]
        for side in ("home_id", "away_id"):
            for g in regular.itertuples():
                self.next.setdefault((getattr(g, side), g.season), []).append(g.game_date)
        self.next = {k: sorted(v) for k, v in self.next.items()}

    def team(self, state, t, opp, city, g, players):
        log, date, out = self.log[t], g.game_date, {}
        days = [(date - x["date"]).days for x in log]
        within = lambda n: sum(d <= n for d in days)
        last = log[-1] if log else None
        rest = min(days[-1], 6) if days else 6
        out["休息天数"] = rest
        out["背靠背"] = rest == 1
        out["四天三赛"] = within(3) >= 2
        out["六天四赛"] = within(5) >= 3
        out["近14天场数"] = within(14)
        out["休息3天以上"] = rest >= 4
        later = [d for d in self.next.get((t, g.season), []) if d > date]
        out["明天还有比赛"] = g.season_type == 2 and bool(later) and (later[0] - date).days == 1
        away_run = home_run = 0
        for x in reversed(log):
            if x["home"]:
                break
            away_run += 1
        for x in reversed(log):
            if not x["home"]:
                break
            home_run += 1
        home = city == t
        out["连续客场"] = 0 if home else away_run
        out["长客场后首个主场"] = home and away_run >= 3
        out["连续主场"] = home_run if home else 0
        came = last["city"] if last else t
        out["旅途公里"] = km(came, city) / 1000
        stops = [x["city"] for x, d in zip(log, days) if d <= 7] + [city]
        out["近7天公里"] = sum(km(a, b) for a, b in zip(stops, stops[1:])) / 1000
        offset = lambda c: g.start.astimezone(ZoneInfo(CITY[c][2])).utcoffset() / timedelta(hours=1)
        out["向东跨时区"] = max(offset(city) - offset(came), 0)
        out["向西跨时区"] = max(offset(came) - offset(city), 0)
        out["离家时差"] = abs(offset(city) - offset(t))
        out["球队生物钟开赛时刻"] = g.start.astimezone(ZoneInfo(CITY[t][2])).hour
        out["客队上高原"] = 0 if home else ALTITUDE.get(city, 0)
        out["背靠背且远行"] = (rest == 1) * km(came, city) / 1000

        margins = [x["pts"] - x["opp"] for x in log]
        streak = 0
        for m in reversed(margins):
            if streak and (m > 0) != (streak > 0):
                break
            streak += 1 if m > 0 else -1
        out["连胜连败"] = np.clip(streak, -8, 8)
        out["上场分差"] = np.clip(margins[-1], -30, 30) if log else 0
        out["上场惨败20分"] = bool(log) and margins[-1] <= -20
        out["近5场对赛季"] = np.mean(margins[-5:]) - np.mean(margins) if log else 0
        out["上场加时"] = bool(log) and last["minutes"] > 245
        out["近10场盘口输赢"] = np.mean([x["ats"] for x in log[-10:]]) if log else 0
        out["近10场大小分偏差"] = np.mean([x["ou"] for x in log[-10:]]) if log else 0
        out["本季交手上次分差"] = self.h2h.get((t, opp), 0)
        last10 = log[-10:]
        ratio = lambda a, b, xs, base: (sum(x[a] for x in xs) + 100 * base) / (sum(x[b] for x in xs) + 100)
        out["近10场三分手感"] = ratio("m3", "a3", last10, .36) - ratio("m3", "a3", log, .36)
        out["近10场对手三分手感"] = ratio("om3", "oa3", last10, .36) - .36
        out["赛季对手三分命中"] = ratio("om3", "oa3", log, .36)
        if len(log) >= 5:
            pf, pa = sum(x["pts"] for x in log), sum(x["opp"] for x in log)
            out["赢球运气"] = np.mean([m > 0 for m in margins]) - pf ** 14 / (pf ** 14 + pa ** 14)
        else:
            out["赢球运气"] = 0
        out["得分波动"] = np.std(margins[-15:]) if len(log) >= 5 else 13

        ids = [p for p, _ in players]
        exp = {p: state.p_exp.get(p, 6.0) for p in ids}
        total = max(sum(exp.values()), 1)
        before = last["mins"] if last else {}
        out["阵容连续性"] = sum(m for p, m in exp.items() if before.get(p, 0) > 0) / total
        starters = {p for p, s in players if s}
        out["首发变动人数"] = len(starters - last["starters"]) if last else 0
        out["主力复出"] = sum(m for p, m in exp.items() if m >= 25 and before.get(p, 0) == 0)
        regulars = state.last_lineup.get(t, {})
        out["缺阵分钟"] = sum(m for p, m in regulars.items() if p not in exp)
        rate = {p: (state.p_sum[p] + nba.SHRINK * state.low / state.low_min) / (state.p_min[p] + nba.SHRINK) for p in ids}
        out["缺阵得分"] = sum(m * state.p_sum[p][0] / (state.p_min[p] + nba.SHRINK) for p, m in regulars.items() if p not in exp)
        score = sorted((exp[p] * rate[p][0] for p in ids), reverse=True) + [0] * 3
        out["头号得分手占比"] = score[0] / max(sum(score), 1)
        pm = sorted((exp[p] * rate[p][-1] for p in ids), reverse=True) + [0] * 3
        out["前三球员正负值"] = sum(pm[:3])
        out["替补正负值"] = sum(exp[p] * rate[p][-1] for p in ids if p not in starters)
        out["首发近7天负荷"] = np.mean([sum(x["mins"].get(p, 0) for x, d in zip(log, days) if d <= 7)
                                       for p in starters] or [0])
        out["首发近3场平均时间"] = np.mean([np.mean([x["mins"].get(p, 0) for x in log[-3:]] or [0]) for p in starters] or [0])
        out["阵容经验"] = sum(m * log1p(state.p_min[p]) for p, m in exp.items()) / total
        out["可用人数"] = sum(m >= 12 for m in exp.values())
        for i, name in enumerate(("平均身高", "平均体重", "平均年龄")):
            have = [(m, self.bodies[p][i]) for p, m in exp.items() if p in self.bodies]
            weight = sum(m for m, _ in have)
            mean = sum(m * v for m, v in have) / weight if weight else (78.5, 217, date.year - 26.5)[i]
            out[name] = date.year + date.month / 12 - mean if i == 2 else mean
        shot = lambda k, xs, base: (sum(x[k] for x in xs) + 3 * base) / (len(xs) + 3)
        out["出手质量"], out["放对手出手质量"] = shot("xq", log, 1.0), shot("oxq", log, 1.0)
        out["近10场投篮运气"], out["近10场对手投篮运气"] = shot("luck", last10, 0), shot("oluck", last10, 0)
        out["篮下出手占比"], out["放对手篮下占比"] = shot("rim", log, .28), shot("orim", log, .28)
        out["近10场第四节分差"] = shot("q4", last10, 0)
        out["市场评分"], out["市场总分评分"] = self.rating[t], self.scoring[t]
        wins = np.mean([m > 0 for m in margins]) if log else 0.5
        late = max((date - pd.Timestamp(g.season, 2, 15)).days, 0) / 60 if g.season_type == 2 else 0
        out["赛季末弱队"] = late * max(0.45 - wins, 0)
        out["赛季末强队"] = late * max(wins - 0.6, 0)
        out["本季第几次交手"] = sum(x["foe"] == opp for x in log)
        return out

    def row(self, state, g, home_players, away_players):
        if g.season != self.season:
            self.log.clear()
            self.h2h.clear()
            self.season = g.season
        h, a = g.home_id, g.away_id
        th = self.team(state, h, a, h, g, home_players)
        ta = self.team(state, a, h, h, g, away_players)
        out = {f"差:{k}": float(th[k]) - float(ta[k]) for k in th} | {f"和:{k}": float(th[k]) + float(ta[k]) for k in th}
        fh, fa = state.factors.get(h, state.league), state.factors.get(a, state.league)
        z = lambda i, j: (fh[i] - state.league[i]) * (fa[j] - state.league[j])
        w = lambda i, j: (fa[i] - state.league[i]) * (fh[j] - state.league[j])
        for name, i, j in (("失误相克", 1, 6), ("前板相克", 2, 7), ("罚球相克", 3, 8), ("三分出手相克", 4, 9), ("命中率相克", 0, 5)):
            out[f"差:{name}"] = 1e3 * (z(i, j) - w(i, j))
            out[f"和:{name}"] = 1e3 * (z(i, j) + w(i, j))
        out["场:节奏相乘"] = state.pace[h] * state.pace[a]
        out["场:节奏差距"] = abs(state.pace[h] - state.pace[a])
        local = g.start.astimezone(ZoneInfo(CITY[h][2]))
        out["场:下午场"] = float(local.hour < 17)
        out["场:周末"] = float(local.weekday() >= 5)
        out["场:赛季第几天"] = float((g.game_date - pd.Timestamp(g.season - 1, 10, 20)).days)
        out["场:赛季前30天"] = float(out["场:赛季第几天"] < 30)
        out["场:季后赛"] = float(g.season_type == 3)
        out["场:中立场"] = float(bool(g.neutral_site))
        out["场:高原主场"] = ALTITUDE.get(h, 0)
        out["场:全国直播"] = float(g.broadcast_market == "national")
        out["场:市场评分差"] = self.rating[h] - self.rating[a] + (0 if g.neutral_site else self.edge_home)
        out["场:市场总分评分"] = self.scoring[h] + self.scoring[a] + self.level
        out["场:出手质量相克"] = 1e3 * ((th["出手质量"] - 1) * (ta["放对手出手质量"] - 1) + (ta["出手质量"] - 1) * (th["放对手出手质量"] - 1))
        out["场:两城距离"] = km(a, h) / 1000
        refs = [self.refs[r] for r in self.crew.get(g.game_id, [])]
        for i, name in enumerate(("裁判总分倾向", "裁判哨数倾向", "裁判主场倾向")):
            out[f"场:{name}"] = float(np.mean([r[i] / (r[3] + 40) for r in refs])) if refs else 0.0
        return out

    def learn(self, g, players, stats, teams):
        h, a = g.home_id, g.away_id
        line = self.lines.get(g.game_id)
        margin, total = g.home_score - g.away_score, g.home_score + g.away_score
        ats, ou = (margin + line[0], total - line[1]) if line else (0, 0)
        if line:
            gap = -line[0] - (self.rating[h] - self.rating[a] + (0 if g.neutral_site else self.edge_home))
            self.rating[h] += 0.15 * gap
            self.rating[a] -= 0.15 * gap
            self.edge_home += 0.0 if g.neutral_site else 0.005 * gap
            over = line[1] - (self.scoring[h] + self.scoring[a] + self.level)
            self.scoring[h] += 0.15 * over
            self.scoring[a] += 0.15 * over
            self.level += 0.02 * over
        quality = {}
        for t in (h, a):
            tries, points = self.shots.get((g.game_id, t), (None, None))
            if tries is None or tries.sum() < 40:
                quality[t] = (1.0, 0.0, 0.28)
                continue
            n = tries.sum()
            quality[t] = (tries @ self.zone / n, (points.sum() - tries @ self.zone) / n, tries[0] / n)
            self.zone += 0.002 * np.where(tries > 0, points / np.maximum(tries, 1) - self.zone, 0)
        quarter = lambda text: [float(v) for v in re.findall(r"'value': ([\d.]+)", str(text))]
        qh, qa = quarter(g.home_linescores), quarter(g.away_linescores)
        q4 = np.clip(qh[3] - qa[3], -20, 20) if len(qh) > 3 and len(qa) > 3 else 0
        cols = [nba.STATS.index(c) for c in ("three_point_field_goals_made", "three_point_field_goals_attempted", "fouls")]
        sums = {t: np.sum(stats[t], axis=0)[cols] for t in (h, a)}
        for t, o, pts, opp, sign in ((h, a, g.home_score, g.away_score, 1), (a, h, g.away_score, g.home_score, -1)):
            mins = {p: m for p, _, m in players[t]}
            self.log[t].append({"date": g.game_date, "home": t == h, "city": h, "pts": pts, "opp": opp,
                                "minutes": sum(mins.values()), "mins": mins,
                                "starters": {p for p, s, _ in players[t] if s}, "ats": np.clip(sign * ats, -25, 25),
                                "ou": np.clip(ou, -35, 35), "m3": sums[t][0], "a3": sums[t][1],
                                "om3": sums[o][0], "oa3": sums[o][1], "foe": o, "q4": sign * q4,
                                "xq": quality[t][0], "luck": quality[t][1], "rim": quality[t][2],
                                "oxq": quality[o][0], "oluck": quality[o][1], "orim": quality[o][2]})
            self.h2h[t, o] = np.clip(pts - opp, -30, 30)
        now = np.array([total, sums[h][2] + sums[a][2], margin])
        for r in self.crew.get(g.game_id, []):
            self.refs[r] = self.refs[r] * 0.995 + np.append(now - self.league, 1)
        self.league = self.league * 0.995 + now * 0.005


def shot_table():
    """{(比赛, 球队): (五个区域的出手数, 得分)}"""
    out = {}
    for f in sorted((nba.REPO / "nba/shots/parquet").glob("*.parquet")):
        s = pd.read_parquet(f, columns=["game_id", "team_id", "type_text", "scoring_play", "coordinate_x_raw", "coordinate_y_raw"])
        s = s[~s.type_text.str.contains("Free Throw", na=False)].dropna(subset=["team_id"])
        x, y = s.coordinate_x_raw - 25, s.coordinate_y_raw
        zone = np.digitize(np.hypot(x, y), ZONES[1:-1], right=True)
        zone = np.where((x.abs() >= 21.9) & (y <= 9), 4, zone)
        made = s.scoring_play.eq(True).to_numpy() * np.where(zone == 4, 3, 2)
        flat = pd.DataFrame({"g": s.game_id.astype(int), "t": s.team_id.astype(int), "z": zone, "n": 1, "p": made})
        wide = flat.groupby(["g", "t", "z"]).sum().unstack(fill_value=0).reindex(
            columns=pd.MultiIndex.from_product([["n", "p"], range(5)]), fill_value=0)
        out |= {k: (v[:5], v[5:]) for k, v in zip(wide.index, wide.to_numpy(float))}
    return out


def body_table():
    """{球员: (身高, 体重, 出生年份)}"""
    d = pd.concat(pd.read_parquet(f, columns=["athlete_id", "height", "weight", "date_of_birth"])
                  for f in sorted((nba.REPO / "nba/player_core/parquet").glob("*.parquet")))
    d = d.dropna().drop_duplicates("athlete_id", keep="last")
    born = pd.to_datetime(d.date_of_birth, utc=True)
    return dict(zip(d.athlete_id, zip(d.height.astype(float), d.weight.astype(float), born.dt.year + born.dt.month / 12)))


def table(until=None, lineups=True):
    """基本面特征 + 全部因子 + 收盘盘口。返回 (表, State, Factors, 数据)，后三个给每日预测用。"""
    data = games, box, team = nba.load()
    lines = pd.read_parquet(nba.REPO / "nba/betting_lines/closing_lines_odds_api.parquet").set_index("game_id")
    lines = {i: (r.home_point, r.over_under) for i, r in lines.iterrows() if r.over_under == r.over_under}
    if prices.FILE.exists():  # 数据集里没有本赛季盘口，用 DraftKings 收盘价补
        p = pd.read_csv(prices.FILE).dropna(subset=["dk_close_spread", "dk_close_total"])
        lines = dict(zip(p.game_id, zip(p.dk_close_spread, p.dk_close_total))) | lines
    officials = pd.concat(pd.read_parquet(f, columns=["game_id", "official_display_name"])
                          for f in (nba.REPO / "nba/officials/parquet").glob("*.parquet"))
    extra = Factors(games, lines, officials, shot_table(), body_table())
    f, state = nba.build(games, box, team, until=until, lineups=lineups, extra=extra)
    f["home_point"] = f.game_id.map({i: v[0] for i, v in lines.items()})
    f["over_under"] = f.game_id.map({i: v[1] for i, v in lines.items()})
    return f, state, extra, data


def ic(x, y):
    """相关系数和双侧 p 值。"""
    if x.std() < 1e-9:
        return 0.0, 1.0
    r = float(np.corrcoef(x, y)[0, 1])
    return r, 2 * NormalDist().cdf(-abs(r) * sqrt(len(x)))


def mine(f, q=0.10):
    f = f.dropna(subset=["home_point", "over_under"])
    f = f.assign(**{"场:让分大小": f.home_point.abs(), "场:主队让分": -f.home_point, "场:盘口总分": f.over_under})
    margin, total = f.home_score - f.away_score, f.home_score + f.away_score
    beat = {"分差": margin + f.home_point, "总分": total - f.over_under}
    found, rows = f.season.isin(DISCOVER), []
    held = f.season.isin(CONFIRM)
    for c in f.columns:
        kind = c.split(":")[0]
        for target in {"差": ["分差"], "和": ["总分"], "场": ["分差", "总分"]}.get(kind, []):
            y = beat[target]
            (r1, p1), (r2, p2) = ic(f[c][found], y[found]), ic(f[c][held], y[held])
            yearly = [ic(f[c][f.season == s], y[f.season == s])[0] for s in DISCOVER + CONFIRM]
            rows.append((target, c, r1, p1, r2, p2, sum(np.sign(v) == np.sign(r1) for v in yearly)))
    d = pd.DataFrame(rows, columns=["目标", "因子", "发现IC", "发现p", "验证IC", "验证p", "同向赛季"]).sort_values("发现p")
    n = len(d)
    limit = q * np.arange(1, n + 1) / n
    passed = np.nonzero(d.发现p.to_numpy() <= limit)[0]
    d["过FDR"] = np.arange(n) <= (passed.max() if len(passed) else -1)
    d["验证通过"] = (d.验证p < 0.05) & (np.sign(d.发现IC) == np.sign(d.验证IC))
    return d.reset_index(drop=True), int(found.sum()), int(held.sum())


def show(f):
    d, a, b = mine(f)
    print(f"共检验 {len(d)} 个因子×目标；发现段 {a} 场，验证段 {b} 场")
    hit = (d.发现p < .05) & d.验证通过
    print(f"发现段 p<0.05 的 {(d.发现p < .05).sum()} 个（全是噪声时预期约 {.05 * len(d):.0f} 个），过 FDR 的 {d.过FDR.sum()} 个")
    print(f"其中验证段同向显著的 {hit.sum()} 个（全是噪声时预期约 {.025 * (d.发现p < .05).sum():.1f} 个）\n")
    print(d[(d.发现p < .05) | hit].round(4).to_string(index=False))
