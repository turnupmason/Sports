"""NBA 数据和球队、球员状态。所有特征只用开赛前已知的数据。数据：sportsdataverse hoopR-nba-data（CC BY 4.0）"""
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).parent / "hoopr"
FIRST = 2010
STATS = ["points", "field_goals_attempted", "three_point_field_goals_made", "three_point_field_goals_attempted",
         "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "assists", "steals", "blocks",
         "turnovers", "fouls", "plus_minus"]
NS = len(STATS)
P_DECAY = 0.5 ** (1 / 40)   # 球员每分钟数据，40 场半衰期
M_DECAY = 0.5 ** (1 / 7)    # 上场时间，7 场半衰期
SHRINK = 300                # 样本少的球员往替补水平拉，单位：分钟
SPEEDS = (0.04, 0.12)       # 球队攻防评分的慢速和快速更新
F_DECAY = 0.5 ** (1 / 15)
NAMES = (["off", "def", "off_fast", "def_fast", "pace"]
         + [f"lineup_{s}" for s in STATS] + [f"usual_{s}" for s in STATS]
         + ["starters_pm", "stars_out", "pts10", "allowed10",
            "efg", "tov", "orb", "ftr", "fg3r", "opp_efg", "opp_tov", "opp_orb", "opp_ftr", "opp_fg3r",
            "b2b", "rest", "games7"])


def update():
    if not REPO.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        "https://github.com/sportsdataverse/hoopR-nba-data", REPO], check=True)
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "set", "--no-cone", "/nba/player_box/parquet/*",
                        "/nba/team_box/parquet/*", "/nba/schedules/parquet/*", "/nba/betting_lines/*",
                        "/nba/officials/parquet/*", "/nba/player_core/parquet/*",
                        "/nba/shots/parquet/shots_20[12]*"], check=True)
    subprocess.run(["git", "-C", REPO, "fetch", "-q", "--depth", "1", "origin", "HEAD"], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", "FETCH_HEAD"], check=True)


def load():
    def read(kind, name, cols):
        out = []
        for f in sorted((REPO / "nba" / kind / "parquet").glob(f"{name}_[12][0-9][0-9][0-9].parquet")):
            if int(f.stem[-4:]) >= FIRST:
                d = pd.read_parquet(f)
                out.append(d.reindex(columns=cols))
        return pd.concat(out, ignore_index=True)

    games = read("schedules", "nba_schedule", ["game_id", "season", "season_type", "game_date", "date", "neutral_site",
                 "home_id", "away_id", "home_display_name", "away_display_name", "home_score", "away_score",
                 "status_type_completed", "broadcast_market", "home_linescores", "away_linescores"])
    games = games[games.season_type.isin([2, 3, 5]) & (games.home_id <= 30) & (games.away_id <= 30)]
    for c in ("home_id", "away_id", "home_score", "away_score"):
        games[c] = games[c].astype(int)
    games["start"] = pd.to_datetime(games.date, utc=True)
    games["game_date"] = pd.to_datetime(games.game_date)
    games = games.drop_duplicates("game_id").sort_values(["game_date", "game_id"]).reset_index(drop=True)

    box = read("player_box", "player_box", ["game_id", "team_id", "athlete_id", "athlete_display_name", "minutes",
               "starter", "did_not_play", "reason"] + STATS)
    box[["minutes"] + STATS] = box[["minutes"] + STATS].apply(pd.to_numeric, errors="coerce").fillna(0)
    # “教练决定”没上场是赛后才知道的，算可上场；其余原因（伤病、停赛）赛前已公布
    out = box.did_not_play.eq(True) & ~box.reason.fillna("COACH'S DECISION").str.contains("COACH")
    box = box[~out]

    team = read("team_box", "team_box", ["game_id", "team_id", "field_goals_made", "field_goals_attempted",
                "three_point_field_goals_made", "three_point_field_goals_attempted", "free_throws_attempted",
                "offensive_rebounds", "defensive_rebounds", "total_turnovers", "turnovers"])
    team = team.apply(pd.to_numeric, errors="coerce")
    team["tov"] = team.total_turnovers.fillna(team.turnovers)
    return games, box, team


class State:
    """到某一天为止已知的一切。features 只读，learn 只在比赛结束后调用。"""

    def __init__(self):
        self.p_sum = defaultdict(lambda: np.zeros(NS))
        self.p_min = defaultdict(float)
        self.p_exp = {}
        self.p_start = defaultdict(float)
        self.low = np.zeros(NS)      # 替补球员的联盟平均，新人的起点
        self.low_min = 1.0
        self.off = defaultdict(lambda: np.zeros(len(SPEEDS)))
        self.dfn = defaultdict(lambda: np.zeros(len(SPEEDS)))
        self.pace = defaultdict(float)
        self.mu, self.mu_pace, self.hca = 104.0, 92.0, 2.5
        self.home = defaultdict(float)
        self.factors = {}
        self.league = np.array([0.5, 0.14, 0.25, 0.25, 0.25] * 2)
        self.usual = {}
        self.recent = defaultdict(list)
        self.last_lineup = {}
        self.last_names = {}
        self.season = None

    def new_season(self, season):
        if self.season is not None and season != self.season:
            for d in (self.off, self.dfn):
                for t in d:
                    d[t] = d[t] * 0.65
            for d in (self.pace, self.home):
                for t in d:
                    d[t] *= 0.65
            for t in self.factors:
                self.factors[t] = 0.5 * self.factors[t] + 0.5 * self.league
            self.recent.clear()
        self.season = season

    def lineup(self, players):
        """players: [(id, 是否首发)]。返回按预计上场时间加权的全队每分钟数据。"""
        mins, rates = [], []
        for pid, starter in players:
            m, s = self.p_exp.get(pid, 6.0), self.p_start[pid]
            # 平时替补、今天首发的会多打，反之少打；系数由 2013–2019 赛季拟合
            mins.append(max(0.0, m + 11.1 * (starter - s)))
            rates.append((self.p_sum[pid] + SHRINK * self.low / self.low_min) / (self.p_min[pid] + SHRINK))
        mins = np.array(mins)
        mins *= 240 / max(mins.sum(), 1)
        rates = np.array(rates)
        start = np.array([bool(s) for _, s in players])
        return mins @ rates, float(mins[start] @ rates[start, -1]) if start.any() else 0.0

    def features(self, team, date, players):
        now, starters_pm = self.lineup(players)
        ids = {p for p, _ in players}
        regulars = self.last_lineup.get(team, {})
        stars_out = sum(m for p, m in regulars.items() if p not in ids and m >= 28)
        past = self.recent[team]
        days = [(date - d).days for d, *_ in past]
        last10 = past[-10:]
        return np.concatenate([
            [self.off[team][0], self.dfn[team][0], self.off[team][1], self.dfn[team][1], self.pace[team]],
            now, self.usual.get(team, now),
            [starters_pm, stars_out,
             np.mean([r[1] for r in last10]) if last10 else self.mu * self.mu_pace / 100,
             np.mean([r[2] for r in last10]) if last10 else self.mu * self.mu_pace / 100],
            self.factors.get(team, self.league),
            [days[-1] == 1 if days else 0, min(days[-1], 5) if days else 5, sum(d <= 7 for d in days)]])

    def context(self, home, away, neutral):
        return np.array([0.0 if neutral else 1.0, 0.0 if neutral else self.home[home] - self.home[away],
                         self.hca, self.mu, self.mu_pace])

    def learn(self, g, players, stats, teams):
        h, a = g.home_id, g.away_id
        th, ta = teams.get(h), teams.get(a)
        for t in (h, a):
            now, _ = self.lineup([(p, s) for p, s, _ in players[t]])
            self.last_names[t] = [(p, s) for p, s, _ in players[t]]
            self.usual[t] = now if t not in self.usual else F_DECAY * self.usual[t] + (1 - F_DECAY) * now
            roster = dict(self.last_lineup.get(t, {}))
            for (pid, starter, minutes), row in zip(players[t], stats[t]):
                self.p_sum[pid] = self.p_sum[pid] * P_DECAY + row
                self.p_min[pid] = self.p_min[pid] * P_DECAY + minutes
                self.p_exp[pid] = M_DECAY * self.p_exp.get(pid, minutes) + (1 - M_DECAY) * minutes
                self.p_start[pid] = M_DECAY * self.p_start[pid] + (1 - M_DECAY) * bool(starter)
                roster[pid] = self.p_exp[pid]
                if minutes and self.p_exp[pid] < 15:
                    self.low, self.low_min = self.low * 0.9995 + row, self.low_min * 0.9995 + minutes
            here = {p for p, _, _ in players[t]}
            # 连续缺阵的球员影响已经体现在球队评分里，逐场淡出
            self.last_lineup[t] = {p: m if p in here else m * 0.9 for p, m in roster.items() if m > 5}
        self.recent[h].append((g.game_date, g.home_score, g.away_score))
        self.recent[a].append((g.game_date, g.away_score, g.home_score))
        if th is None or ta is None:
            return

        def poss(x):
            return x.field_goals_attempted + 0.44 * x.free_throws_attempted - x.offensive_rebounds + x.tov
        n = (poss(th) + poss(ta)) / 2
        minutes = sum(m for _, _, m in players[h]) / 5
        if not (60 < n < 160 and minutes > 40):
            return
        pace = n * 48 / minutes
        eh, ea = 100 * g.home_score / n, 100 * g.away_score / n
        adv = 0.0 if g.neutral_site else self.hca / 2 + self.home[h] / 2
        err_h = eh - (self.mu + self.off[h] - self.dfn[a] + adv)
        err_a = ea - (self.mu + self.off[a] - self.dfn[h] - adv)
        k = np.array(SPEEDS)
        self.off[h], self.dfn[a] = self.off[h] + k * err_h, self.dfn[a] - k * err_h
        self.off[a], self.dfn[h] = self.off[a] + k * err_a, self.dfn[h] - k * err_a
        ep = pace - (self.mu_pace + self.pace[h] + self.pace[a])
        self.pace[h] += 0.05 * ep
        self.pace[a] += 0.05 * ep
        self.mu += 0.004 * (err_h[0] + err_a[0]) / 2
        self.mu_pace += 0.004 * ep
        if not g.neutral_site:
            self.hca += 0.002 * (err_h[0] - err_a[0])
            self.home[h] += 0.01 * (err_h[0] - err_a[0])

        def four(x, y):
            return [(x.field_goals_made + 0.5 * x.three_point_field_goals_made) / x.field_goals_attempted,
                    x.tov / n, x.offensive_rebounds / max(x.offensive_rebounds + y.defensive_rebounds, 1),
                    x.free_throws_attempted / x.field_goals_attempted,
                    x.three_point_field_goals_attempted / x.field_goals_attempted]
        fh, fa = four(th, ta), four(ta, th)
        for t, f in ((h, np.array(fh + fa)), (a, np.array(fa + fh))):
            if np.isfinite(f).all():
                self.factors[t] = F_DECAY * self.factors.get(t, self.league) + (1 - F_DECAY) * f
                self.league = 0.999 * self.league + 0.001 * f


def game_row(state, g, home_players, away_players):
    h = state.features(g.home_id, g.game_date, home_players)
    a = state.features(g.away_id, g.game_date, away_players)
    where = state.context(g.home_id, g.away_id, g.neutral_site)
    return ({"game_id": g.game_id, "season": g.season, "date": g.game_date, "home_score": g.home_score, "away_score": g.away_score}
            | dict(zip(["h_" + n for n in NAMES], h)) | dict(zip(["a_" + n for n in NAMES], a))
            | dict(zip(["home_court", "home_edge", "hca", "mu", "mu_pace"], where)) | {"playoff": g.season_type == 3})


def build(games, box, team, lineups=True, until=None, extra=None):
    """逐日向前：先给当天所有比赛出特征，再用当天结果更新。lineups=False 时假设名单和上一场相同。"""
    state, rows = State(), []
    done = games[games.status_type_completed.eq(True) & (games.home_score > 0)]
    if until is not None:
        done = done[done.game_date < until]
    box = box[box.game_id.isin(done.game_id)]
    players, stats = defaultdict(dict), defaultdict(dict)
    values, ids = box[STATS].to_numpy(float), box[["game_id", "team_id", "athlete_id"]].to_numpy()
    start, mins = box.starter.eq(True).to_numpy(), box.minutes.to_numpy(float)
    for i, (gid, tid, pid) in enumerate(ids):
        players[gid].setdefault(tid, []).append((pid, start[i], mins[i]))
        stats[gid].setdefault(tid, []).append(values[i])
    teams = defaultdict(dict)
    for t in team[team.game_id.isin(done.game_id)].itertuples():
        teams[t.game_id][int(t.team_id)] = t
    for date, day in done.groupby("game_date", sort=True):
        today = [g for g in day.itertuples() if {g.home_id, g.away_id} <= players[g.game_id].keys()]
        for g in today:
            state.new_season(g.season)
            def names(t):
                now = [(p, s) for p, s, _ in players[g.game_id][t]]
                return now if lineups else state.last_names.get(t) or now
            h, a = names(g.home_id), names(g.away_id)
            rows.append(game_row(state, g, h, a) | (extra.row(state, g, h, a) if extra else {}))
        for g in today:
            if extra:
                extra.learn(g, players[g.game_id], stats[g.game_id], teams[g.game_id])
            state.learn(g, players[g.game_id], stats[g.game_id], teams[g.game_id])
    return pd.DataFrame(rows), state
