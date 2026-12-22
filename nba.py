"""NBA 比分预测。所有特征只用开赛前已知的数据。用法：
  python nba.py update     下载或更新比赛数据到 hoopr/
  python nba.py backtest   逐赛季向前回测，和收盘盘口比
  python nba.py predict [2026-12-25] [--out "球员,球员"] [--in "球员"]
                           预测当天比分。默认名单和上一场相同，伤停用 --out/--in 改
数据：sportsdataverse hoopR-nba-data（CC BY 4.0）
"""
import argparse
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ev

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
                        "/nba/team_box/parquet/*", "/nba/schedules/parquet/*", "/nba/betting_lines/*"], check=True)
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
                 "status_type_completed"])
    games = games[games.season_type.isin([2, 3, 5]) & (games.home_id <= 30) & (games.away_id <= 30)]
    for c in ("home_id", "away_id", "home_score", "away_score"):
        games[c] = games[c].astype(int)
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
            self.last_names[t] = [(p, s) for p, s, m in players[t] if m > 0] or self.last_names.get(t, [])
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


def build(games, box, team, lineups=True, until=None):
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
            h = state.features(g.home_id, date, names(g.home_id))
            a = state.features(g.away_id, date, names(g.away_id))
            rows.append((g.game_id, g.season, date, g.home_score, g.away_score,
                         *h, *a, *state.context(g.home_id, g.away_id, g.neutral_site), g.season_type == 3))
        for g in today:
            state.learn(g, players[g.game_id], stats[g.game_id], teams[g.game_id])
    cols = (["game_id", "season", "date", "home_score", "away_score"] + ["h_" + n for n in NAMES]
            + ["a_" + n for n in NAMES] + ["home_court", "home_edge", "hca", "mu", "mu_pace", "playoff"])
    return pd.DataFrame(rows, columns=cols), state


def matrices(f):
    h, a = f[["h_" + n for n in NAMES]].to_numpy(float), f[["a_" + n for n in NAMES]].to_numpy(float)
    where = f[["home_court", "home_edge", "hca", "playoff"]].to_numpy(float)
    level = f[["mu", "mu_pace", "playoff"]].to_numpy(float)
    return {"margin": np.hstack([h - a, where]), "total": np.hstack([h + a, level])}


def targets(f):
    return {"margin": (f.home_score - f.away_score).to_numpy(float),
            "total": (f.home_score + f.away_score).to_numpy(float)}


def fit_predict(train, test):
    """返回 {margin/total: (预测值, 误差标准差)}。越近的赛季权重越高，总分水平变得快所以衰减更快。"""
    age, out = train.season.max() - train.season.to_numpy(), {}
    for k, decay in (("margin", 0.95), ("total", 0.85)):
        x, y, w = matrices(train)[k], targets(train)[k], decay ** age
        model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 17)))
        model.fit(x, y, ridgecv__sample_weight=w)
        sd = np.sqrt(np.average((y - model.predict(x)) ** 2, weights=w))
        out[k] = model.predict(matrices(test)[k]), sd
    return out


def backtest():
    lines = pd.read_parquet(REPO / "nba/betting_lines/closing_lines_odds_api.parquet").set_index("game_id")
    for label, lineups in (("知道当天首发和缺阵", True), ("只用上一场的名单", False)):
        f = build(*load(), lineups=lineups)[0]
        f = f[f.season >= 2012]
        parts = []
        for season in range(2021, f.season.max() + 1):
            test = f[f.season == season]
            pred = fit_predict(f[f.season < season], test)
            parts.append(test[["game_id", "season", "home_score", "away_score"]].assign(
                margin=pred["margin"][0], total=pred["total"][0]))
        p = pd.concat(parts).join(lines[["home_point", "over_under"]], on="game_id").dropna()
        actual = targets(p)
        print(f"\n{label}：{len(p)} 场，{p.season.min()}–{p.season.max()} 赛季")
        for k, name, line in (("margin", "分差", -p.home_point), ("total", "总分", p.over_under)):
            edge, beat = (p[k] - line).to_numpy(), actual[k] - line.to_numpy()
            coef = np.polyfit(edge, beat, 1)[0]
            err = 1.96 * beat.std() / edge.std() / len(edge) ** 0.5
            print(f"  {name} 平均误差：模型 {np.abs(actual[k] - p[k]).mean():.2f}，收盘盘口 {np.abs(beat).mean():.2f}；"
                  f"分歧里有多少是对的 {coef:.0%} ± {err:.0%}")
            for gap in (0, 3, 5):
                q = (np.abs(edge) >= gap) & (beat != 0)
                win = (np.sign(edge) == np.sign(beat))[q]
                print(f"    与盘口相差 {gap}+ 分时下注：胜率 {win.mean():.1%} ± {1.96 * (.25 / len(win)) ** .5:.1%}"
                      f"（{len(win)} 注，-110 保本 52.4%）")


def pinnacle(date):
    """最近一次快照里 Pinnacle 的盘口：{(客队, 主队): (主队让分, 总分)}。"""
    files = sorted((ev.DATA / "basketball_nba").glob("*.json.gz"))
    if not files:
        return {}
    *_, last = ev.load("basketball_nba")
    out = {}
    for g in last["games"]:
        if ev.when(g["commence_time"]).astimezone(ZoneInfo("America/New_York")).date() != date.date():
            continue
        fair = ev.fair_lines(g)
        home = [pt for n, pt in fair.get("spreads", {}) if n == g["home_team"]]
        total = [pt for _, pt in fair.get("totals", {})]
        if home and total:
            out[g["away_team"], g["home_team"]] = home[0], total[0]
    return out


def predict(date, out, back):
    games, box, team = load()
    f, state = build(games, box, team, until=date)
    names = (box.dropna(subset="athlete_display_name").drop_duplicates("athlete_id", keep="last")
             .set_index("athlete_id").athlete_display_name)
    ids = {n.lower(): i for i, n in names.items()}
    if unknown := [n for n in out + back if n.lower() not in ids]:
        raise SystemExit("找不到球员：" + ", ".join(unknown))
    out, back = {ids[n.lower()] for n in out}, {ids[n.lower()] for n in back}
    day = games[games.game_date == date]
    if day.empty:
        raise SystemExit(f"{date:%Y-%m-%d} 没有比赛")
    print("数据截至", f.date.max().date())
    rows, notes = [], []
    for g in day.itertuples():
        state.new_season(g.season)
        row = [g.game_id, g.season, date, 0, 0]
        for t in (g.home_id, g.away_id):
            regulars = state.last_lineup[t]
            lineup = {p: s for p, s in state.last_names[t] if p not in out}
            lineup |= {p: state.p_start[p] > 0.5 for p in back if p in regulars and p not in lineup}
            for p in sorted(lineup, key=lambda p: -state.p_exp[p]):
                if sum(lineup.values()) < 5:
                    lineup[p] = True
            row += list(state.features(t, date, list(lineup.items())))
            starters = "、".join(names[p] for p, s in lineup.items() if s)
            absent = "、".join(names[p] for p, m in regulars.items() if p not in lineup and m >= 15)
            notes.append(f"    {names_of(g, t)} 首发 {starters}" + (f"；算作缺阵 {absent}" if absent else ""))
        rows.append(row + [*state.context(g.home_id, g.away_id, g.neutral_site), g.season_type == 3])
    pred = fit_predict(f[f.season >= 2012], pd.DataFrame(rows, columns=f.columns))
    lines = pinnacle(date)
    for i, g in enumerate(day.itertuples()):
        (m, sd), t = (pred["margin"][0][i], pred["margin"][1]), pred["total"][0][i]
        print(f"\n{g.away_display_name} {(t - m) / 2:.1f} @ {g.home_display_name} {(t + m) / 2:.1f}"
              f"   主队让分 {-m:+.1f}  总分 {t:.1f}  主队胜率 {NormalDist().cdf(m / sd):.0%}")
        # ESPN 和赔率接口只有快船的写法不同
        key = tuple(n.replace("LA Clippers", "Los Angeles Clippers") for n in (g.away_display_name, g.home_display_name))
        if key in lines:
            print("    Pinnacle 主队让分 {:+g}  总分 {:g}".format(*lines[key]))
        print("\n".join(notes[2 * i:2 * i + 2]))


def names_of(g, team):
    return g.home_display_name if team == g.home_id else g.away_display_name


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["update", "backtest", "predict"])
    cli.add_argument("date", nargs="?", default=f"{datetime.now(ZoneInfo('America/New_York')):%Y-%m-%d}")
    cli.add_argument("--out", default="")
    cli.add_argument("--in", dest="back", default="")
    args = cli.parse_args()
    split = lambda text: [n.strip() for n in text.split(",") if n.strip()]
    if args.command == "predict":
        predict(pd.Timestamp(args.date), split(args.out), split(args.back))
    else:
        {"update": update, "backtest": backtest}[args.command]()
