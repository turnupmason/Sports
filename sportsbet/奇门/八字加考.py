"""协议.md「八字加考」：2003–2011 赛季，断法照第十一轮原样。"""
import numpy as np, pandas as pd, re
from pathlib import Path
from 起局 import 键
R = Path("/home/user/sportsdataverse/hoopr-nba-data/nba"); 季 = range(1996, 2012)
b = pd.concat([pd.read_parquet(R / f"player_box/parquet/player_box_{z}.parquet", columns=["game_id", "season", "game_date", "team_id", "athlete_id", "points", "minutes"]) for z in 季]); b[["points", "minutes"]] = b[["points", "minutes"]].apply(pd.to_numeric, errors="coerce"); b = b[b.minutes.fillna(0) > 0].sort_values(["game_date", "game_id"])
q = b.groupby(["athlete_id", "season"]).points; b["n"] = q.cumcount(); b["均"] = (q.cumsum() - b.points) / b.n.replace(0, np.nan); 上 = q.mean().reset_index(); 上["season"] += 1
b = b.merge(上.rename(columns={"points": "旧"}), on=["athlete_id", "season"], how="left"); b["力"] = b["均"].where(b.n >= 5, b["旧"]).fillna(b["均"]).fillna(0)
星 = b.sort_values("力").drop_duplicates(["game_id", "team_id"], keep="last").set_index(["game_id", "team_id"]).athlete_id
g = pd.concat([pd.read_parquet(R / f"schedules/parquet/nba_schedule_{z}.parquet", columns=["game_id", "season", "season_type", "date", "neutral_site", "home_id", "away_id", "home_score", "away_score"]) for z in 季])
g[["home_id", "away_id", "home_score", "away_score"]] = g[["home_id", "away_id", "home_score", "away_score"]].apply(pd.to_numeric); g = g[g.season_type.isin([2, 3]) & (g.home_id <= 30) & (g.away_id <= 30) & (g.home_score + g.away_score > 0)].drop_duplicates("game_id"); g["u"] = pd.to_datetime(g.date, utc=True); g = g.sort_values(["u", "game_id"]).reset_index(drop=True); y = (g.home_score - g.away_score).to_numpy(float)
强 = pd.read_parquet("../nba/data/早年预测.parquet").set_index("game_id").p; p = 强.reindex(g.game_id).to_numpy()
off = g.home_id.astype(int).map({**{i: -5 for i in (1, 2, 5, 8, 11, 14, 17, 18, 19, 20, 27, 28, 30)}, **{i: -6 for i in (3, 4, 6, 10, 15, 16, 24, 25, 29)}, 7: -7, 26: -7, 21: -7, **{i: -8 for i in (9, 12, 13, 22, 23)}}).to_numpy(); off = np.where((g.home_id == 25) & (g.season <= 2008), -8, off)   # 2008 年前是西雅图
t = g.u.dt.tz_localize(None) + pd.to_timedelta(off, unit="h"); 日 = 键(t, off)[3]
c = pd.concat([pd.read_parquet(f, columns=["athlete_id", "date_of_birth"]) for f in sorted((R / "player_core/parquet").glob("*.parquet"))]).drop_duplicates("athlete_id", keep="last").set_index("athlete_id"); 生 = pd.to_datetime(c.date_of_birth.str[:10], errors="coerce").dropna(); 主表 = pd.Series(((生 - pd.Timestamp("2000-01-07")).dt.days % 10).to_numpy(), 生.index)
H, A = (星.reindex(pd.MultiIndex.from_arrays([g.game_id, g[k]])).to_numpy() for k in ("home_id", "away_id")); 考 = np.isfinite(p) & pd.Series(H).isin(主表.index).to_numpy() & pd.Series(A).isin(主表.index).to_numpy(); g, y, p, 日, t, H, A = g[考], y[考], p[考], np.asarray(日)[考], t[考], H[考], A[考]
干五, 支五 = np.array([1, 1, 3, 3, 2, 2, 4, 4, 0, 0]), np.array([0, 2, 1, 1, 2, 3, 3, 2, 4, 4, 2, 0])
s_ = Path("合参.py").read_text(); assert "干五 = np.array([1, 1, 3, 3, 2, 2, 4, 4, 0, 0])" in s_ and "支行 = np.array([0, 2, 1, 1, 2, 3, 3, 2, 4, 4, 2, 0])" in s_
生谁 = {0: 1, 1: 3, 3: 2, 2: 4, 4: 0}; 克谁 = {0: 3, 1: 2, 3: 4, 2: 0, 4: 1}   # 水木土火金＝0 1 2 3 4
帮表 = np.array([[(生谁[w] == m) + (w == m) - (克谁[w] == m) for m in range(5)] for w in range(5)])
def 断(日, 表): h, a = 干五[表.loc[H].to_numpy()], 干五[表.loc[A].to_numpy()]; f = lambda m: 帮表[干五[日 % 10], m] + 帮表[支五[日 % 12], m]; return np.sign(f(h) - f(a))
准 = lambda v, z: np.mean((v * z > 0)[v != 0])
for 名, m in (("2003–2011（主）", (g.season >= 2003).to_numpy()), ("1997–2002（另一批）", (g.season < 2003).to_numpy())):
    v = 断(日, 主表)[m]; 余 = (y - p)[m]; 余 = 余 - 余.mean(); rng = np.random.default_rng(41)
    错 = np.array([准(断(日 + int(rng.integers(1, 60)), 主表.sample(frac=1, random_state=int(k)).set_axis(主表.index))[m], 余) for k in rng.integers(1, 10 ** 8, 1000)])
    print(f"{名} 共 {m.sum()} 场，出手 {(v != 0).sum()}；完整模型判对 {np.mean((p * y > 0)[m]):.1%}；八字判对胜负 {准(v, y[m]):.2%}，扣掉强弱 {准(v, 余):.2%} ± {.98 / (v != 0).sum() ** .5:.1%}，好过 {np.mean(准(v, 余) > 错):.1%} 的错盘")
