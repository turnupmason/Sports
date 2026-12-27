"""见 协议.md。python3 考.py nba|足球"""
import sys, warnings; from pathlib import Path; warnings.filterwarnings("ignore"); H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "nba")]
import numpy as np, pandas as pd, glob; from 起局 import 盘, 键
from concurrent.futures import ProcessPoolExecutor
lg = sys.argv[1]
if lg == "nba":
    import model as M, nba
    g = pd.read_parquet(H.parent / "nba/data/早盘特征.parquet"); s = pd.concat([pd.read_parquet(p, columns=["game_id", "date", "home_id"]) for p in glob.glob(str(nba.REPO / "nba/schedules/parquet/nba_schedule_[12][0-9][0-9][0-9].parquet")) if int(p[-12:-8]) >= nba.FIRST]).drop_duplicates("game_id").rename(columns={"date": "start"}); g["game_id"] = g.game_id.astype(int); s["game_id"] = s.game_id.astype(int); g = g.merge(s, on="game_id", validate="1:1"); assert len(g) == 22253
    off = {**{i: -5 for i in (1, 2, 5, 8, 11, 14, 17, 18, 19, 20, 27, 28, 30)}, **{i: -6 for i in (3, 4, 6, 10, 15, 16, 24, 25, 29)}, 7: -7, 26: -7, 21: -7, **{i: -8 for i in (9, 12, 13, 22, 23)}}; g["off"] = g.home_id.astype(int).map(off); 末 = int(__import__("os").environ.get("末季", 2026)); g = g[g.season <= 末].sort_values("start").reset_index(drop=True); g["y"] = (g.home_score - g.away_score).astype(float); g["p"] = np.nan
    for z in range(2012, 末 + 1): a, b = g[g.season < z], g.season == z; g.loc[b, "p"] = M.score_model(a, g[b], "margin")[0]
    tr, te = g.season.between(2012, 2020).to_numpy(), g.season.between(2021, 2026).to_numpy()
else:
    g = pd.read_csv(H.parent / "data/足球比分.csv", low_memory=False).dropna(subset=["start", "home_g", "away_g"]); g = g[g.state == "STATUS_FULL_TIME"].drop_duplicates("id").sort_values("start").reset_index(drop=True); g["off"] = np.where(g.lg == "eng.1", 0, 1); g["y"] = g.home_g - g.away_g; e, p = {}, []
    for h, a, y in zip(g.home, g.away, g.y): q = e.get(h, 0) - e.get(a, 0) + .3; p.append(q); d = .06 * (np.clip(y, -3, 3) - q); e[h] = e.get(h, 0) + d; e[a] = e.get(a, 0) - d
    g["p"] = p; u = pd.to_datetime(g.start, utc=True); tr, te = ((u >= "2016-08-01") & (u < "2021-08-01")).to_numpy(), (u >= "2021-08-01").to_numpy()
t = (pd.to_datetime(g.start, utc=True).dt.tz_localize(None) + pd.to_timedelta(g.off, unit="h")); res = (g.y - g.p).to_numpy(); y, p0 = g.y.to_numpy(), g.p.to_numpy(); mu = res[tr].mean(); res = res - mu; p0 = p0 + mu
def X(k): f = 盘(t + pd.Timedelta(days=int(k)), g.off.to_numpy()); return f
def fit(k, full=False):
    f = X(k); Z = pd.get_dummies(f).to_numpy(np.float32); Z = Z - Z[tr].mean(0); A, r = Z[tr].astype(float), res[tr]; w, V = np.linalg.eigh(A.T @ A); w = w.clip(0); c = V.T @ (A.T @ r); best = None; n = len(r); rr = r @ r
    for al in np.logspace(1, 6, 21): b = c / (w + al); df = (w / (w + al)).sum(); sse = rr - 2 * b @ c + (b * b * w).sum(); gc = sse / n / (1 - df / n) ** 2; best = min(best or (9e9,), (gc, al, b), key=lambda x: x[0])
    q = Z @ (V @ best[2]); d = rm(p0[te] + q[te] - y[te]) - rm(p0[te] - y[te]); c1 = np.corrcoef(q[te], res[te])[0, 1] if q[te].std() > 1e-12 else 0; return (d, c1, best[1], q, f) if full else (d, c1)
rm = lambda v: np.sqrt(np.mean(v ** 2))
def ci(x): x = np.asarray(x, float); return f"{x.mean():.1%} ± {1.96 * x.std() / len(x) ** .5:.1%}（{len(x)} 场）"
if __name__ == "__main__":
    d, c, al, q, f = fit(0, True); print(lg, "训练", tr.sum(), "考", te.sum(), "用到的不同盘", len(set(zip(*[v.tolist() for v in 键(t, g.off.to_numpy())[:3]])))); print(f"考试段误差：原模型 {rm(p0[te] - y[te]):.4f}，加奇门变化 {d:+.4f}（负数才是变准），奇门预测和剩余误差相关 {c:+.4f}，收缩强度 {al:.0f}")
    print("训练段按这个权重看起来变准", round(rm(p0[tr] - y[tr]) - rm(p0[tr] + q[tr] - y[tr]), 4))
    ks = np.random.default_rng(11).integers(30, 3000, 200)
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(fit, ks, chunksize=5)))
    print(f"200 个假盘：误差变化中位 {np.median(z[:, 0]):+.4f}，5–95% {np.quantile(z[:, 0], .05):+.4f}～{np.quantile(z[:, 0], .95):+.4f}；真盘好过 {np.mean(d < z[:, 0]):.0%} 的假盘；相关系数好过 {np.mean(c > z[:, 1]):.0%}")
    for n, col, a, b in (("甲 日干主宫对时干客宫", "主客", ("主克客", "客生主"), ("客克主", "主生客")), ("乙 值符宫地盘对天盘", "符天地", ("主克客",), ("客克主",))):
        s = np.where(f[col].isin(a), 1, np.where(f[col].isin(b), -1, 0)); m = (s != 0) & (tr | te) & (y != 0); print(f"固定断法{n}：判对胜负 {ci((s * y > 0)[m])}；同一批场次原模型判对 {ci((p0 * y > 0)[m])}；强弱扣掉后方向对 {ci((s * res > 0)[m])}")
    if lg == "nba":
        L = -g.home_point.to_numpy(float); m = te & np.isfinite(L) & (y != L); print("有收盘让分的考试场次", m.sum(), f"误差：收盘盘口 {rm(L[m] - y[m]):.3f}，原模型 {rm(p0[m] - y[m]):.3f}，原模型＋奇门 {rm(p0[m] + q[m] - y[m]):.3f}，盘口＋奇门 {rm(L[m] + q[m] - y[m]):.3f}")
        hit = lambda s, k: ci((s * (y - L) > 0)[k]); print("只按奇门方向对收盘让分：", hit(q, m)); k = m & (abs(q) >= np.quantile(abs(q[m]), .8)); print("奇门最有把握的两成：", hit(q, k)); print("原模型：", hit(p0 - L, m), "；原模型＋奇门：", hit(p0 + q - L, m))
        for n, col, a, b in (("甲", "主客", ("主克客", "客生主"), ("客克主", "主生客")), ("乙", "符天地", ("主克客",), ("客克主",))): s = np.where(f[col].isin(a), 1, np.where(f[col].isin(b), -1, 0)); print(f"固定断法{n}对收盘让分：", hit(s, m & (s != 0)))
