"""见 协议.md 第二轮。python3 一盘多看.py nba"""
import sys; from pathlib import Path
__file__ = str(Path(__file__).resolve().parent / "考.py"); exec(Path(__file__).read_text().split('if __name__ == "__main__":')[0])
from 起局 import 仪, 干, 环, 宫行, 关系
C = {1: (33.76, -84.40, 1946), 2: (42.37, -71.06, 1946), 3: (29.95, -90.08, 2002), 4: (41.88, -87.67, 1966), 5: (41.50, -81.69, 1970), 6: (32.79, -96.81, 1980), 7: (39.75, -105.01, 1967), 8: (42.34, -83.06, 1941), 9: (37.77, -122.39, 1946), 10: (29.75, -95.36, 1967), 11: (39.76, -86.16, 1967), 12: (34.04, -118.27, 1970), 13: (34.04, -118.27, 1947), 14: (25.78, -80.19, 1988), 15: (43.05, -87.92, 1968), 16: (44.98, -93.28, 1989), 17: (40.68, -73.97, 1967), 18: (40.75, -73.99, 1946), 19: (28.54, -81.38, 1989), 20: (39.90, -75.17, 1946), 21: (33.45, -112.07, 1968), 22: (45.53, -122.67, 1970), 23: (38.58, -121.50, 1945), 24: (29.43, -98.44, 1967), 25: (35.46, -97.52, 1967), 26: (40.77, -111.90, 1974), 27: (38.90, -77.02, 1961), 28: (43.64, -79.38, 1995), 29: (35.14, -90.05, 1995), 30: (35.23, -80.84, 1988)}
s2 = pd.concat([pd.read_parquet(p, columns=["game_id", "away_id"]) for p in glob.glob(str(nba.REPO / "nba/schedules/parquet/nba_schedule_[12][0-9][0-9][0-9].parquet")) if int(p[-12:-8]) >= nba.FIRST]).drop_duplicates("game_id"); s2["game_id"] = s2.game_id.astype(int)
hid = g.home_id.astype(int).tolist(); aid = g[["game_id"]].merge(s2, on="game_id", how="left", validate="1:1").away_id.astype(int).tolist()
def 方位宫(h, a):
    (a1, b1, _), (a2, b2, _) = C[h], C[a]; r = np.radians; d = r(b2 - b1); b = np.degrees(np.arctan2(np.sin(d) * np.cos(r(a2)), np.cos(r(a1)) * np.sin(r(a2)) - np.sin(r(a1)) * np.cos(r(a2)) * np.cos(d))) % 360; return 环[int((b + 22.5) // 45) % 8]
def 命(i): k = (C[i][2] - 4) % 60; return 仪[k // 10] if k % 10 == 0 else 干[k % 10]
assert 方位宫(14, 2) in (1, 8) and 方位宫(2, 14) in (9, 2) and 方位宫(18, 9) in (6, 7) and 命(1) == "丙" and 命(3) == "壬" and 命(26) == "癸"
来 = [方位宫(h, a) for h, a in zip(hid, aid)]; 座 = [环[(环.index(p) + 4) % 8] for p in 来]; 命主, 命客 = [命(i) for i in hid], [命(i) for i in aid]
def X(k):
    f = 盘(t + pd.Timedelta(days=int(k)), g.off.to_numpy()); R = f.to_dict("records"); 处 = lambda r, z: next((p for p in 环 if r[f"{p}天"] == z), next(p for p in 环 if r[f"{p}星"] == "芮")); out = []
    for r, p, q, m, n in zip(R, 来, 座, 命主, 命客):
        a, b = 处(r, m), 处(r, n); e = {}
        for w, z in (("来", p), ("座", q), ("命主", a), ("命客", b)): e |= {w + c: r[f"{z}{c}"] for c in "天地门星神"} | {w + "空": str(z in ())}
        out.append(e | {"来对主": 关系(宫行[int(r["主宫"])], 宫行[p]), "命对命": 关系(宫行[a], 宫行[b]), "命同宫": str(a == b)})
    return pd.concat([f, pd.DataFrame(out).drop(columns=["来空", "座空", "命主空", "命客空"])], axis=1)
if __name__ == "__main__":
    d, c, al, q, f = fit(0, True); print("不同的看法（盘＋四个宫）", len(set(zip(f.主宫, f.客宫, 来, 命主, 命客, f["1天"], f["1门"], f["1星"], f["1神"]))), "训练", tr.sum(), "考", te.sum()); print(f"考试段误差：原模型 {rm(p0[te] - y[te]):.4f}，加一盘多看变化 {d:+.4f}，相关 {c:+.4f}，收缩强度 {al:.0f}")
    ks = np.random.default_rng(12).integers(30, 3000, 200)
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(fit, ks, chunksize=5)))
    print(f"200 个假盘：误差变化中位 {np.median(z[:, 0]):+.4f}，5–95% {np.quantile(z[:, 0], .05):+.4f}～{np.quantile(z[:, 0], .95):+.4f}；真盘好过 {np.mean(d < z[:, 0]):.1%} 的假盘；相关系数好过 {np.mean(c > z[:, 1]):.1%}")
    L = -g.home_point.to_numpy(float); m = te & np.isfinite(L) & (y != L); hit = lambda s, k: ci((s * (y - L) > 0)[k]); print("只按一盘多看的方向对收盘让分：", hit(q, m), "；最有把握两成：", hit(q, m & (abs(q) >= np.quantile(abs(q[m]), .8))))
    print("盘口误差", round(rm(L[m] - y[m]), 3), "盘口＋一盘多看", round(rm(L[m] + q[m] - y[m]), 3), "原模型", round(rm(p0[m] - y[m]), 3), "原模型＋一盘多看", round(rm(p0[m] + q[m] - y[m]), 3))
    for n, s in (("丙 客队方位得吉门", np.where(f.来门.isin(list("开休生")), -1, np.where(f.来门.isin(list("死惊伤")), 1, 0))), ("丁 年命宫生克", np.where(f.命对命.isin(["主克客", "客生主"]), 1, np.where(f.命对命.isin(["客克主", "主生客"]), -1, 0)))):
        k = (s != 0) & (tr | te) & (y != 0); print(f"固定断法{n}：判对胜负 {ci((s * y > 0)[k])}；原模型同场 {ci((p0 * y > 0)[k])}；扣掉强弱后 {ci((s * res > 0)[k])}；对收盘让分 {hit(s, m & (s != 0))}")
