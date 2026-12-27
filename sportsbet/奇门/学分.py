"""见 协议.md 第五轮。python3 学分.py nba|足球|书例"""
import sys, os; from pathlib import Path
书例 = sys.argv[1] == "书例"; sys.argv[1] = "足球" if 书例 else sys.argv[1]; os.environ["末季"] = "2027"
_p = Path(__file__).resolve().parent / "资料打分.py"; __file__ = str(_p); exec(_p.read_text().split("表, 号 = [], {}")[0])
from scipy.optimize import nnls; from 起局 import 支宫
干序 = "戊乙丙丁己庚辛壬癸"; 门序 = "开休生伤杜景死惊"; V = {"+": 1, "-": -1, "0": 0}
十干 = dict(zip(干序, "-m++----m m-++m---0 ++-+m-+-- ++0+---+- m0-0----- ---m----- --m+----- ++-0-0--- mm-------".split()))   # 天盘干→各地盘干；m＝随门吉凶
门门 = dict(zip(门序, "+++--00- +++----- +++--+-+ -------- ++------ +-+-00-- +-0--0-- 0++-0---".split())); 门干 = dict(zip(门序, "++++0-0-- +0+++0--- +++++-+++ --------- -0------- 0-------- --------- ---------".split()))
门行 = dict(zip("休生伤杜景死惊开", [0, 2, 1, 1, 3, 2, 4, 4])); 本门 = dict(zip([1, 8, 3, 4, 9, 2, 7, 6], "休生伤杜景死惊开")); 环宫 = 环
生克 = lambda a, b: 1 if a == b or 生[a] == b else -1 if 克[a] == b else 0    # a 对 b：生扶、克
项名 = ("宫旺 星旺 门旺 干旺 星助宫 宫生星 门助宫 门迫 门制 星克门 门克星 地干助天干 天干克地干 空亡 入墓 击刑 马星 庚临 辛临 丙临 三奇 奇得吉门 奇门得阴神 十干克应 门加门 门加干 值使助 值符助 景门助 惊门助 得值使 " + " ".join("门" + x for x in 门序) + " " + " ".join("星" + x for x in "蓬任冲辅英芮柱心") + " " + " ".join("神" + x for x in "符蛇阴合虎武地天")).split()
正 = np.array([1] * 7 + [-1, -1, 1, -1, 1, -1, -1, -1, -1, 1, -1, 1, 1] + [1] * 11 + [1, 1, 1, -1, -1, 1, -1, -1] + [-1, 1, 1, 1, 1, -1, -1, 1] + [1, -1, 1, 1, -1, -1, 1, 1]); assert len(正) == len(项名)   # 书上的吉凶方向
盘名 = "阴时利主 时克日 伏吟 反吟 门宫主客 星宫主客 日庚 辛金牌 符格 克 受生 旺克衰".split(); 正盘 = np.array([1, 1, 1, -1] + [1] * 8)
def 全盘(局, 阳, 时, 日干, m):
    f = 排(局, 阳, 时, 日干); G = {p: [f[f"{p}{c}"] for c in "天地门星神"] for p in 环}; 时字 = 仪[时 // 10] if 时 % 10 == 0 else 干[时 % 10]; 找 = lambda i, z, d: next((p for p in 环 if G[p][i] == z), d); 芮 = 找(3, "芮", 2)
    符 = 找(4, "符", 2); 原 = 找(1, 仪[时 // 10], 2); 使 = 找(2, 本门[原], 2); 景, 惊 = 找(2, "景", 2), 找(2, "惊", 7); 空 = {支宫[(10 - 时 // 10 * 2) % 12], 支宫[(11 - 时 // 10 * 2) % 12]}; 马 = {0: 8, 1: 6, 2: 2, 3: 4}[时 % 12 % 4]; R = []
    for p in 环:
        g, d, n, x, s = G[p]; w, a, e, b = 宫行[p], 星行[x], 门行[n], 干行[g]; c = 十干[g][干序.index(d)]; 吉 = n in "开休生"; c = (1 if 吉 else -1 if n in "死惊伤" else 0) if c == "m" else V[c]
        r = [令(w, m), 令(a, m), 令(e, m), 令(b, m), 生克(a, w), 生[w] == a, 生克(e, w) == 1, 克[e] == w, 克[w] == e, 克[a] == e, 克[e] == a, 生克(干行[d], b) == 1, 克[b] == 干行[d], p in 空, 墓[g] == p, 刑.get(g) == p, p == 马, g == "庚", g == "辛", g == "丙", g in "乙丙丁", g in "乙丙丁" and 吉, g in "乙丙丁" and 吉 and s in "阴合地", c, V[门门[n][门序.index(本门[p])]], V[门干[n][干序.index(d)]], 生克(宫行[使], w), 生克(宫行[符], w), 生克(宫行[景], w), 生克(宫行[惊], w), p == 使]
        R.append(r + [n == z for z in 门序] + [x == z for z in "蓬任冲辅英芮柱心"] + [s == z for z in "符蛇阴合虎武地天"])
    日处 = 找(0, 日干, 芮); 庚处 = 找(0, "庚", 芮); 合 = G[符][0] + G[符][1]; rel = lambda i, tab: sum((克[宫行[p]] == tab[G[p][i]]) - (克[tab[G[p][i]]] == 宫行[p]) for p in 环) / 4
    B = [1 if 时 % 10 >= 5 else -1, 克[干行.get(时字 if 时 % 10 else "乙")] == 干行[日干], G[符][3] == {1: "蓬", 8: "任", 3: "冲", 4: "辅", 9: "英", 2: "芮", 7: "柱", 6: "心"}[符], abs(环.index(符) - 环.index(原)) == 4, rel(2, 门行), rel(3, 星行), (G[日处][1] == "庚") - (G[庚处][1] == 日干), RR[IX[找(1, "辛", 2)], IX[找(0, "辛", 芮)]], (合 in ("丙壬", "戊庚")) - (合 == "庚丙")]
    天 = lambda z: 找(0, z, 芮); 地 = lambda z: 找(1, z, 2)
    return R, B, [IX[v] for v in (地(时字), 天(时字), 地(日干), 天(日干), 符, 使, 庚处)], [IX[天(z)] for z in "戊己庚辛壬癸丁丙乙"], [令(宫行[p], m) for p in 环], [支宫[时 % 12]]
if 书例:
    for 名_, k in (("1995 女团，中国主对韩国客，中国胜", (4, True, 58, "戊", 3)), ("1995 男团，中国主对瑞典客，中国胜", (1, True, 11, "己", 3)), ("1998 荷兰主对巴西客，巴西胜", (2, False, 17, "乙", 2)), ("1998 法国主对克罗地亚客，法国胜（书断错）", (2, False, 28, "丙", 2)), ("1998 法国主对巴西客，法国胜", (5, False, 22, "庚", 2))):
        f = 排(*k[:4]); print(名_, {p: "".join(f[f"{p}{c}"] for c in "神门天星地") for p in 环})
    sys.exit()
表, 号 = [], {}
for 局, 阳, 时, 日尾, m in itertools.product(range(1, 10), (True, False), range(60), range(10), range(5)):
    if 日尾 % 5 * 2 % 10 == (时 % 10 - 时 % 12) % 10:
        for z in ([干[日尾]] if 日尾 else [仪[i] for i in range(6)]): 号[(局, 阳, 时, z, m)] = len(表); 表.append(全盘(局, 阳, 时, z, m))
TS, TB, TL, TM, TW = (np.array([r[i] for r in 表], dtype=np.float32 if i in (0, 1, 4) else int) for i in range(5)); off = g.off.to_numpy(); 名 = "ABCDEFG" if lg == "nba" else "ABCDE"
if lg == "nba":
    角 = lambda i: np.degrees(np.arctan2(np.sin(np.radians(C[i][1] + 98.6)) * np.cos(np.radians(C[i][0])), np.cos(np.radians(39.8)) * np.sin(np.radians(C[i][0])) - np.sin(np.radians(39.8)) * np.cos(np.radians(C[i][0])) * np.cos(np.radians(C[i][1] + 98.6)))) % 360
    fh, fa = (np.array([int((角(i) + 22.5) // 45) % 8 for i in v]) for v in (hid, aid)); 序 = "戊己庚辛壬癸丁丙乙"; mh, ma_ = (np.array([序.index(z) for z in v]) for v in (命主, 命客))
    a1, va, te, 新 = g.season.between(2012, 2017).to_numpy(), g.season.between(2018, 2020).to_numpy(), g.season.between(2021, 2026).to_numpy(), (g.season == 2027).to_numpy()
else: a1, va, 新 = ((u >= "2016-08-01") & (u < "2019-08-01")).to_numpy(), ((u >= "2019-08-01") & (u < "2021-08-01")).to_numpy(), None
tr = a1 | va; 符号 = np.concatenate([正, 正盘]).astype(np.float32)
def 取(k):
    tt = t + pd.Timedelta(days=int(k)); 局, 阳, 时, 日 = 键(tt, off); q = (((黄经(pd.DatetimeIndex(tt).to_julian_date().to_numpy() - off / 24) - 270) % 360) // 15).astype(int); m = np.array(月行)[(q + 1) // 2 % 12]
    r = np.array([号[(int(a), bool(b), int(c), 仪[d // 10] if d % 10 == 0 else 干[d % 10], int(e))] for a, b, c, d, e in zip(局, 阳, 时, 日, m)]); L = TL[r]; 同 = L[:, 3] == L[:, 1]
    P = {"A": (L[:, 0], L[:, 1]), "B": (L[:, 2], L[:, 3]), "C": (L[:, 4], L[:, 5]), "D": (L[:, 4], L[:, 6]), "E": (np.where(同, L[:, 4], L[:, 3]), np.where(同, L[:, 6], L[:, 1]))}
    if lg == "nba": P |= {"F": (fh, fa), "G": (TM[r, mh], TM[r, ma_])}
    for n in 名:
        h, c = P[n]; w = TW[r, h] - TW[r, c]; H5, C5 = np.array([宫行[p] for p in 环])[h], np.array([宫行[p] for p in 环])[c]; K = np.array([克[i] for i in range(5)]); S5 = np.array([生[i] for i in range(5)]); ke = (K[H5] == C5) * 1. - (K[C5] == H5); yield n, np.column_stack([TS[r, h] - TS[r, c], TB[r], ke, (S5[C5] == H5) * 1. - (S5[H5] == C5), np.where(ke * w > 0, ke, 0)]).astype(np.float32) * 符号
def 解(X_, m, 正限, 比): Z = X_[m].astype(float); r = res[m]; sd = Z.std(0); sd[sd < 1e-9] = np.inf; Z = Z / sd; Gm = Z.T @ Z + 比 * np.eye(Z.shape[1]); c = Z.T @ r; b = nnls(U := np.linalg.cholesky(Gm).T, np.linalg.solve(U.T, c))[0] if 正限 else np.linalg.solve(Gm, c); return b / sd   # 不加常数项：没有主场偏向，主场已在原模型里
def 误(q, m): return rm(q[m] - res[m]) - rm(res[m])
def 全程(k, 细=False):
    XS = list(取(k)); best = (9, None); 和 = {}
    for 正限 in (True, False):
        for 比 in (300, 3000, 30000):
            qs = [X_ @ 解(X_, a1, 正限, 比) for _, X_ in XS]
            for n, q in list(zip(名, qs)) + [("平均", np.mean(qs, 0))]: best = min(best, (误(q, va), (n, 正限, 比)), key=lambda z: z[0])
    n, 正限, 比 = best[1]; W = [解(X_, tr, 正限, 比) for z, X_ in XS if n in (z, "平均")]; q = np.mean([X_ @ w for (z, X_), w in zip([x for x in XS if n in (x[0], "平均")], W)], 0)
    a = 误(q, te), np.corrcoef(q[te], res[te])[0, 1] if q[te].std() > 1e-9 else 0.; return (*a, best, q, np.mean(W, 0)) if 细 else a
if __name__ == "__main__":
    d, c, best, q, w = 全程(0, True); print(lg, "学", a1.sum(), "挑", va.sum(), "考", te.sum(), "每种取法项数", len(符号)); print("挑中：主客取法", best[1][0], "，", "方向照书只学轻重" if best[1][1] else "方向也让数据定", "，收缩", best[1][2], f"；挑选段误差变化 {best[0]:+.4f}；考试段误差变化 {d:+.4f}，相关 {c:+.4f}")
    o = np.argsort(-abs(w * 1))[:10]; 全名 = 项名 + 盘名; print("学出来最重的十项（正＝和书上方向一致）：", "、".join(f"{全名[i]}{w[i]:+.2f}" for i in o)); print("没分到分的项：", sum(abs(w) < 1e-9), "/", len(w))
    ks = np.random.default_rng(15).integers(30, 3000, 200)
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(全程, ks, chunksize=5)))
    print(f"200 个假盘走同样流程：误差变化中位 {np.median(z[:, 0]):+.4f}，最好 {z[:, 0].min():+.4f}；真盘好过 {np.mean(d < z[:, 0]):.1%}（误差）、{np.mean(c > z[:, 1]):.1%}（相关）")
    s = np.sign(q); k = te & (s != 0) & (y != 0); big = k & (abs(q) >= np.quantile(abs(q[k]), .8)); print(f"扣掉强弱后方向对 {ci((s * res > 0)[te & (s != 0)])}；最有把握两成 {ci((s * res > 0)[big])}；信息判对胜负 {ci((p0 * y > 0)[k])}，信息＋盘 {ci(((p0 + q) * y > 0)[k])}")
    if lg == "nba":
        L = -g.home_point.to_numpy(float); hit = lambda v, m: ci((v * (y - L) > 0)[m])
        for 段, mm in (("2021–2026", te), ("2027 赛季（没看过）", 新)): m = mm & np.isfinite(L) & (y != L); e = p0 + q - L; print(段, "对收盘让分：只听盘", hit(q, m & (q != 0)), "；盘最有把握两成", hit(q, m & (abs(q) >= np.quantile(abs(q[m]), .8))), "；只听信息", hit(p0 - L, m), "；信息＋盘", hit(e, m), "；两者同向", hit(q, m & (q * (p0 - L) > 0)), f"；误差 盘口 {rm(L[m] - y[m]):.3f} 信息 {rm(p0[m] - y[m]):.3f} 信息＋盘 {rm(p0[m] + q[m] - y[m]):.3f}")
