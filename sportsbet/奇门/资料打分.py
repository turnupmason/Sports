"""见 协议.md 第三轮。python3 资料打分.py nba|足球"""
import sys; from pathlib import Path
__file__ = str(Path(__file__).resolve().parent / "考.py"); lg = sys.argv[1]; src = "一盘多看.py" if lg == "nba" else "考.py"; exec((Path(__file__).parent / src).read_text().split('def X(k):' if lg == "nba" else "def X(k)")[0].replace('Path(__file__).resolve().parent / "考.py"', 'Path(__file__)'))
import itertools; from 起局 import 排, 键, 环, 宫行, 干行, 仪, 干, 克, 生, 黄经
rm = lambda v: np.sqrt(np.mean(v ** 2)); ci = lambda x: f"{np.mean(x):.1%} ± {1.96 * np.std(x) / max(len(x), 1) ** .5:.1%}（{len(x)} 场）"
星行 = dict(zip("蓬任冲辅英芮柱心", [0, 2, 1, 1, 3, 2, 4, 4])); 墓 = dict(zip("乙丙丁戊己庚辛壬癸", [2, 6, 8, 6, 8, 8, 4, 4, 2])); 刑 = dict(zip("戊己庚辛壬癸", [3, 2, 8, 9, 4, 4])); 吉格, 凶格 = {"戊丙", "丙戊"}, {"辛乙", "癸丁"}
月行 = [0, 2, 1, 1, 2, 3, 3, 2, 4, 4, 2, 0]; 令 = lambda x, m: 1 if x == m or 生[m] == x else -1 if 克[x] == m or 克[m] == x else 0   # 旺相＋、囚死−、休 0
胜 = lambda a, b: 1 if 克[a] == b or 生[b] == a else -1 if 克[b] == a or 生[a] == b else 0; RR = np.array([[胜(宫行[a], 宫行[b]) for b in 环] for a in 环]); IX = {p: i for i, p in enumerate(环)}
对 = lambda 来, p: 1 if 生[来] == 宫行[p] or 来 == 宫行[p] else -1 if 克[来] == 宫行[p] else 0
def 一盘(局, 阳, 时, 日干, m):
    f = 排(局, 阳, 时, 日干); 时字 = 仪[时 // 10] if 时 % 10 == 0 else 干[时 % 10]; 芮 = next(p for p in 环 if f[f"{p}星"] == "芮"); 天处 = lambda z: next((p for p in 环 if f[f"{p}天"] == z), 芮); 地处 = lambda z: next((p for p in 环 if f[f"{p}地"] == z), 2)
    符 = next(p for p in 环 if f[f"{p}神"] == "符"); 原 = 地处(仪[时 // 10]); 使 = next(p for p in 环 if f[f"{p}门"] == dict(zip([1, 8, 3, 4, 9, 2, 7, 6], "休生伤杜景死惊开"))[原]); 景 = next(p for p in 环 if f[f"{p}门"] == "景")
    from 起局 import 支宫; 空 = {支宫[(10 - 时 // 10 * 2) % 12], 支宫[(11 - 时 // 10 * 2) % 12]}; S, Z, 坏 = [], [], []
    for p in 环:
        g, d, x, n, s, w = f[f"{p}天"], f[f"{p}地"], f[f"{p}星"], f[f"{p}门"], f[f"{p}神"], 宫行[p]; e = 星行[x]; 入 = 墓[g] == p and 令(干行[g], m) != 1; 击 = 刑.get(g) == p
        S.append(令(w, m) + (1 if 生[e] == w or e == w else -1 if 生[w] == e or 克[w] == e else 0) + (x in "辅任心") - (x in "芮柱蓬") + (n in "开休生") - (n in "死惊伤") + (s in "符天合") - (s in "虎武蛇") - (p in 空) - 入 - 击 + (g + d in 吉格) - (g + d in 凶格) + 对(宫行[景], p)); Z.append(1 if p == 使 else (1 if 生[宫行[使]] == w else -1 if 克[宫行[使]] == w else 0)); 坏.append(p in 空 or 入 or 击)
    return S, Z, 坏, [IX[v] for v in (地处(时字), 天处(时字), 地处(日干), 天处(日干), 符, 使, 天处("庚"))], RR[IX[地处("辛")], IX[天处("辛")]], [IX[天处(z)] for z in "戊己庚辛壬癸丁丙乙"]
表, 号 = [], {}
for 局, 阳, 时, 日尾, m in itertools.product(range(1, 10), (True, False), range(60), range(10), range(5)):
    if 日尾 % 5 * 2 % 10 == (时 % 10 - 时 % 12) % 10:
        for z in ([干[日尾]] if 日尾 else [仪[i] for i in range(6)]): 号[(局, 阳, 时, z, m)] = len(表); 表.append(一盘(局, 阳, 时, z, m))
TS, TZ, TB, TL, TX, TM = (np.array([r[i] for r in 表]) for i in range(6)); 名 = "ABCDEFGH" if lg == "nba" else "ABCDEH"
off = g.off.to_numpy()
if lg == "nba":
    中 = lambda i: 环[int(((np.degrees(np.arctan2(np.sin(np.radians(C[i][1] + 98.6)) * np.cos(np.radians(C[i][0])), np.cos(np.radians(39.8)) * np.sin(np.radians(C[i][0])) - np.sin(np.radians(39.8)) * np.cos(np.radians(C[i][0])) * np.cos(np.radians(C[i][1] + 98.6)))) % 360) + 22.5) // 45) % 8]; assert 中(13) in (7, 2) and 中(2) in (3, 8) and 中(14) in (4, 9)
    fh, fa = (np.array([IX[中(i)] for i in v]) for v in (hid, aid)); 序 = "戊己庚辛壬癸丁丙乙"; mh, ma_ = (np.array([序.index(z) for z in v]) for v in (命主, 命客))
def 打(k):
    tt = t + pd.Timedelta(days=int(k)); 局, 阳, 时, 日 = 键(tt, off); q = (((黄经(pd.DatetimeIndex(tt).to_julian_date().to_numpy() - off / 24) - 270) % 360) // 15).astype(int); m = np.array(月行)[(q + 1) // 2 % 12]
    r = np.array([号[(int(a), bool(b), int(c), 仪[d // 10] if d % 10 == 0 else 干[d % 10], int(e))] for a, b, c, d, e in zip(局, 阳, 时, 日, m)]); L = TL[r]; i = np.arange(len(r))
    def 比(h, c, 用使=True): s = TS[r, h] - TS[r, c] + 2 * RR[h, c] + TX[r] + (TZ[r, h] - TZ[r, c] if 用使 else 0); return np.where(h == c, 0, s)
    o = {"A": 比(L[:, 0], L[:, 1]), "B": 比(L[:, 2], L[:, 3]), "C": 比(L[:, 4], L[:, 5], False), "D": 比(L[:, 4], L[:, 6])}; o["E"] = np.where(L[:, 3] == L[:, 1], o["D"], 比(L[:, 3], L[:, 1]))
    if lg == "nba": o["F"] = 比(fh, fa); o["G"] = 比(TM[r, mh], TM[r, ma_])
    o["H"] = sum(np.sign(v) for v in o.values()); return np.stack([o[n] for n in 名], 1).astype(float), TB[r, L[:, 3]], TB[r, L[:, 1]], L[:, :2]
use = tr | te; nz = use & (y != 0)
def 加(S): Q = S - S[tr].mean(0); b = np.linalg.lstsq(Q[tr], res[tr], rcond=None)[0]; return rm(p0[te] + Q[te] @ b - y[te]) - rm(p0[te] - y[te])
def 假(k): S = 打(k)[0]; return [np.mean((S[:, j] * res > 0)[use & (S[:, j] != 0)]) for j in range(len(名))] + [加(S)]
if __name__ == "__main__":
    S, 坏主, 坏客, 宫 = 打(0); print(lg, "场次", use.sum(), "表", len(表)); ks = np.random.default_rng(13).integers(30, 3000, 200)
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(假, ks, chunksize=5)))
    if lg == "nba": L = -g.home_point.to_numpy(float); lm = use & np.isfinite(L) & (y != L)
    for j, n in enumerate(名):
        s = S[:, j]; k = nz & (s != 0); r1 = np.mean((s * res > 0)[use & (s != 0)]); big = k & (abs(s) >= np.quantile(abs(s[k]), .8)); print(f"{n}：判对胜负 {ci((s * y > 0)[k])}，同场原模型 {np.mean((p0 * y > 0)[k]):.1%}；分差最大两成 {ci((s * y > 0)[big])}，扣掉强弱 {r1:.2%}，好过 {np.mean(r1 > z[:, j]):.1%} 的假盘" + (f"；对收盘让分 {ci((s * (y - L) > 0)[lm & (s != 0)])}" if lg == "nba" else ""))
    a = 加(S); print(f"全部方法一起加进原模型：误差变化 {a:+.4f}（负数才是变准），好过 {np.mean(a < z[:, -1]):.0%} 的假盘"); 热 = np.sign(p0); 坏 = np.where(热 > 0, 坏主, 坏客); 赢 = 热 * y > 0; 边 = 热 * res
    print(f"热门队逢空亡、入墓、击刑：赢 {ci(赢[nz & 坏])}，没逢：赢 {ci(赢[nz & ~坏])}；比预期多赢 {边[use & 坏].mean():+.3f} 对 {边[use & ~坏].mean():+.3f}（误差约 ±{1.96 * 边[use].std() * (1 / (use & 坏).sum() + 1 / (use & ~坏).sum()) ** .5:.3f}）")
    if lg != "nba":
        数 = np.array([{1: 1, 2: 2, 3: 3, 4: 3, 6: 1, 7: 2, 8: 5, 9: 2}[p] for p in 环]); 失 = 数[宫]; 真 = np.stack([g.away_g, g.home_g], 1); print(f"断失球数：猜中 {np.mean(失[use] == 真[use]):.1%}，每次都猜 1 猜中 {np.mean(真[use] == 1):.1%}；和真实失球相关 {np.corrcoef(失[use].ravel(), 真[use].ravel())[0, 1]:+.3f}")
