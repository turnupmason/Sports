"""见 协议.md 第六轮。python3 补全.py"""
import sys; from pathlib import Path
sys.argv = ["x", "nba"]; _q = Path(__file__).resolve().parent / "学分.py"; __file__ = str(_q); exec(_q.read_text().split('def 取(k):')[0]); 尾 = _q.read_text().split("def 解(X_")[1]
补名 = "得使 玉女守门 升殿 禄位 欢怡 五假 悖格 岁格 月格 日格 时格 奇仪合 门宫和义".split(); 补正 = [1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1]
def 补盘(局, 阳, 时, 日干):
    f = 排(局, 阳, 时, 日干); 遁 = 仪[时 // 10]; 时字 = 遁 if 时 % 10 == 0 else 干[时 % 10]; G = {p: [f[f"{p}{c}"] for c in "天地门星神"] for p in 环}; 原 = next((p for p in 环 if G[p][1] == 遁), 2); 使门 = 本门[原]; R = []
    for p in 环:
        g, d, n, x, s = G[p]; w, e = 宫行[p], 门行[n]; 吉, 奇 = n in "开休生", g in "乙丙丁"
        R.append([(n == 使门) and g + d in ("乙己", "乙辛", "丙戊", "丙庚", "丁壬", "丁癸"), n == 使门 and d == "丁", (g, p) in (("乙", 3), ("丙", 9), ("丁", 7)), (g, p) in (("乙", 3), ("丙", 4), ("丁", 9)) and 吉, 奇 and p == 原, (n == "景" and 奇 and s == "天") or (n == "杜" and g in "丁己癸" and s in "地阴合") or (n == "惊" and g == "壬" and s == "天") or (n in "伤死" and g in "丁己癸" and s in "地合"), (g == "丙" and p == 原) or (s == "符" and d == "丙"), 0, 0, g == "庚" and d == 日干, g == "庚" and d == 时字, 吉 and g + d in ("乙庚", "庚乙", "丙辛", "辛丙", "丁壬", "壬丁", "戊癸", "癸戊"), 吉 and (生[w] == e or 生[e] == w)])
    天显 = 时 % 10 == 0; 伏 = 天显 is False and f["伏反"] == "伏"; return R, [伏, f["伏反"] == "反", f["门伏反"] == "伏" and not 天显, f["门伏反"] == "反"], [G[p][0] == "庚" for p in 环], [干.index(G[p][1]) for p in 环], [[G[p][3] == "芮", G[p][2] == "伤", G[p][2] == "死", G[p][2] == "景", G[p][2] == "生", G[p][2] == "开", G[p][2] == "休", G[p][2] == "杜", G[p][4] == "符", G[p][4] == "天", G[p][4] == "武", G[p][2] == "惊"] for p in 环]
补存 = {}; 键列 = [next(iter(号))] * len(表)
for k, j in 号.items(): 键列[j] = k
for 局, 阳, 时, z, m in 键列: 补存.setdefault((局, 阳, 时, z), None)
for k in 补存: 补存[k] = 补盘(*k)
BR, BB, BG, BD, BS = (np.array([补存[k[:4]][i] for k in 键列], dtype=np.float32 if i != 3 else int) for i in range(5))
def 标(c): h, a = g["h_" + c].to_numpy(float), g["a_" + c].to_numpy(float); a0 = np.concatenate([h[tr], a[tr]]); return np.nan_to_num((h - a0.mean()) / a0.std()), np.nan_to_num((a - a0.mean()) / a0.std())
伤 = g["差:缺阵得分"].to_numpy(float), g["和:缺阵得分"].to_numpy(float); 伤 = [(伤[1] + 伤[0]) / 2, (伤[1] - 伤[0]) / 2]; 均, 散 = np.nanmean(np.r_[伤[0][tr], 伤[1][tr]]), np.nanstd(np.r_[伤[0][tr], 伤[1][tr]]); 伤 = [np.nan_to_num((v - 均) / 散) for v in 伤]
信 = [(伤, 0, -1), (伤, 1, -1), (伤, 2, -1), (标("fg3r"), 3, 1), (标("off"), 4, 1), (标("off"), 5, 1), (标("def"), 6, -1), (标("def"), 7, -1), (标("starters_pm"), 8, 1), (标("starters_pm"), 9, 1), (标("tov"), 10, -1), (标("tov"), 11, -1)]   # def＝失分效率，越低越好
信名 = "缺阵×天芮 缺阵×伤门 缺阵×死门 三分×景门 进攻×生门 进攻×开门 防守×休门 防守×杜门 首发×值符 首发×九天 失误×玄武 失误×惊门".split(); 累 = 标("b2b"); 哨 = np.nan_to_num(g["场:裁判主场倾向"].to_numpy(float)); 哨 = (哨 - 哨[tr].mean()) / 哨[tr].std()
新名 = 项名 + 盘名 + 补名 + "伏吟爆冷 反吟爆冷 门伏吟爆冷 门反吟爆冷 五不遇爆冷".split() + 信名 + ["背靠背×休囚", "裁判×值使值符"]; 热 = np.sign(p0)
def 取(k):
    tt = t + pd.Timedelta(days=int(k)); 局, 阳, 时, 日 = 键(tt, off); lam = (黄经(pd.DatetimeIndex(tt).to_julian_date().to_numpy() - off / 24)); q = (((lam - 270) % 360) // 15).astype(int); m = np.array(月行)[(q + 1) // 2 % 12]
    r = np.array([号[(int(a), bool(b), int(c), 仪[d // 10] if d % 10 == 0 else 干[d % 10], int(e))] for a, b, c, d, e in zip(局, 阳, 时, 日, m)]); L = TL[r]; 同 = L[:, 3] == L[:, 1]; i = np.arange(len(r))
    dt = pd.DatetimeIndex(tt); 年 = dt.year.to_numpy() - ((lam > 270) & (lam < 315) & (dt.month.to_numpy() < 3)); 年干 = (年 - 4) % 10; 月序 = (((lam - 315) % 360) // 30).astype(int); 月干 = (年干 % 5 * 2 + 2 + 月序) % 10; 岁, 月 = (BG[r] * (BD[r] == v[:, None]) for v in (年干, 月干)); 不遇 = ((时 % 10 - 日 % 10) % 10 == 6)
    P = {"A": (L[:, 0], L[:, 1]), "B": (L[:, 2], L[:, 3]), "C": (L[:, 4], L[:, 5]), "D": (L[:, 4], L[:, 6]), "E": (np.where(同, L[:, 4], L[:, 3]), np.where(同, L[:, 6], L[:, 1])), "F": (fh, fa), "G": (TM[r, mh], TM[r, ma_])}; W5 = np.array([宫行[p] for p in 环]); K = np.array([克[j] for j in range(5)]); S5 = np.array([生[j] for j in range(5)])
    冷 = -np.column_stack([BB[r], 不遇]) * 热[:, None]
    for n in 名:
        h, c = P[n]; w = TW[r, h] - TW[r, c]; H5, C5 = W5[h], W5[c]; ke = (K[H5] == C5) * 1. - (K[C5] == H5); 补 = BR[r, h] - BR[r, c]; 补[:, 7] = 岁[i, h] - 岁[i, c]; 补[:, 8] = 月[i, h] - 月[i, c]
        落 = np.column_stack([v[0] * BS[r, h, j] * s - v[1] * BS[r, c, j] * s for v, j, s in 信] + [-(累[0] * (TW[r, h] < 0) - 累[1] * (TW[r, c] < 0)), 哨 * (TS[r, h, 26] - TS[r, c, 26] + TS[r, h, 27] - TS[r, c, 27])])
        盘项 = TB[r].copy(); 盘项[:, 1] = np.array([克[干行[干[a % 10]]] == 干行[干[b % 10]] for a, b in zip(时, 日)]); yield n, np.column_stack([np.column_stack([TS[r, h] - TS[r, c], 盘项, ke, (S5[C5] == H5) * 1. - (S5[H5] == C5), np.where(ke * w > 0, ke, 0)]) * 符号, 补 * 补正, 冷, 落]).astype(np.float32)
assert 项名[26:28] == ["值使助", "值符助"]
exec(("def 解(X_" + 尾).split('if __name__ == "__main__":')[0]); 主 = 尾.split('if __name__ == "__main__":')[1].replace("全名 = 项名 + 盘名", "全名 = 新名").replace("len(符号)", "len(新名)").replace("default_rng(15)", "default_rng(16)")
if __name__ == "__main__": exec("if 1:" + 主)
