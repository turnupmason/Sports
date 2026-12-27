"""见 协议.md 第九轮。python3 合参.py 奇门|兵法|六壬|梅花|小六壬|太乙|六爻|全合"""
import sys; from pathlib import Path
类 = sys.argv[1]; 只试 = len(sys.argv) > 2; _z = Path(__file__).resolve().parent / "补全.py"; __file__ = str(_z); _s = _z.read_text().split("\nif __name__ ==")[0]; 旧 = "; W5 = np.array([宫行[p] for p in 环]); K ="; assert 旧 in _s
exec(_s.replace(旧, "; P = 坐命(r)" + 旧)); 夹 = _z.parent
支行 = np.array([0, 2, 1, 1, 2, 3, 3, 2, 4, 4, 2, 0]); 干五 = np.array([1, 1, 3, 3, 2, 2, 4, 4, 0, 0]); KK = np.array([[克[i] == j for j in range(5)] for i in range(5)]) * 1.; SS = np.array([[生[i] == j for j in range(5)] for i in range(5)]) * 1.
势 = lambda a, b: np.stack([SS[b, a], KK[a, b], SS[a, b], KK[b, a], (a == b) * 1.], -1)   # a 为主：受生、克彼、生彼、受克、比和
def 令五(w, m): return np.select([w == m, SS[m, w] == 1, SS[w, m] == 1, KK[w, m] == 1], [2., 1., 0., -1.], -2.)   # 旺相休囚死
冲刑合害 = lambda a, b: np.stack([(a - b) % 12 == 6, np.array([3, 10, 5, 0, 4, 8, 6, 1, 2, 9, 7, 11])[a] == b, (a + b) % 12 == 1, (a + b) % 12 == 7], -1) * 1.
# —— 球星：赛前场均得分最高的出场球员
_R = nba.REPO / "nba"; _b = pd.concat([pd.read_parquet(_R / f"player_box/parquet/player_box_{z}.parquet", columns=["game_id", "season", "game_date", "team_id", "athlete_id", "athlete_jersey", "points", "minutes"]) for z in range(2010, 2028)]); _b = _b[_b.minutes.fillna(0).astype(float) > 0].copy(); _b["points"] = _b.points.astype(float); _b = _b.sort_values(["game_date", "game_id"]); _g = _b.groupby(["athlete_id", "season"]).points
_b["n"] = _g.cumcount(); _b["均"] = (_g.cumsum() - _b.points) / _b.n.replace(0, np.nan); 上 = _g.mean().reset_index(); 上["season"] += 1; _b = _b.merge(上.rename(columns={"points": "旧"}), on=["athlete_id", "season"], how="left"); _b["力"] = _b["均"].where(_b.n >= 5, _b["旧"]).fillna(_b["均"]).fillna(0)
_b = _b.sort_values("力").drop_duplicates(["game_id", "team_id"], keep="last"); _c = pd.concat([pd.read_parquet(f, columns=["athlete_id", "date_of_birth", "jersey"]) for f in sorted((_R / "player_core/parquet").glob("*.parquet"))]).drop_duplicates("athlete_id", keep="last"); _b = _b.merge(_c, on="athlete_id", how="left"); _b["号"] = pd.to_numeric(_b.athlete_jersey, errors="coerce").fillna(pd.to_numeric(_b.jersey, errors="coerce")).fillna(0).astype(int)
_d = pd.to_datetime(_b.date_of_birth.str[:10], errors="coerce"); _b["年"] = np.where(_d.dt.month * 100 + _d.dt.day < 204, _d.dt.year - 1, _d.dt.year); _b["年"] = _b["年"].fillna(1990).astype(int); _k = _b.set_index([_b.game_id.astype(int), _b.team_id.astype(int)])
星 = [_k.reindex(pd.MultiIndex.from_arrays([g.game_id, np.asarray(v).astype(int)]))[["athlete_id", "年", "号"]] for v in (hid, aid)]; 缺星 = [v["年"].isna().mean() for v in 星]; 星 = [v.fillna({"athlete_id": 0, "年": 1990, "号": 0}).astype(int).to_numpy() for v in 星]
真生 = pd.DataFrame(np.vstack(星), columns=["i", "y", "n"]).drop_duplicates("i").set_index("i"); 十场 = [np.nan_to_num(g[c + "pts10"].to_numpy(float), nan=105).round().astype(int) for c in ("h_", "a_")]
城 = np.array([C[i][:2] for i in range(1, 31)]); 环序 = np.array([1, 8, 3, 4, 9, 2, 7, 6])
def 角(a, b): a, b = np.radians(a), np.radians(b); d = b[:, 1] - a[:, 1]; return np.degrees(np.arctan2(np.sin(d) * np.cos(b[:, 0]), np.cos(a[:, 0]) * np.sin(b[:, 0]) - np.sin(a[:, 0]) * np.cos(b[:, 0]) * np.cos(d))) % 360
角_ = 角; h_, a_ = np.asarray(hid).astype(int) - 1, np.asarray(aid).astype(int) - 1
def 局面(k):                                                        # k＝0 真；否则打乱球员生日号码和球队坐标
    if k: rng = np.random.default_rng(int(k)); 乱 = 真生.sample(frac=1, random_state=int(k)).set_axis(真生.index); 人 = [乱.loc[v[:, 0]].to_numpy() for v in 星]; 位 = 城[rng.permutation(30)]
    else: 人, 位 = [v[:, 1:] for v in 星], 城
    向 = 角_(位[a_], 位[h_]); 中 = np.array([[39.8, -98.6]]); 全 = [角_(np.repeat(中, len(h_), 0), 位[v]) for v in (h_, a_)]; return 人, [向, (向 + 180) % 360], 全
宫位 = lambda d: ((d + 22.5) // 45).astype(int) % 8; 支位 = lambda d: ((d + 15) // 30).astype(int) % 12
def 坐命(r):
    人, 向, _ = 现; 年干 = [(v[:, 0] - 4) % 10 for v in 人]; 旬 = [(v[:, 0] - 4) % 60 // 10 for v in 人]; 序 = [np.where(a == 0, b, np.array([0, 8, 7, 6, 0, 1, 2, 3, 4, 5])[a]) for a, b in zip(年干, 旬)]; return {"坐向宫": (宫位(向[0]), 宫位(向[1])), "球星年干宫": (TM[r, 序[0]], TM[r, 序[1]])}
def 时(k):
    tt = t + pd.Timedelta(days=int(k)); dt = pd.DatetimeIndex(tt); 局, 阳, 柱, 日 = 键(tt, off); lam = 黄经(dt.to_julian_date().to_numpy() - off / 24); 月支 = (((lam - 315) % 360) // 30 + 2).astype(int) % 12; 将 = (11 - ((lam - 330) % 360) // 30).astype(int) % 12   # 雨水后亥将
    年 = dt.year.to_numpy() - ((lam > 270) & (lam < 315) & (dt.month.to_numpy() < 3)); return dt, 局, 阳, 柱, 日, 月支, 将, 年
_单 = lambda z, x: (z[:, None] == np.arange(x)) * 1.
def 兵法(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 岁 = (年 - 4) % 12; 日支, 时支, 日干 = 日 % 12, 柱 % 12, 日 % 10; 上 = lambda x: (x - 将 + 时支) % 12   # 天盘 x 落在地盘何支
    盘表 = np.array([[f[n] for n in ("符", "天", "地", "生")] + [f["使"]] for f in (_盘位(*x) for x in zip(局, 阳, 柱, np.where(日干 == 0, 日 // 10, 9 + 日干)))]); 季 = (月 - 2) % 12 // 3; 雄 = np.array([2, 5, 8, 11])[季]; 将军 = np.array([0, 3, 6, 9])[((岁 - 2) % 12) // 3]; 游 = np.array([1, 0, 2, 5, 8])[日干 % 5]; 旬 = 柱 // 10; 旬孤 = (10 - 2 * 旬) % 12
    for n, 位 in (("坐向", 现[1]), ("全国方位", 现[2])):
        出 = []
        for d in 位:
            z, p = 支位(d), 宫位(d); 孤 = [z == (v - 1) % 12 for v in (岁, 月, 日支, 时支)] + [(z == 旬孤) | (z == (旬孤 + 1) % 12)]; 虚 = [z == (v + 5) % 12 for v in (岁, 月, 日支, 时支)] + [(z == (旬孤 + 6) % 12) | (z == (旬孤 + 7) % 12)]; 亭 = 上(0)
            出.append(np.column_stack([p == 盘表[:, i] for i in (0, 1, 3, 2, 4)] + 孤 + [-1. * v for v in 虚] + [z == 亭, -1. * np.any([z == 上(v) for v in (2, 6, 10)], 0), z == 游, -1. * (z == (游 + 6) % 12), z == 雄, -1. * (z == (雄 + 6) % 12), z == 岁, -1. * (z == (岁 + 6) % 12), z == 月, -1. * (z == (月 + 6) % 12), z == 将军, z == 上(3), -1. * _五将(z, 日支), z == np.array([6, 4, 2, 0, 10, 8])[旬], z == np.array([4, 2, 0, 10, 8, 6])[旬], z == 上(4)]) * 1.)
        w = [支行[支位(d)] for d in 位]; yield n, np.column_stack([出[0] - 出[1], KK[w[0], w[1]] - KK[w[1], w[0]], 令五(w[0], 支行[月]) - 令五(w[1], 支行[月])])
_五将 = lambda z, d: (z - 2) % 12 // 3 == (d % 4 + 2) % 4   # 寅午戌日东、亥卯未南、申子辰西、巳酉丑北
_位存 = {}
def _盘位(局, 阳, 柱, 干码):
    k = (int(局), bool(阳), int(柱))
    if k not in _位存: f = 排(*k, "乙"); q = {f[f"{p}神"]: i for i, p in enumerate(环)}; m = {f[f"{p}门"]: i for i, p in enumerate(环)}; 遁 = 仪[k[2] // 10]; 原 = next((p for p in 环 if f[f"{p}地"] == 遁), 2); _位存[k] = {"符": q["符"], "天": q["天"], "地": q["地"], "生": m["生"], "使": m[本门[原]]}
    return _位存[k]
寄 = [2, 4, 5, 7, 5, 7, 8, 10, 11, 1]; 刑表 = [3, 10, 5, 0, 4, 8, 6, 1, 2, 9, 7, 11]; 贵 = [(1, 7), (0, 8), (11, 9), (11, 9), (1, 7), (0, 8), (1, 7), (6, 2), (5, 3), (5, 3)]; 五克 = lambda a, b: 克[支行[a]] == 支行[b]
支寄 = {2: [0], 4: [1], 5: [2, 4], 7: [3, 5], 8: [6], 10: [7], 11: [8], 1: [9]}
def 涉(z, 下, 贼):
    n, w = 0, 支行[z]
    while 下 != z: 遇 = [支行[下]] + [干五[c] for c in 支寄.get(下, [])]; n += sum(克[e] == w if 贼 else 克[w] == e for e in 遇); 下 = (下 + 1) % 12
    return n
def 课(干_, 支_, 差):                                                # 差＝月将−占时；返回四课上神和三传
    上 = lambda x: (x + 差) % 12; g5 = 干五[干_]; 刚 = 干_ % 2 == 0; a = 上(寄[干_]); b = 上(a); c = 上(支_); d = 上(c); 课四 = [(a, None), (b, a), (c, 支_), (d, c)]; 上克 = lambda i: 克[支行[课四[i][0]]] == (g5 if i == 0 else 支行[课四[i][1]]); 下克 = lambda i: 克[g5 if i == 0 else 支行[课四[i][1]]] == 支行[课四[i][0]]
    下位 = lambda i: 寄[干_] if i == 0 else 课四[i][1]
    def 选(候):
        候 = list(dict((课四[i][0], i) for i in reversed(候)).items()); 候 = [(z, i) for z, i in 候]
        if len(候) > 1: 比 = [x for x in 候 if (x[0] % 2 == 0) == 刚]; 候 = 比 or 候
        if len(候) > 1: 深 = [涉(z, 下位(i), bool(贼)) for z, i in 候]; 候 = [x for x, n in zip(候, 深) if n == max(深)]   # 涉害：从所临地盘走回本家，数路上的克
        if len(候) > 1: 候 = [x for x in 候 if 下位(x[1]) % 3 == 2] or [x for x in 候 if 下位(x[1]) % 3 == 0] or 候
        return (sorted(候, key=lambda x: x[1]) if 刚 else sorted(候, key=lambda x: (x[1] < 2, x[1])))[0][0]
    贼 = [i for i in range(4) if 下克(i)]; 克上 = [i for i in range(4) if 上克(i)]; 有 = 贼 or 克上
    if 差 % 12 == 0:
        初 = 选(有) if 有 else a if 刚 else c; 中 = 刑表[初] if 刑表[初] != 初 else (c if 初 == a else a); 末 = 刑表[中] if 刑表[中] != 中 and 刑表[中] != 初 else (中 + 6) % 12; return (a, b, c, d), (初, 中, 末)
    if 有: 初 = 选(有); return (a, b, c, d), (初, 上(初), 上(上(初)))
    if 差 % 12 == 6: return (a, b, c, d), ({0: 2, 1: 11, 2: 8, 3: 5}[支_ % 4], c, a)
    异 = len({(寄[干_], a), (a, b), (支_, c), (c, d)})
    if 寄[干_] == 支_: 初 = (a + 2) % 12 if 刚 else (d - 2) % 12; return (a, b, c, d), (初, a, a)
    遥 = [i for i in (1, 2, 3) if 克[支行[课四[i][0]]] == g5] or [i for i in (1, 2, 3) if 克[g5] == 支行[课四[i][0]]]
    if 遥: 初 = 选(遥); return (a, b, c, d), (初, 上(初), 上(上(初)))
    if 异 < 4: 初 = 上(寄[(干_ + 5) % 10]) if 刚 else (支_ + 4) % 12; return (a, b, c, d), (初, a, a)
    return (a, b, c, d), ((上(9), c, a) if 刚 else ((9 - 差) % 12, a, c))
assert 课(0, 0, 0)[1] == (2, 5, 8) and 课(0, 0, 6)[1] == (2, 8, 2) and 课(0, 0, 11)[1] == (0, 11, 10)   # 甲子日伏吟寅巳申、返吟寅申寅、第二局子亥戌
神吉 = np.array([1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1])               # 贵蛇朱六勾青空白常玄阴后（兵占以天后为不战自败）
_课存 = {}
def 六壬(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 干_, 支_, 时支 = 日 % 10, 日 % 12, 柱 % 12; 差 = (将 - 时支) % 12
    for x in set(zip(干_.tolist(), 支_.tolist(), 差.tolist())) - _课存.keys(): _课存[x] = 课(*x)
    v = [_课存[x] for x in zip(干_.tolist(), 支_.tolist(), 差.tolist())]; 四 = np.array([x[0] for x in v]); 传 = np.array([x[1] for x in v]); 月五 = 支行[月]; 昼 = (时支 >= 3) & (时支 <= 8); 贵神 = np.array(贵)[干_, np.where(昼, 0, 1)]; 贵地 = (贵神 - 差) % 12; 顺 = np.where((贵地 >= 11) | (贵地 <= 4), 1, -1); 将神 = lambda x: ((x - 贵神) * 顺) % 12   # x 为天盘支
    干上, 支上 = 四[:, 0], 四[:, 2]; g5 = 干五[干_]; 空0 = (10 - 日 // 10 * 2) % 12; 空 = lambda x: (x == 空0) | (x == (空0 + 1) % 12); 令 = lambda x: 令五(支行[x], 月五); 季 = (月 - 2) % 12 // 3; 雄 = np.array([2, 5, 8, 11])[季]; 勾 = (贵神 + 4 * 顺) % 12; 玄 = (贵神 + 9 * 顺) % 12; 罡 = (4 - 差) % 12; 冲_ = lambda a, b: (a - b) % 12 == 6
    全 = np.column_stack([势(支行[支上], 支行[干上]), 势(支行[支_], g5), KK[支行[支上], 支行[支_]] * -1 + SS[支行[支上], 支行[支_]] + KK[支行[干上], g5] - SS[支行[干上], g5], 令(支上) - 令(干上), (支上 == 雄) * 1. - (干上 == 雄), (干上 == (雄 + 6) % 12) * 1. - (支上 == (雄 + 6) % 12), 神吉[将神(支上)] - 神吉[将神(干上)], 空(干上) * 1. - 空(支上), KK[支行[勾], 支行[玄]] - KK[支行[玄], 支行[勾]], 令(勾) - 令(玄), KK[支行[(勾 - 差) % 12], 支行[勾]] * -1, 罡 % 3 == 2, 罡 % 3 == 0, 罡 % 3 == 1, KK[支行[传[:, 2]], 支行[传[:, 0]]] - KK[支行[传[:, 0]], 支行[传[:, 2]]]] + [SS[支行[传[:, i]], 支行[支_]] - SS[支行[传[:, i]], g5] - KK[支行[传[:, i]], 支行[支_]] + KK[支行[传[:, i]], g5] for i in range(3)] + [差 == 0, 差 == 6, 柱 % 10 >= 5]) * 1.
    def 人(v):
        命 = (v[:, 0] - 4) % 12; 行 = (2 + dt.year.to_numpy() - v[:, 0]) % 12; 出 = []
        for x in (命, 行): u = (x + 差) % 12; w = 将神(u); 出 += [势(支行[x], 支行[u]), 势(支行[u], g5)[:, :4], 势(支行[u], 支行[支_])[:, :4], 令(u)[:, None], 令(x)[:, None], 神吉[w][:, None], _单(w, 12), (空(u) * 1.)[:, None], 冲刑合害(x, u), 冲刑合害(u, 支_), np.column_stack([传[:, i] == u for i in range(3)]) * 1., KK[支行[u], 支行[勾]][:, None], KK[支行[x], 支行[(勾 - 差) % 12]][:, None], ((u == 雄) * 1. - (u == (雄 + 6) % 12))[:, None], 冲刑合害(x, 支位_太岁(年))]
        return np.hstack(出)
    差人 = 人(现[0][0]) - 人(现[0][1]); yield "全课", 全; yield "球星年命", 差人; yield "合看", np.hstack([全, 差人])
支位_太岁 = lambda 年: (年 - 4) % 12
卦爻 = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0]]); 卦五 = np.array([4, 4, 3, 1, 1, 0, 2, 2]); 查卦 = {tuple(v): i for i, v in enumerate(卦爻)}   # 乾兑离震巽坎艮坤，自下而上
查 = np.array([[[查卦[(a, b, c)] for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]); 宫卦 = np.array([5, 6, 3, 4, 2, 7, 1, 0])   # 坎艮震巽离坤兑乾 → 先天序
def 梅花(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 月五 = 支行[月]; 支数 = 柱 % 12 + 1; 人, 向, _ = 现
    for n, 主数, 客数 in (("坐向", 宫卦[宫位(向[0])] + 1, 宫卦[宫位(向[1])] + 1), ("球星号码", 人[0][:, 1], 人[1][:, 1]), ("近十场得分", 十场[0], 十场[1])):
        内, 外 = (主数 - 1) % 8, (客数 - 1) % 8; 动 = (主数 + 客数 + 支数 - 1) % 6; 爻 = np.hstack([卦爻[内], 卦爻[外]]); 互下, 互上 = 查[tuple(爻[:, 1:4].T)], 查[tuple(爻[:, 2:5].T)]; 变 = 爻.copy(); 变[np.arange(len(动)), 动] ^= 1; 变内, 变外 = 查[tuple(变[:, :3].T)], 查[tuple(变[:, 3:].T)]; 五 = 卦五; a, b = 五[内], 五[外]; 边 = np.where(动 >= 3, 1, -1)[:, None]; 体, 用 = np.where(动 >= 3, a, b), np.where(动 >= 3, b, a); 变用 = np.where(动 >= 3, 五[变外], 五[变内])
        利 = lambda x, y: SS[x, y] - KK[x, y]    # x 对 y：生为好、克为坏
        yield n, np.column_stack([势(a, b), 令五(a, 月五) - 令五(b, 月五), 利(五[互下], a) - 利(五[互下], b), 利(五[互上], a) - 利(五[互上], b), 势(五[变内], 五[变外]), 边, 势(体, 用) * 边, 势(体, 五[互下]) * 边, 势(体, 五[互上]) * 边, 势(体, 变用) * 边, 令五(体, 月五)[:, None] * 边, 令五(用, 月五)[:, None] * 边, 爻[:, :3].sum(1) - 爻[:, 3:].sum(1), 变[:, :3].sum(1) - 变[:, 3:].sum(1), _单(动, 6), _单(内, 8), _单(外, 8)]) * 1.
_农 = pd.read_csv(夹 / "农历.csv", parse_dates=["d"]).set_index("d"); assert tuple(_农.loc["2025-01-29"]) == (1, 1)
def 小六壬(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); v = _农.loc[(dt + pd.Timedelta(hours=1)).normalize()].to_numpy(); 起 = (v[:, 0] - 1 + v[:, 1] - 1 + 柱 % 12) % 6; 吉 = np.array([1, -1, 1, -1, 1, -1]); 五 = np.array([1, 2, 3, 4, 0, 2])   # 大安木 留连土 速喜火 赤口金 小吉水 空亡土
    for n, (a, b) in (("球星号码", (现[0][0][:, 1], 现[0][1][:, 1])), ("近十场得分", 十场)):
        A, B = (起 + a - 1) % 6, (起 + b - 1) % 6; yield n, np.column_stack([_单(A, 6) - _单(B, 6), 吉[A] - 吉[B], 势(五[A], 五[B]), 令五(五[A], 支行[月]) - 令五(五[B], 支行[月]), _单(起, 6), 势(五[A], 五[起]) - 势(五[B], 五[起])]) * 1.
exec((夹 / "太乙六爻.py").read_text()); exec((夹 / "其余.py").read_text())
奇门取 = 取; 新法 = {"金口": 金口, "演禽": 演禽, "易辞": 易辞, "飞星": 飞星, "八字": 八字}; 名集 = {"金口": ["坐向", "球星号码"], "演禽": ["日禽主时禽客", "翻禽主到将客"], "易辞": ["周易坐向", "周易号码", "易林号码", "易林得分"], "飞星": ["坐向", "全国方位"], "八字": ["球星三柱"], "太乙": ["时计"], "六爻": ["坐向", "球星号码", "近十场得分", "年月日时"], "奇门": ["坐向宫", "球星年干宫"], "兵法": ["坐向", "全国方位"], "六壬": ["全课", "球星年命", "合看"], "梅花": ["坐向", "球星号码", "近十场得分"], "小六壬": ["球星号码", "近十场得分"], "全合": ["全合"]}; 名 = 名集[类]
def 奇门(k):
    global 名; 旧名, 名 = 名, 名集["奇门"]; 出 = list(奇门取(k)); 名 = 旧名; yield from 出
def 取(k):
    global 现; 现 = 局面(k); 法 = {"奇门": 奇门, "兵法": 兵法, "六壬": 六壬, "梅花": 梅花, "小六壬": 小六壬, "太乙": 太乙, "六爻": 六爻} | 新法
    if 类 == "全合": yield "全合", np.hstack([v for f in (奇门, 兵法, 六壬, 梅花, 小六壬) for n, v in f(k) if not (f is 六壬 and n != "合看")]).astype(np.float32)
    else: yield from ((n, v.astype(np.float32)) for n, v in 法[类](k))
现 = 局面(0)
def 假(k): return 全程(k)[:2]
if __name__ == "__main__":
    import time; T = time.time(); 项 = [(n, v.shape[1], int((v.std(0) == 0).sum()), bool(np.isfinite(v).all())) for n, v in 取(0)]; print("【" + 类 + "】取法、项数、恒定项、无缺值", 项, "找不到球星的比例", [round(v, 4) for v in 缺星])
    if 只试: sys.exit(print("试跑", round(time.time() - T, 1)))
    项一 = next(取(0))[1]; d, c, best, q, w = 全程(0, True); print(f"选中 {best[1][0]}，收缩 {best[1][2]}；挑选段 {best[0]:+.4f}；考试段误差变化 {d:+.4f}，相关 {c:+.4f}"); L = -g.home_point.to_numpy(float); e = p0 + q - L
    for 段, m in (("2021–2026", te), ("2027", 新)): j = m & np.isfinite(L) & (y != L) & (q != 0); 大 = j & (abs(q) >= np.quantile(abs(q[j]), .8)); print(f"  {段}：判对胜负 信息 {ci((p0 * y > 0)[m])}，加上 {ci(((p0 + q) * y > 0)[m])}；对让分 只听它 {ci((q * (y - L) > 0)[j])}，最有把握两成 {ci((q * (y - L) > 0)[大])}")
    if 类 == "太乙":
        for n, i in (("书上利主利客", 0), ("主算客算比多少", 1)):
            s = 项一[:, i]
            for 段, m in (("2012–2020", tr), ("2021–2026", te), ("2027", 新)): j = m & (s != 0) & (y != 0); l = j & np.isfinite(L) & (y != L); print(f"  固定断法 {n} {段}：判对胜负 {ci((s * y > 0)[j])}；扣掉强弱后方向对 {ci((s * res > 0)[j])}" + (f"；对让分 {ci((s * (y - L) > 0)[l])}" if l.any() else ""))
            假分 = [np.mean((v * res > 0)[(tr | te) & (v != 0)]) for v in (next(太乙(int(q)))[1][:, i] for q in np.random.default_rng(22).integers(30, 3000, 200))]; m = (tr | te) & (s != 0); 真分 = np.mean((s * res > 0)[m]); print(f"    全段扣掉强弱 {真分:.2%}，好过 {np.mean(真分 > np.array(假分)):.1%} 的错日子盘")
    if 类 in 新法:
        错盘 = []
        for q_ in np.random.default_rng(22).integers(30, 3000, 200): 现 = 局面(int(q_)); 错盘.append([v[:, 0] for _, v in 新法[类](int(q_))])
        现 = 局面(0)
        for i, (n, v) in enumerate(取(0)):
            s = v[:, 0]; 准 = lambda s, m: np.mean((s * res > 0)[m & (s != 0)]); 全段 = tr | te; 假分 = np.array([准(w[i], 全段) for w in 错盘])
            print(f"  固定断法 {n}：" + "；".join(f"{段} 判对胜负 {ci((s * y > 0)[m & (s != 0)])}、扣掉强弱 {ci((s * res > 0)[m & (s != 0)])}" + (f"、对让分 {ci((s * (y - L) > 0)[l])}" if (l := m & (s != 0) & np.isfinite(L) & (y != L)).any() else "") for 段, m in (("2012–2020", tr), ("2021–2026", te), ("2027", 新))) + f"；扣掉强弱全段 {准(s, 全段):.2%}，好过 {np.mean(准(s, 全段) > 假分):.1%} 的错盘")
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(假, np.random.default_rng(21).integers(30, 3000, 100))))
    print(f"  100 个假的误差变化中位 {np.median(z[:, 0]):+.4f}；真的好过 {np.mean(d < z[:, 0]):.0%}（误差）、{np.mean(c > z[:, 1]):.0%}（相关），用时 {time.time() - T:.0f} 秒")
