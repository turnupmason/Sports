# 第十一轮：金口诀、演禽、易辞、飞星、八字。由 合参.py 载入，规则见 协议.md。每种取法第 0 列是固定断法（正＝主胜）。
import re
sgn = np.sign
# —— 金口诀
_贵起 = {0: (1, 7), 4: (1, 7), 6: (1, 7), 1: (0, 8), 5: (0, 8), 2: (11, 9), 3: (11, 9), 8: (5, 3), 9: (5, 3), 7: (6, 2)}
_昼顺 = {0: (1, -1), 4: (1, -1), 6: (1, -1), 1: (1, -1), 5: (1, -1), 2: (1, -1), 3: (1, -1), 8: (-1, 1), 9: (-1, 1), 7: (-1, 1)}
_神支 = np.array([1, 5, 6, 3, 4, 2, 10, 8, 7, 11, 9, 0])                 # 贵蛇朱六勾青空白常玄阴后
def 金口课(地, 将, 时支, 日干, 昼):
    将支 = (地 - 时支 + 将) % 12; i = np.where(昼, 0, 1); 起 = np.array([_贵起[c] for c in range(10)])[日干, i]; 向 = np.array([_昼顺[c] for c in range(10)])[日干, i]
    神 = ((地 - 起) * 向) % 12; 神支 = _神支[神]; 干 = (日干 % 5 * 2 + 地) % 10; 阳 = np.stack([干 % 2 == 0, 神支 % 2 == 0, 将支 % 2 == 0, 地 % 2 == 0], 1); 行 = np.stack([干五[干], 支行[神支], 支行[将支], 支行[地]], 1); n = 阳.sum(1)
    位 = np.select([n == 1, n == 3, n == 2, n == 0], [阳.argmax(1), (~阳).argmax(1), 2, 2], 1); return 干, 神, 将支, 位, 行
_k = 金口课(*[np.array([v]) for v in (6, 10, 7, 4, True)]); assert [int(v[0]) for v in _k[:4]] == [4, 5, 9, 2]   # 1994-03-13 未时午地：戊、青龙、酉，用酉
def 金口(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 时支, 日干 = 柱 % 12, 日 % 10; 昼 = (时支 >= 3) & (时支 <= 8); 月五 = 支行[月]; 人, 向, _ = 现; 吉 = np.array([1, -1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1])
    for n, 地 in (("坐向", [支位(d) for d in 向]), ("球星号码", [v[:, 1] % 12 for v in 人])):
        出 = []
        for d in 地:
            干, 神, 支, 位, 行 = 金口课(d, 将, 时支, 日干, 昼); 用 = 行[np.arange(len(位)), 位]; 旺 = 令五(用, 月五); 主客 = KK[行[:, 1], 行[:, 0]] - KK[行[:, 0], 行[:, 1]]
            出.append(np.column_stack([旺, 主客, 势(行[:, 1], 行[:, 0]), 势(行[:, 2], 行[:, 3]), 势(行[:, 0], 行[:, 3]), KK[行[:, 1], 行[:, 2]], KK[行[:, 2], 行[:, 1]], 吉[神], _单(神, 12), _单(位, 4), 令五(行[:, 1], 月五), 令五(行[:, 0], 月五), 势(用, 干五[日干]), 势(用, 支行[日 % 12])]) * 1.)
        a, b = 出; x = a - b; 定 = np.where(x[:, 0] != 0, sgn(x[:, 0]), sgn(x[:, 1])); yield n, np.column_stack([定, x, a[:, 1], b[:, 1]])
# —— 演禽：0 角 1 亢 … 27 轸
_宿 = "角亢氐房心尾箕斗牛女虚危室壁奎娄胃昴毕觜参井鬼柳星张翼轸"; _宿行 = np.array([0, 3, 2, 1, 4, 1, 4] * 4)   # 木金土日月火水；日属火、月属水
_子序 = np.array([_宿.index(c) for c in "虚鬼箕毕氐奎翼"]); _元 = {_宿.index(c): i for i, c in enumerate("虚奎毕鬼翼氐箕")}
_吃 = np.zeros((28, 28))
for r in ("角 危牛", "亢 危牛", "翼 虚女昴胃", "奎 鬼房室柳张壁觜参娄", "尾 牛房娄室柳壁张鬼心星觜参", "箕 牛房娄室柳壁张鬼心星觜参", "娄 参觜室虚柳张鬼壁", "井 亢尾奎角箕室", "壁 轸", "室 轸", "昴 轸", "胃 轸", "毕 壁室翼牛危胃昴女房虚"):
    a, b = r.split(); _吃[_宿.index(a), [_宿.index(c) for c in b]] = 1
_等 = np.zeros(28); _等[[_宿.index(c) for c in "尾箕奎角亢毕"]] = 1; _等[_宿.index("井")] = 2
_宫 = np.array([{**dict.fromkeys("角亢", 4), **dict.fromkeys("氐房心", 3), **dict.fromkeys("尾箕", 2), **dict.fromkeys("斗牛", 1), **dict.fromkeys("女虚危", 0), **dict.fromkeys("室壁", 11), **dict.fromkeys("奎娄", 10), **dict.fromkeys("胃昴毕", 9), **dict.fromkeys("觜参", 8), **dict.fromkeys("井鬼", 7), **dict.fromkeys("柳星张", 6), **dict.fromkeys("翼轸", 5)}[c] for c in _宿])
_宿表 = np.full((7, 12), -1)
for i in range(420): _宿表[(6 + i) % 7, i % 12] = (10 + i) % 28                       # 一元甲子、周日、虚起，逐日一宿
assert (_宿表 >= 0).all() and _宿表[6, 0] == 10 and _宿表[3, 0] == _宿.index("奎")     # 二元甲子是奎，星期四
def 时宿(日宿_, 甲子宿, 时支): 元 = np.array([_元.get(i, -1) for i in range(28)])[甲子宿]; 曜 = np.array([4, 5, 6, 0, 1, 2, 3])[日宿_ % 7]; return (_子序[(曜 + 元) % 7] + 时支) % 28
assert _宿[时宿(np.array([10]), np.array([10]), np.array([2]))[0]] == "室" and _宿[时宿(np.array([11]), np.array([10]), np.array([0]))[0]] == "鬼" and _宿[时宿(np.array([10]), np.array([_宿.index("箕")]), np.array([0]))[0]] == "翼"
def 演禽(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 周 = (dt + pd.Timedelta(hours=1)).dayofweek.to_numpy(); 支 = 日 % 12; 时支 = 柱 % 12
    日_ = _宿表[周, 支]; 甲 = (日_ - 日 % 60) % 28; assert np.isin(甲, list(_元)).all(); 时_ = 时宿(日_, 甲, 时支); 气 = (甲 + 日 % 60 // 15 * 15) % 28; 月五 = 支行[月]
    到 = (时_ - (_宫[时_] - _宫[气]) % 12) % 28; 翻 = (日_ - (_宫[日_] - _宫[时_]) % 12) % 28
    for n, a, b in (("日禽主时禽客", 日_, 时_), ("翻禽主到将客", 翻, 到)):
        吃 = _吃[a, b] - _吃[b, a]; 等 = _等[a] - _等[b]; 旺 = 令五(_宿行[a], 月五) - 令五(_宿行[b], 月五); 定 = np.select([吃 != 0, 等 != 0], [吃, 等], 旺); yield n, np.column_stack([sgn(定), 吃, 等, 旺, 势(_宿行[a], _宿行[b]), _等[a], _等[b], a == b, _单(a, 28), _单(b, 28)]) * 1.
# —— 易辞：周易爻辞、焦氏易林
_周 = pd.read_csv(夹 / "周易.csv", dtype={"位": str})
def _易分(s): return len(re.findall("元吉|大吉", s)) * 2 + len(re.findall("(?<![元大不])吉|无不利|(?<!不)利(?!贞)|无咎|亨|悔亡|有孚|有喜|有庆|无悔", s)) - 2 * s.count("凶") - len(re.findall("厉|吝|(?<!无)悔(?!亡)|(?<!无)咎|无攸利|不利|灾|眚|勿用", s))
_周分 = np.zeros((2, 2, 2, 2, 2, 2, 7)); _周辞 = {}
for r in _周.itertuples(): _周分[tuple(map(int, r.位)) + (r.爻,)] = _易分(r.辞); _周辞[r.位, r.爻] = r.辞
_好 = "吉福喜庆慶乐樂安利昌盛富贵貴成得宁寧康寿壽荣榮祐佑助保宜光明和欢歡嘉豐丰胜勝显顯获獲美善强強升"; _坏 = "凶祸禍忧憂丧喪亡死败敗伤傷病疾哭泣悲哀灾災殃害恐惧懼危困穷窮贫貧饥飢寒失破折绝絕恶惡怨仇盗盜贼賊乱亂苦孤愁悔罪墮堕覆"
_林 = pd.read_csv(夹 / "易林.csv", dtype=str) if (夹 / "易林.csv").exists() else pd.DataFrame(columns=["本", "之", "辞"]); _林分 = np.zeros((64, 64))
def _林算(s): s = re.sub("[无無不勿莫][" + _好 + _坏 + "]", lambda m: "吉" if m[0][1] in _坏 else "凶", s); return sum(c in _好 for c in s) - sum(c in _坏 for c in s)
_号 = lambda 位: int(位, 2)
for r in _林.itertuples(): _林分[_号(r.本), _号(r.之)] = _林算(r.辞)
_林分 = np.clip(_林分, -4, 4); _幂 = np.array([32, 16, 8, 4, 2, 1])
def 易辞(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 支数 = 柱 % 12 + 1; 人, 向, _ = 现; 坐 = [宫卦[宫位(d)] + 1 for d in 向]; 号 = [v[:, 1] for v in 人]
    农 = _农.loc[(dt + pd.Timedelta(hours=1)).normalize()].to_numpy(); s = (年 - 4) % 12 + 1 + 农[:, 0] + 农[:, 1]; 时卦 = np.hstack([卦爻[(s + 支数 - 1) % 8], 卦爻[(s - 1) % 8]]) @ _幂   # 上卦年月日，下卦加时
    for n, (a, b) in (("周易坐向", 坐), ("周易号码", 号)):
        内, 外 = (a - 1) % 8, (b - 1) % 8; 动 = (a + b + 支数 - 1) % 6; 爻 = np.hstack([卦爻[内], 卦爻[外]]); 变 = 爻.copy(); 变[np.arange(len(动)), 动] ^= 1; 边 = np.where(动 < 3, 1, -1); 分 = _周分[tuple(爻.T) + (动 + 1,)]; 卦分, 变分 = _周分[tuple(爻.T) + (0,)], _周分[tuple(变.T) + (0,)]
        yield n, np.column_stack([sgn(分) * 边, 分 * 边, 分, 卦分, 变分, 卦分 * 边, 变分 * 边, 边]) * 1.
    for n, (a, b) in (("易林号码", 号), ("易林得分", 十场)):
        v = _林分[np.hstack([卦爻[(a - 1) % 8], 卦爻[(b - 1) % 8]]) @ _幂, 时卦]; yield n, np.column_stack([sgn(v), v, v >= 2, v <= -2, abs(v)]) * 1.
# —— 玄空飞星（年月日时）
_至 = {}
def _日星(d):
    y = d.year
    if y not in _至:
        def 甲(x): j = (x - pd.Timestamp("2000-01-07")).days % 60; return x - pd.Timedelta(days=j) if j <= 30 else x + pd.Timedelta(days=60 - j)   # 2000-01-07 甲子
        _至[y] = 甲(pd.Timestamp(y - 1, 12, 22)), 甲(pd.Timestamp(y, 6, 21)), 甲(pd.Timestamp(y, 12, 22)), 甲(pd.Timestamp(y - 1, 6, 21))
    a, b, c, 前 = _至[y]; return 9 - (d - 前).days % 9 if d < a else (d - c).days % 9 + 1 if d >= c else 9 - (d - b).days % 9 if d >= b else (d - a).days % 9 + 1
def 飞星(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 日期 = (dt + pd.Timedelta(hours=1)).normalize(); 表 = {d: _日星(d) for d in 日期.unique()}; 日中 = np.array([表[d] for d in 日期]); 支, 时支 = 日 % 12, 柱 % 12
    年中 = (2 - (年 - 2025)) % 9; 年中 = np.where(年中 == 0, 9, 年中); 月序 = (月 - 2) % 12; 首 = np.array([8, 5, 2])[(年 - 4) % 3]; 月中 = (首 - 月序 - 1) % 9 + 1
    lam = 黄经(dt.to_julian_date().to_numpy() - off / 24); 冬 = (lam >= 270) | (lam < 90); 起 = np.where(冬, np.array([1, 4, 7])[支 % 3], np.array([9, 6, 3])[支 % 3]); 时中 = np.where(冬, 起 + 时支 - 1, 起 - 时支 - 1) % 9 + 1
    星行 = np.array([4, 2, 0, 0, 2, 3, 3, 2, 1]); 吉 = np.array([1, -1, -1, 0, -1, 1, -1, 1, 1])
    for n, 位 in (("坐向", 现[1]), ("全国方位", 现[2])):
        出 = []
        for d in 位:
            p = 环序[宫位(d)]; 座 = 星行[p - 1]; st = [(c + p - 6) % 9 for c in (年中, 月中, 日中, 时中)]; g_ = [吉[s] for s in st]; 出.append(np.column_stack([sum(g_)] + g_ + [SS[星行[s], 座] - KK[星行[s], 座] for s in st] + [令五(座, 支行[月])] + [_单(s, 9) for s in st]) * 1.)
        x = 出[0] - 出[1]; yield n, np.column_stack([sgn(x[:, 0]), x])
assert _日星(pd.Timestamp("2000-01-07")) == 1 and _日星(pd.Timestamp("2000-01-08")) == 2
# —— 球星八字（无时柱）、纳音
_音 = np.array([3, 1, 0, 2, 3, 1, 4, 2, 3, 0, 4, 2, 1, 0, 4, 3, 1, 0, 2, 3, 1, 4, 2, 3, 0, 4, 2, 1, 0, 4])   # 六十甲子每两位：金火木土金火水土金木水土火木水…
_生日 = pd.to_datetime(_b.drop_duplicates("athlete_id").set_index("athlete_id").date_of_birth.str[:10], errors="coerce").fillna(pd.Timestamp("1990-01-01"))
def _柱(d): 日 = (d - pd.Timestamp("2000-01-07")).dt.days.to_numpy() % 60; lam = 黄经(pd.DatetimeIndex(d).to_julian_date().to_numpy() + 8 / 24); return 日, ((((lam - 315) % 360) // 30 + 2) % 12).astype(int)   # 出生时辰不详，按当天中午前后（世界时 8 时）
def 八字(k):
    dt, 局, 阳, 柱, 日, 月, 将, 年 = 时(k); 表 = _生日 if not k else pd.Series(_生日.sample(frac=1, random_state=int(k)).to_numpy(), _生日.index); 出 = []; 日干, 日支, 时干 = 日 % 10, 日 % 12, 柱 % 10
    for v in 星:
        d = pd.Series(pd.DatetimeIndex(表.reindex(v[:, 0]).fillna(pd.Timestamp("1990-01-01")))); 生日柱, 生月 = _柱(d); 早 = (d.dt.month * 100 + d.dt.day < 204).to_numpy(); 岁柱 = (d.dt.year.to_numpy() - 早 - 4) % 60; 主 = 干五[生日柱 % 10]; 支_ = 生日柱 % 12; 命 = 岁柱 % 12
        帮 = lambda w: SS[w, 主] + (w == 主) - KK[w, 主]; 音 = _音[岁柱 // 2]; 日音 = _音[日 % 60 // 2]
        出.append(np.column_stack([帮(干五[日干]) + 帮(支行[日支]), 帮(干五[日干]), 帮(支行[日支]), 帮(支行[月]), 帮(干五[时干]), 帮(支行[柱 % 12]), 令五(主, 支行[生月]), 令五(主, 支行[生月]) * 帮(干五[日干]), 冲刑合害(命, 日支), 冲刑合害(支_, 日支), 冲刑合害(命, 支位_太岁(年)), 冲刑合害(支_, 月), 势(音, 日音), 势(主, 干五[日干]), 势(主, 支行[日支]), _单(主, 5)]) * 1.)
    x = 出[0] - 出[1]; yield "球星三柱", np.column_stack([sgn(x[:, 0]), x])
