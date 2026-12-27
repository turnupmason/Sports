"""时家奇门转盘起局（拆补、天禽寄坤二）。盘(时间列表) → 特征表。python3 起局.py 自检。"""
import numpy as np, pandas as pd
干, 支 = "甲乙丙丁戊己庚辛壬癸", "子丑寅卯辰巳午未申酉戌亥"; 仪 = "戊己庚辛壬癸丁丙乙"; 环 = [1, 8, 3, 4, 9, 2, 7, 6]
星0 = dict(zip([1, 8, 3, 4, 9, 2, 7, 6], "蓬任冲辅英芮柱心")); 门0 = dict(zip([1, 8, 3, 4, 9, 2, 7, 6], "休生伤杜景死惊开")); 神0 = "符蛇阴合虎武地天"
局表 = "174 285 396 852 963 174 396 417 528 417 528 639 936 825 714 258 147 936 714 693 582 693 582 471".split()   # 冬至起二十四节气的上中下元
宫行 = {1: 0, 8: 2, 3: 1, 4: 1, 9: 3, 2: 2, 7: 4, 6: 4}; 干行 = dict(zip(干, [1, 1, 3, 3, 2, 2, 4, 4, 0, 0])); 克 = {0: 3, 3: 4, 4: 1, 1: 2, 2: 0}; 生 = {0: 1, 1: 3, 3: 2, 2: 4, 4: 0}   # 水0木1土2火3金4
支宫 = dict(zip(range(12), [1, 8, 8, 3, 4, 4, 9, 2, 2, 7, 6, 6]))
def 黄经(jd):
    t = (jd - 2451545) / 36525; m = np.radians(357.52911 + 35999.05029 * t); L = 280.46646 + 36000.76983 * t + (1.914602 - .004817 * t) * np.sin(m) + .019993 * np.sin(2 * m) + .000289 * np.sin(3 * m); return (L - .00569 - .00478 * np.sin(np.radians(125.04 - 1934.136 * t))) % 360
def 关系(主, 客): return "主克客" if 克[主] == 客 else "客克主" if 克[客] == 主 else "客生主" if 生[客] == 主 else "主生客" if 生[主] == 客 else "比和"
def 排(局, 阳, 时, 日干字):                                        # 时：时柱序号 0–59
    s = 1 if 阳 else -1; mv = lambda p, n: (p - 1 + s * n) % 9 + 1; 地 = {mv(局, i): 仪[i] for i in range(9)}; 位 = {v: k for k, v in 地.items()}; 寄 = lambda p: 2 if p == 5 else p
    遁 = 仪[时 // 10]; 原 = 位[遁]; 时干 = 遁 if 时 % 10 == 0 else 干[时 % 10]; a, b = 环.index(寄(原)), 环.index(寄(位[时干])); 使 = 寄(mv(原, 时 % 10)); r = b - a; rd = 环.index(使) - a
    星 = {环[(i + r) % 8]: 星0[环[i]] for i in range(8)}; 天 = {环[(i + r) % 8]: 地[环[i]] for i in range(8)}; 门 = {环[(i + rd) % 8]: 门0[环[i]] for i in range(8)}; 神 = {环[(b + s * i) % 8]: 神0[i] for i in range(8)}
    处 = lambda g: next((p for p in 环 if 天[p] == g), next(p for p in 环 if 星[p] == "芮")); 主, 客 = 处(日干字), 处(时干); 空 = {支宫[(10 - 时 // 10 * 2) % 12], 支宫[(11 - 时 // 10 * 2) % 12]}; f = {}
    for p in 环: f |= {f"{p}天": 天[p], f"{p}地": 地[p], f"{p}门": 门[p], f"{p}星": 星[p], f"{p}神": 神[p]}
    for n, p in (("主", 主), ("客", 客)): f |= {n + "宫": str(p), n + "天": 天[p], n + "地": 地[p], n + "门": 门[p], n + "星": 星[p], n + "神": 神[p], n + "空": str(p in 空)}
    符 = 环[b]; return f | {"主客": 关系(宫行[主], 宫行[客]), "符天地": 关系(干行[地[符]], 干行[天[符]]), "伏反": "伏" if r % 8 == 0 else "反" if r % 8 == 4 else "无", "门伏反": "伏" if rd % 8 == 0 else "反" if rd % 8 == 4 else "无", "遁": str(阳)}
_存 = {}
def 键(地方时, 偏移):                                               # 地方时：标准时；偏移：离 UTC 小时数
    t = pd.DatetimeIndex(地方时); jd = t.to_julian_date().to_numpy(); 气 = (((黄经(jd - np.asarray(偏移) / 24) - 270) % 360) // 15).astype(int); 日 = (np.floor(jd + .5 + 1 / 24).astype(int) + 49) % 60; 支时 = ((t.hour.to_numpy() + 1) // 2) % 12; 时干 = (日 % 5 * 2 + 支时) % 10
    时 = np.array([next(k for k in range(60) if k % 10 == g and k % 12 == z) for g, z in [divmod(i, 12) for i in range(120)] if (g - z) % 2 == 0]); 表 = {(k % 10, k % 12): k for k in range(60)}; 时 = np.array([表[x] for x in zip(时干, 支时)]); 局 = np.array([int(局表[q][d // 5 % 3]) for q, d in zip(气, 日)]); return 局, 气 < 12, 时, 日
def 盘(地方时, 偏移):
    out = []
    for 局, 阳, 时, 日 in zip(*键(地方时, 偏移)):
        g = 仪[日 // 10] if 日 % 10 == 0 else 干[日 % 10]; k = (int(局), bool(阳), int(时), g)
        if k not in _存: _存[k] = 排(*k) | {"五不遇": str((时 % 10 - 日 % 10) % 10 == 6)}
        out.append(_存[k])
    return pd.DataFrame(out)
if __name__ == "__main__":
    局, 阳, 时, 日 = 键(["2000-01-01 12:00", "2024-02-10 12:00", "2024-12-21 16:00", "2024-12-21 18:00"], [8] * 4); assert [干[d % 10] + 支[d % 12] for d in 日[:2]] == ["戊午", "甲辰"]; assert not 阳[2] and 阳[3]   # 2024 冬至 12-21 17:20（东八区）
    for 局 in range(1, 10):
        for 阳 in (True, False):
            for 时 in range(60):
                f = 排(局, 阳, 时, "丙")
                for c in "天地门星神": assert len({f[f"{p}{c}"] for p in 环}) == 8
                if 时 % 10 == 0: assert f["伏反"] == "伏" and f["门伏反"] == "伏"
    f = 排(1, True, 0, "戊"); assert [f[f"{p}地"] for p in (1, 2, 3, 4, 6, 7, 8, 9)] == list("戊己庚辛癸丁丙乙") and f["1神"] == "符" and f["8神"] == "蛇"; print("起局自检通过")
