"""见 协议.md 第八轮。python3 刻家.py 甲|乙|丙|甲推|乙推"""
import sys; from pathlib import Path
法 = sys.argv[1]; _z = Path(__file__).resolve().parent / "补全.py"; __file__ = str(_z); _s = _z.read_text().split("\nif __name__ ==")[0]
_s = _s.replace("exec(_q.read_text().split('def 取(k):')[0])", "exec(_改(_q.read_text().split('def 取(k):')[0]))"); 旧 = "    if 日尾 % 5 * 2 % 10 == (时 % 10 - 时 % 12) % 10:"
def _改(s): assert 旧 in s; return s.replace(旧, "    if (局 in (1, 7, 4) if 阳 else 局 in (9, 3, 6)):") if 法[0] == "甲" else s   # 五马遁下刻干支和时干的配对不同，只有六个局
exec(_s); import 起局; 时家键, 支 = 起局.键, 起局.支
def 刻键(地方时, 偏移):                                              # 返回 局、阳遁、刻柱、时柱（刻干代时干，时干代日干）
    dt = pd.DatetimeIndex(地方时)
    if 法[1:]: dt = dt + pd.to_timedelta(10 * 推, unit="m")
    局, 阳, 时, 日 = 时家键(dt, 偏移); 分 = (dt.hour * 60 + dt.minute).to_numpy()
    if 法[0] == "甲":
        D = (np.floor(dt.to_julian_date().to_numpy() + .5).astype(int) + 49) % 60; 阳 = 时 % 12 < 6; 元 = 时 // 5 % 3; return np.where(阳, np.array([1, 7, 4])[元], np.array([9, 3, 6])[元]), 阳, (144 * D + 6 + 分 // 10) % 60, 时
    k = (分 + 60) % 120 // (12 if 法[0] == "丙" else 10); return (局 - 1 + np.where(阳, k, -k)) % 9 + 1, 阳, (时 % 5 * 12 + k) % 60, 时
推 = np.zeros(1, int); 甲存 = 法
for 法, 例, 应, 柱 in (("甲", "2026-05-15 00:12", None, ("辛未", "甲子")), ("乙", "2012-09-16 21:05", (9, False), ("庚子", "丁亥")), ("乙", "2012-09-16 21:15", (8, False), ("辛丑", "丁亥")), ("丙", "2012-09-16 21:15", (8, False), ("辛丑", "丁亥"))):   # 各家文中例子
    a = [v[0] for v in 刻键([例], [8])]; assert tuple(干[v % 10] + 支[v % 12] for v in a[2:]) == 柱 and (应 is None or (a[0], bool(a[1])) == 应), (例, a)
法 = 甲存; 键 = 刻键; _dt = pd.DatetimeIndex(t); _槽 = (_dt.hour * 6 + _dt.minute // 10).to_numpy(); _日 = _dt.normalize().to_numpy(); 推 = np.zeros(len(t), int); 前日, 前 = None, -1
for i in np.lexsort((g.game_id.to_numpy(), _槽, _日)):                # 当天已有比赛占了这一刻，就用下一刻
    前 = max(_槽[i], 前 + 1) if _日[i] == 前日 else _槽[i]; 前日 = _日[i]; 推[i] = 前 - _槽[i]
def 假(k): return 全程(k)[:2]
if __name__ == "__main__":
    import time; T = time.time(); 局, 阳, 刻, 时 = 刻键(t, off); u0 = t.to_numpy() - pd.to_timedelta(off, unit="h"); 晚 = pd.Series(pd.DatetimeIndex(t).normalize()); 盘号 = 局 * 100000 + 阳 * 10000 + 刻 * 100 + 时; n = 晚.groupby([晚, 盘号]).transform("size"); h0 = 时家键(t, off); n0 = 晚.groupby([晚, h0[2]]).transform("size"); print(f"时家：独占一盘 {(n0 == 1).mean():.0%}，平均每盘 {n0.mean():.2f} 场"); print("刻" + 法, f"同一天里独占一盘的比赛 {(n == 1).mean():.0%}，平均每盘 {n.mean():.2f} 场")
    d, c, best, q, w = 全程(0, True); print(f"主客取法 {best[1][0]}；挑选段误差变化 {best[0]:+.4f}；考试段误差变化 {d:+.4f}，相关 {c:+.4f}"); L = -g.home_point.to_numpy(float); e = p0 + q - L
    for 段, m in (("2021–2026", te), ("2027", 新)): j = m & np.isfinite(L) & (y != L); 大 = j & (abs(q) >= np.quantile(abs(q[j]), .8)); print(f"  {段}：判对胜负 信息 {ci((p0 * y > 0)[m])}，信息＋刻盘 {ci(((p0 + q) * y > 0)[m])}；对让分 只听盘 {ci((q * (y - L) > 0)[j])}，最有把握两成 {ci((q * (y - L) > 0)[大])}，信息＋刻盘 {ci((e * (y - L) > 0)[j])}")
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(假, np.random.default_rng(19).integers(30, 3000, 100))))
    print(f"  100 个假盘误差变化中位 {np.median(z[:, 0]):+.4f}；真盘好过 {np.mean(d < z[:, 0]):.0%}（误差）、{np.mean(c > z[:, 1]):.0%}（相关），用时 {time.time() - T:.0f} 秒")
    k = np.isfinite(res) & (tr | te); 日序 = np.unique(晚[k], return_inverse=True)[1]; 盘 = 局 * 1000 + 阳 * 100 + 刻; 盘 = 盘[k]; nd = 日序.max() + 1; rng = np.random.default_rng(20); 文 = (Path(_z).parent / "同盘.py").read_text(); exec(文[文.index("def 相关"):文.index("D = np.unique")])
    for n, v in (("主客谁占便宜", res), ("热门爆不爆冷", res * np.sign(p0))):
        v = pd.Series(v[k]); v = v - v.groupby(g.season.to_numpy()[k]).transform("mean"); v = (v / v.std()).to_numpy(); r = 相关(v, 盘, 日序); 对 = np.array([相关(v, 盘[np.argsort((日序 + rng.integers(20, nd - 20)) % nd, kind="stable")], 日序) for _ in range(500)]); print(f"  同盘检验 {n}：{r:+.5f}，高于 {np.mean(r > 对):.0%} 的对照")
