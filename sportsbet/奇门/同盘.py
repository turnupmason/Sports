"""见 协议.md 第七轮甲。python3 同盘.py nba|足球"""
import sys; from pathlib import Path
_p = Path(__file__).resolve().parent / "考.py"; __file__ = str(_p); exec(_p.read_text().split('if __name__ == "__main__":')[0])
off = g.off.to_numpy(); 局, 阳, 时, 日 = 键(t, off); d = pd.DatetimeIndex(t).normalize().to_numpy(); k = np.isfinite(res) & (tr | te); 组 = {"同局同时柱": 局 * 1000 + 阳 * 100 + 时, "再加同日柱": (局 * 1000 + 阳 * 100 + 时) * 100 + 日}
季 = g.season.to_numpy() if lg == "nba" else np.where(te, 1, 0)
def 净(v): s = pd.Series(np.nan_to_num(v[k])); s = s - s.groupby(季[k]).transform("mean"); return (s / s.std()).to_numpy()
看 = {"主客谁占便宜": res, "热门爆不爆冷": res * np.sign(p0)}
if lg == "nba": 看 |= {"伤病影响大小": res * (g["差:缺阵得分"] - g["差:缺阵得分"].mean()).to_numpy(), "近况影响大小": res * ((g.h_pts10 - g.h_allowed10) - (g.a_pts10 - g.a_allowed10)).to_numpy()}
def 相关(v, c, D):                                                  # 同盘异日两两乘积平均
    a = np.unique(c, return_inverse=True)[1]; b = np.unique(np.stack([a, D]), axis=1, return_inverse=True)[1].ravel(); S, n = np.bincount(a, v), np.bincount(a); s, m = np.bincount(b, v), np.bincount(b); return ((S ** 2).sum() - (s ** 2).sum()) / ((n ** 2.).sum() - (m ** 2.).sum())
D = np.unique(d[k], return_inverse=True)[1]; rng = np.random.default_rng(17); nd = D.max() + 1
for gn, c in 组.items():
    c = c[k]; print(lg, gn, "盘数", len(np.unique(c)), "同盘异日的比赛对数", int((np.bincount(np.unique(c, return_inverse=True)[1]) ** 2.).sum() / 2))
    for n, v in 看.items():
        v = 净(v); r = 相关(v, c, D); 假 = []
        for _ in range(500): 移 = rng.integers(20, nd - 20); 序 = np.argsort((D + 移) % nd, kind="stable"); 假.append(相关(v[序], c, D) if False else 相关(v, c[序], D))
        假 = np.array(假); 限 = max(r - 假.mean() + 1.96 * 假.std(), 0); print(f"  {n}：同盘相关 {r:+.5f}，对照 {假.mean():+.5f} ± {1.96 * 假.std():.5f}，高于 {np.mean(r > 假):.0%} 的对照；盘最多能解释的幅度（95% 上限）约 {限 ** .5 * np.std(看[n][k]) if n == '主客谁占便宜' else 限 ** .5:.2f}" + (" 分/球" if n == "主客谁占便宜" else " 倍标准差"))
