"""见 协议.md 第七轮甲的追查。python3 追查.py"""
import sys; from pathlib import Path
sys.argv = ["x", "nba"]; _z = Path(__file__).resolve().parent / "同盘.py"; __file__ = str(_z); exec(_z.read_text().split("for gn, c in 组.items():")[0])
c = 组["同局同时柱"][k]; dt = pd.DatetimeIndex(t)[k]; 热 = np.sign(p0); f0 = pd.Series((res * 热)[k])
for n, gp in (("原样", [季[k]]), ("扣掉赛季、月份、开赛钟点", [季[k], dt.month, dt.hour])):
    v = f0.copy()
    for x in gp: v = v - v.groupby(np.asarray(x)).transform("mean")
    v = (v / v.std()).to_numpy(); r = 相关(v, c, D); 假 = np.array([相关(v, c[np.argsort((D + rng.integers(20, nd - 20)) % nd, kind="stable")], D) for _ in range(1000)]); print(n, f"同盘相关 {r:+.5f}，高于 {np.mean(r > 假):.1%} 的对照")
a, b = tr[k], te[k]; f1 = f0 - f0[a].mean(); m = pd.Series(f1[a].to_numpy()).groupby(c[a]).agg(["sum", "size"])
L = -g.home_point.to_numpy(float)[k]; Y = y[k]; R = res[k]; H = 热[k]
for 缩 in (30, 100, 300):
    e = pd.Series(c).map(m["sum"] / (m["size"] + 缩)).fillna(0).to_numpy(); u_ = b & (e != 0); q = e * H; j = u_ & np.isfinite(L) & (Y != L); 大 = j & (abs(e) >= np.quantile(abs(e[j]), .8)); print(f"收缩 {缩}：过去的盘预测以后，相关 {np.corrcoef(e[u_], f1[u_])[0, 1]:+.4f}（±{1.96 / u_.sum() ** .5:.4f}），误差变化 {rm(q[b] - R[b]) - rm(R[b]):+.4f}，对收盘让分 {ci((q * (Y - L) > 0)[j])}，最明显两成 {ci((q * (Y - L) > 0)[大])}")
