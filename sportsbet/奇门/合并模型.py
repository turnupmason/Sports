"""见 协议.md 第四轮。python3 合并模型.py nba"""
import sys; from pathlib import Path
_p = Path(__file__).resolve().parent / "资料打分.py"; __file__ = str(_p); exec(_p.read_text().split('if __name__ == "__main__":')[0])
from sklearn.ensemble import HistGradientBoostingRegressor as GB; from concurrent.futures import ThreadPoolExecutor
信息 = g[[c for c in g if c.startswith(("h_", "a_", "差:", "和:", "场:", "home_court", "home_edge", "hca", "mu", "playoff")) and not any(z in c for z in ("市场", "盘口", "大小分"))]].to_numpy(float); 信息 = np.column_stack([信息, p0])
def 盘项(k):
    f = 盘(t + pd.Timedelta(days=int(k)), off); return np.column_stack([打(k)[0], pd.get_dummies(f[[c for c in f if not c[0].isdigit()]]).to_numpy(float)])
def 学(x, 种): return np.mean([GB(learning_rate=.03, max_iter=200, max_leaf_nodes=8, min_samples_leaf=200, max_features=.3, early_stopping=False, random_state=s).fit(x[tr], res[tr]).predict(x) for s in range(种)], 0)
def 一次(k): return rm(p0[te] + 学(np.hstack([信息, 盘项(k)]), 2)[te] - y[te])
if __name__ == "__main__":
    import time; T = time.time(); a = 学(信息, 5); P = 盘项(0); b = 学(np.hstack([信息, P]), 5); c = 学(P, 5); print("信息项", 信息.shape[1], "盘项", P.shape[1], "一轮用时", round(time.time() - T))
    for n, q in (("原模型", 0), ("只有信息", a), ("信息＋盘", b), ("只有盘（加在原模型上）", c)): print(f"{n}：考试误差 {rm(p0[te] + (q if np.isscalar(q) else q[te]) - y[te]):.4f}，判对胜负 {ci((np.sign(p0 + q) * y > 0)[te])}")
    a2 = rm(p0[te] + 学(信息, 2)[te] - y[te]); 真 = 一次(0); 假盘 = np.array([一次(k) for k in np.random.default_rng(14).integers(30, 3000, 40)]); print(f"同样 2 个种子：只有信息 {a2:.4f}，加真盘 {真:.4f}，加假盘中位 {np.median(假盘):.4f}（最好 {假盘.min():.4f}，最差 {假盘.max():.4f}）；真盘好过 {np.mean(真 < 假盘):.0%}")
    L = -g.home_point.to_numpy(float); m = te & np.isfinite(L) & (y != L); H = S_ = 打(0)[0][:, -1]; hit = lambda s, k: ci((s * (y - L) > 0)[k]); print(f"考试场次收盘盘口误差 {rm(L[m] - y[m]):.3f}，只有信息 {rm(p0[m] + a[m] - y[m]):.3f}，信息＋盘 {rm(p0[m] + b[m] - y[m]):.3f}")
    for n, q in (("只有信息", p0 + a - L), ("信息＋盘", p0 + b - L)): k = m & (abs(q) >= np.quantile(abs(q[m]), .8)); print(f"{n} 对收盘让分：{hit(q, m)}；差得最多的两成 {hit(q, k)}")
    q = p0 + a - L; print("信息和盘同方向才下：", hit(q, m & (q * H > 0)), "；相反时听信息：", hit(q, m & (q * H < 0)))
