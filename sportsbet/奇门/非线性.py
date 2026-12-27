"""见 协议.md 第七轮乙。python3 非线性.py"""
import sys; from pathlib import Path
_z = Path(__file__).resolve().parent / "补全.py"; __file__ = str(_z); exec(_z.read_text().split("\nif __name__ ==")[0])
from sklearn.ensemble import HistGradientBoostingRegressor as GB
信息 = np.column_stack([g[[c for c in g if c.startswith(("h_", "a_", "差:", "和:", "场:", "home_court", "home_edge", "hca", "mu", "playoff")) and not any(z in c for z in ("市场", "盘口", "大小分"))]].to_numpy(float), p0]).astype(np.float32)
def 学(x, 种): m = [GB(learning_rate=.03, max_iter=250, max_leaf_nodes=16, min_samples_leaf=100, max_features=.3, early_stopping=False, random_state=s).fit(x[tr], res[tr]) for s in range(种)]; return np.mean([z.predict(x) for z in m], 0)
def 一次(k): q = 学(np.hstack([信息] + [x for _, x in 取(k)]), 1); return 误(q, te), np.corrcoef(q[te], res[te])[0, 1]
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: z = np.array(list(ex.map(一次, [0] + list(np.random.default_rng(18).integers(30, 3000, 40)))))   # 必须先开子进程再训练，否则会卡死
    真, z = z[0], z[1:]
    import time; T = time.time(); X_ = np.hstack([信息] + [x for _, x in 取(0)]); a, b = 学(信息, 4), 学(X_, 4); print("信息项", 信息.shape[1], "信息＋盘项", X_.shape[1], "用时", round(time.time() - T), flush=True)
    L = -g.home_point.to_numpy(float)
    for n, q in (("只有信息", a), ("信息＋全部盘面细节", b)):
        print(f"{n}：考试误差变化 {误(q, te):+.4f}，判对胜负 {ci(((p0 + q) * y > 0)[te])}")
        for 段, mm in (("2021–2026", te), ("2027", 新)): m = mm & np.isfinite(L) & (y != L); e = p0 + q - L; 大 = m & (abs(e) >= np.quantile(abs(e[m]), .8)); print(f"   {段} 对收盘让分 {ci((e * (y - L) > 0)[m])}，差得最多两成 {ci((e * (y - L) > 0)[大])}", flush=True)
    print(f"40 个假盘误差变化中位 {np.median(z[:, 0]):+.4f}（{z[:, 0].min():+.4f}～{z[:, 0].max():+.4f}）；真盘好过 {np.mean(真[0] < z[:, 0]):.0%}（误差）、{np.mean(真[1] > z[:, 1]):.0%}（相关）")
