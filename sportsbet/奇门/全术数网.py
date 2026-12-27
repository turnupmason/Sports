"""第十一轮末项：全部术数项目喂神经网学信息模型的余差，和 20 个假盘比。python3 全术数网.py 0 1 2 …（0＝真，其余＝假盘号）"""
import sys
from pathlib import Path
盘号 = [int(v) for v in sys.argv[1:]]; sys.argv = ["x", "全合"]
__file__ = str(Path(__file__).resolve().parent / "合参.py"); exec(open(__file__).read().split('\nif __name__ == "__main__"')[0])
import torch
from torch import nn
torch.set_num_threads(1)
def 全项(k):
    global 现; 现 = 局面(k); return np.hstack([v for f in (奇门, 兵法, 六壬, 梅花, 小六壬, 太乙, 六爻, *新法.values()) for n, v in f(k)]).astype(np.float32)
假号 = np.random.default_rng(31).integers(30, 3000, 20)
for i in 盘号:
    k = 0 if i == 0 else int(假号[i - 1]); X = np.nan_to_num(全项(k)); X = torch.from_numpy(np.clip((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-3), -5, 5)); sd = res[tr].std(); Y = torch.from_numpy((res / sd).astype(np.float32)); a, 出 = np.flatnonzero(tr), 0
    for s in range(3):
        torch.manual_seed(s); r = np.random.default_rng(s); m = nn.Sequential(nn.Dropout(.3), nn.Linear(X.shape[1], 64), nn.GELU(), nn.Dropout(.5), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)); o = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=.3)
        for e in range(8):
            for j in np.array_split(r.permutation(a), len(a) // 256): o.zero_grad(); ((m(X[j])[:, 0] - Y[j]) ** 2).mean().backward(); o.step()
        m.eval()
        with torch.no_grad(): 出 = 出 + m(X)[:, 0].numpy() * sd / 3
    L = -g.home_point.to_numpy(float); e = p0 + 出 - L; rm = lambda v: np.sqrt(np.mean(v ** 2)); j = te & np.isfinite(L) & (y != L)
    print("真" if i == 0 else f"假{i}", X.shape[1], f"训练段相关 {np.corrcoef(出[tr], res[tr])[0, 1]:+.3f} 考试段误差变化 {rm((res - 出)[te]) - rm(res[te]):+.4f} 相关 {np.corrcoef(出[te], res[te])[0, 1]:+.4f} 只听它的让分 {np.mean((出 * (y - L) > 0)[j]):.1%} 2027 相关 {np.corrcoef(出[新], res[新])[0, 1]:+.4f}", flush=True)
