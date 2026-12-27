"""检验考试灵不灵：把书上的时干法(A)判断真的埋进比分里，看学分流程能不能抓到。"""
import sys; from pathlib import Path
sys.argv = ["x", sys.argv[1]]; _q = Path(__file__).resolve().parent / "学分.py"; __file__ = str(_q); exec(_q.read_text().split('if __name__ == "__main__":\n    d, c')[0])
X_ = dict(取(0))["A"]; sg = np.sign(X_.sum(1)); 原 = res.copy()
for 点 in ((0, .5, 1, 1.5) if lg == "nba" else (0, .05, .1, .2)): res = 原 + 点 * sg; d, c, b, q, w = 全程(0, True); print(lg, f"埋 {点} 分/球：挑中 {b[1][0]}，考试误差变化 {d:+.4f}，相关 {c:+.3f}，方向对 {ci((np.sign(q) * res > 0)[te])}")
