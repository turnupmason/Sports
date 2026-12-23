"""第三阶段统一入口。
python3 run_phase3.py             全部重跑（4 核约半小时；前提：../cache/ 里已有行情和报价）
python3 run_phase3.py c6 report   只跑名字以这些开头的步骤
只读历史行情，不连券商账户、不下单。"""
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
S = "scripts/"
py = lambda f, *a: [PY, S + f, *a]
# 名字: (命令, 要等谁)。滚动税后（scripts/tax_run.py 不带参数，约 23 分钟）和前向把握（Forward_Testing/power.py）不在里面，要时单独跑。
STEPS = {
    "frozen": ([PY, "configs/frozen.py", "verify"], []),
    "prep": (py("prep.py"), []), "c1": (py("c1_quality.py"), ["prep"]), "c0": (py("c0_costs.py"), ["prep"]), "p1": (py("p1_audit.py"), ["c0"]),
    "limits": ([PY, "Risk_Management/replay_limits.py"], ["prep"]), "tax_full": (py("tax_run.py", "full"), ["c0"]),
    "c2": (py("c2_transfer.py"), ["c0", "c1"]), "c3": (py("c3_general.py"), ["c2"]), "c4": (py("c4_why.py"), ["c2"]), "c5": (py("c5_corr.py"), ["c2"]), "c12": (py("c12_a2.py"), ["c2"]),
    "c8": (py("c8_exec.py"), ["c0"]), "c6_formal": (py("c6_portfolio.py", "formal"), ["c2", "c8"]),
    **{f"c6_{k}": (py("c6_portfolio.py", k), ["c6_formal"]) for k in ("alloc0", "alloc1", "alloc2", "size")},
    "c13": (py("c13_hold.py"), ["c0"]), "c7": (py("c7_versions.py"), ["c6_formal"]), "c9": (py("c9_stress.py"), ["c7"]), "c10": (py("c10_mc.py"), ["c7"]), "c11": (py("c11_stats.py"), ["c7", "c3"]), "c15": (py("c15_tax.py"), ["c7"]),
    "c14": (py("c14_registry.py"), ["c11", "c12", "c13", "p1", "c6_alloc0", "c6_alloc1", "c6_alloc2"]),
    **{f"test_{k}": ([PY, "-m", "pytest", "-q", f"Tests/test_{k}.py"], ["prep"]) for k in ("engine3", "risk3", "forward3", "tax")},
    "figs3": (py("figs3.py"), ["c14", "c4", "c5", "c9", "c10", "c15", "c6_size", "tax_full", "limits"]), "export3": (py("export3.py"), ["figs3"]), "report3": (py("report3.py"), ["export3"]),
}
want = [k for k in STEPS if not sys.argv[1:] or any(k.startswith(a) for a in sys.argv[1:])]
state, lock, room = {k: threading.Event() for k in want}, threading.Lock(), threading.Semaphore(2)
bad = []


def go(k):
    cmd, need = STEPS[k]
    for d in need:
        if d in state:
            state[d].wait()
    if any(d in bad for d in need):
        bad.append(k)
        print(f"跳过 {k}（前面的步骤没成功）", flush=True)
        return state[k].set()
    with room:
        t = time.time()
        with open(HERE / f"logs/{k}.txt", "w") as f:
            c = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    if c:
        bad.append(k)
    print(f"{'失败' if c else '完成'} {k} {time.time() - t:.0f} 秒", flush=True)
    state[k].set()


if __name__ == "__main__":
    (HERE / "logs").mkdir(exist_ok=True)
    th = [threading.Thread(target=go, args=(k,)) for k in want]
    [t.start() for t in th]
    [t.join() for t in th]
    sys.exit("失败：" + "、".join(bad) if bad else 0)
