"""第二阶段统一入口。
python3 run_phase2.py            全部重跑（约 5 分钟；前提：cache/ 里已有行情，没有就先 python3 scripts/fetch.py）
python3 run_phase2.py s5 report  只跑名字以这些开头的步骤
只读历史行情，不连券商、不下单。"""
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
S = "scripts/"
# 名字: (命令, 要等谁)
STEPS = {
    "data": ([PY, "-c", "import sys; sys.path.insert(0, 'scripts'); import ev; ev.Desk().run(); ev.V1.market('SPY')"], []),
    "s1_engine": ([PY, S + "s1_engine.py"], ["data"]), "s1_replay": ([PY, "Tests/independent_replay.py", "compare"], ["data"]), "s2_profit": ([PY, S + "s2_profit.py"], ["data"]),
    "exp3": ([PY, S + "exp.py", "3"], ["data"]), "exp4": ([PY, S + "exp.py", "4"], ["exp3"]), "exp5": ([PY, S + "exp.py", "5"], ["exp3"]), "exp6": ([PY, S + "exp.py", "6"], ["exp3"]), "exp7": ([PY, S + "exp.py", "7"], ["exp3"]),
    "s5_regime": ([PY, S + "s5_regime.py"], ["exp3"]), "s8_third": ([PY, S + "s8_third.py"], ["data"]), "s8_mr_why": ([PY, S + "s8_mr_why.py"], ["data"]), "s4_intraday": ([PY, S + "s4_intraday.py"], ["data"]),
    "s2_concentration": ([PY, S + "s2_concentration.py"], ["data"]), "s3_cost": ([PY, S + "s3_cost.py"], ["exp3", "exp4"]), "s6_swing": ([PY, S + "s6_swing.py"], ["exp6", "exp7"]),
    "s11_overfit": ([PY, S + "s11_overfit.py"], ["exp3", "exp4", "exp5", "exp6", "exp7", "s5_regime", "s8_third", "s2_profit"]), "s12_compare": ([PY, S + "s12_compare.py"], ["s11_overfit", "s1_engine"]),
    "test_engine": ([PY, "-m", "pytest", "-q", "Tests/test_engine.py"], ["data"]), "test_risk": ([PY, "-m", "pytest", "-q", "Tests/test_risk.py"], []), "test_forward": ([PY, "-m", "pytest", "-q", "Tests/test_forward.py"], ["data"]),
    "charts": ([PY, S + "charts.py"], ["s12_compare", "s3_cost", "s6_swing", "s4_intraday", "s8_mr_why", "s2_concentration"]), "export": ([PY, S + "export.py"], ["charts", "s1_replay"]), "report": ([PY, S + "report.py"], ["export"]),
}
want = [k for k in STEPS if not sys.argv[1:] or any(k.startswith(a) for a in sys.argv[1:])]
state, lock, room = {k: threading.Event() for k in want}, threading.Lock(), threading.Semaphore(3)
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
