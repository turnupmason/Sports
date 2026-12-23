"""一键重跑全部测试、图表和报告。

python3 strategy_validation/run_all_tests.py            全跑（已跑过的跳过）
python3 strategy_validation/run_all_tests.py --force    全部重跑
python3 strategy_validation/run_all_tests.py 10 01 05   只跑这几项
"""
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
S, DONE, LOG = H / "scripts", H / "checkpoints/done", H / "logs"
# 编号, 名字, 命令, 约需分钟。00 必须最先跑，评分和图表在最后
STEPS = [
    ("00", "基准复现和修正版账本", ["t00_baseline.py"], 1), ("10", "引擎审计", ["t10_audit.py"], 2), ("01", "滚动样本外", ["t01_walkforward.py"], 5),
    ("02a", "67 组参数", ["t02_params.py", "67"], 2), ("02b", "单、双参数", ["t02_params.py", "small"], 3), ("02c", "随机参数 B", ["t02_params.py", "B"], 15), ("02d", "随机参数 A、C", ["t02_params.py", "AC"], 20),
    ("03", "交易时刻", ["t03_time.py"], 5), ("04", "过拟合", ["t04_overfit.py"], 5), ("05", "蒙特卡洛", ["t05_montecarlo.py"], 10), ("06", "压力", ["t06_stress.py"], 2), ("07", "盈利集中度", ["t07_concentration.py"], 2),
    ("08", "成本容量税", ["t08_costs.py"], 1), ("09", "延迟和故障", ["t09_execution.py"], 5), ("11", "组合相关", ["t11_portfolio.py"], 1), ("12", "前向测试自检", ["t12_forward.py", "selfcheck"], 1),
    ("20", "真实报价抽样", ["quote_delay.py"], 1), ("30", "冻结清单", ["freeze.py"], 1), ("31", "评分", ["summary.py"], 1), *[(f"4{i}", f"图表 {i}", ["charts.py", str(i)], 1) for i in range(1, 7)],
    ("50", "Excel 和看板", ["export.py"], 1), ("60", "报告和 PDF", ["report.py", "--pdf"], 1), ("70", "完整性检查", ["verify.py"], 1),
]


def main():
    want, force = [a for a in sys.argv[1:] if a != "--force"], "--force" in sys.argv
    DONE.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(exist_ok=True)
    bad = []
    for no, name, cmd, mins in STEPS:
        if want and not any(no == w or no.rstrip("abcd") == w for w in want):
            continue
        if not want and not force and (DONE / no).exists():
            print(no, name, "已跑过，跳过")
            continue
        print(no, name, f"……约 {mins} 分钟", flush=True)
        t = time.time()
        with open(LOG / f"run_{no}.log", "w") as f:
            ok = subprocess.run([sys.executable, *cmd], cwd=S, stdout=f, stderr=subprocess.STDOUT).returncode == 0
        print("   ", "完成" if ok else f"失败，看 logs/run_{no}.log", f"{time.time() - t:.0f} 秒", flush=True)
        (DONE / no).touch() if ok else bad.append(no)
    print("全部完成" if not bad else f"没跑成：{'、'.join(bad)}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
