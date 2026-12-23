"""把所有测试并行跑一遍，逐条结果写 results/test_results.csv。约 40 秒。python3 run_tests.py"""
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as X
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
T = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp")
JOBS = [(f"{n}", ["python3", "-m", "pytest", "-q", f"tests/{f}.py", f"--junitxml={T}/{f}.xml"], {}) for n, f in (("成交引擎", "test_fills"), ("前向记录", "test_forward"), ("税", "test_tax"), ("看板算法", "test_dashboard"), ("四种成本", "test_costs"))]
JOBS += [(n, ["python3", "tests/test_risk_review.py", "-v", c], {"PART": p}) for n, c, p in (("风控：第二阶段 40 项", "Again", "_a"), ("风控：第三阶段 16 项", "Old", "_b"), ("风控：这次新加", "Review", "_c"))]
JOBS += [("原始文件没动", ["python3", "originals.py", "verify"], {}), ("第三阶段冻结配置没动", ["python3", "../strategy_research_phase3/configs/frozen.py", "verify"], {})]


def one(j):
    n, cmd, env = j
    t = time.time()
    p = subprocess.run(cmd, cwd=HERE, env=os.environ | env, capture_output=True, text=True)
    xml = next((c.split("=")[1] for c in cmd if c.startswith("--junitxml")), None)
    if xml:
        r = [(n, c.get("name"), "没过" if c.find("failure") is not None or c.find("error") is not None else "跳过" if c.find("skipped") is not None else "过") for c in X.parse(xml).iter("testcase")]
    elif "-v" in cmd:
        r = [(n, a, "过" if b == "ok" else "没过") for a, b in re.findall(r"^(test\S+) \(.*?\)(?:\n.*?)?\s*\.\.\. (\w+)", p.stdout + p.stderr, re.M)]
    else:
        r = [(n, (p.stdout + p.stderr).strip().splitlines()[-1], "过" if p.returncode == 0 else "没过")]
    print(f"{n}：{len(r)} 项，{sum(x[2] == '过' for x in r)} 过，退出码 {p.returncode}，{time.time() - t:.0f} 秒", flush=True)
    if p.returncode:
        print((p.stdout + p.stderr)[-1500:])
    return r, p.returncode


with ThreadPoolExecutor(4) as ex:
    out = list(ex.map(one, JOBS))
d = pd.DataFrame([x for r, _ in out for x in r], columns=["组", "测试", "结果"])
d.to_csv(HERE / "results/test_results.csv", index=False, encoding="utf-8-sig")
print(d.结果.value_counts().to_dict())
sys.exit(any(c for _, c in out))
