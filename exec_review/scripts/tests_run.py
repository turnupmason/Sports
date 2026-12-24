"""跑全部离线测试，每条一行写进 results/测试结果.csv。三份同时跑，约 30 秒。"""
import ast
import subprocess
import xml.etree.ElementTree as ET

import pandas as pd

from base import HERE, ROOT, save

if __name__ == "__main__":
    F = sorted((HERE / "tests").glob("test_*.py"))
    P = [subprocess.Popen(["python3", "-m", "pytest", "-q", str(f), f"--junitxml={ROOT}/cache/{f.stem}.xml"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for f in F]
    rows = []
    for f, p in zip(F, P):
        p.wait()
        D = {n.name: (ast.get_docstring(n) or "").split("\n")[0] for n in ast.parse(f.read_text()).body if isinstance(n, ast.FunctionDef)}
        for t in ET.parse(ROOT / f"cache/{f.stem}.xml").iter("testcase"):
            rows.append({"文件": f.name, "测试": t.get("name"), "查什么": D.get(t.get("name").split("[")[0], ""), "结果": "没过" if t.find("failure") is not None or t.find("error") is not None else "跳过" if t.find("skipped") is not None else "过", "秒": float(t.get("time"))})
    t = save(pd.DataFrame(rows), "测试结果")
    print(t.结果.value_counts().to_string())
    raise SystemExit(int((t.结果 != "过").any()))
