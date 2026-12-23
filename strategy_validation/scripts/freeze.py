"""冻结清单：代码、数据、环境的版本和哈希。"""
import hashlib
import json
import platform
import subprocess
from datetime import date
from importlib.metadata import version

import engine as E

sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
git = lambda *a: subprocess.run(["git", *a], cwd=E.ROOT, capture_output=True, text=True).stdout.strip()
F = E.HERE / "frozen_strategy"
data = [*(E.ROOT / "cache/us").glob("raw_QQQ.csv"), E.ROOT / "cache/us/div_QQQ.csv", E.ROOT / "cache/us/QQQ.pkl", E.ROOT / "cache/us/TQQQ.pkl", E.ROOT / "cache/long/NASDAQ100.csv", E.ROOT / "cache/long/DGS3MO.csv", E.ROOT / "cache/us/day_BIL.pkl"]
out = {"审计日期": str(date(2026, 12, 23)), "数据区间": "2016-02-01 至 2026-12-22（QQQ 分钟线）；纳指 100 日线 1986 起", "策略提交": git("log", "-1", "--format=%H", "--", "daybot.py"), "标准冻结提交": git("log", "--diff-filter=A", "--format=%h", "-1", "--", "strategy_validation/configs/config.json"), "代码哈希": {f.name: sha(f) for f in sorted(F.glob("*.py"))}, "数据哈希": {f.name: sha(f) for f in data if f.exists()}, "环境": {"系统": platform.platform(), "Python": platform.python_version()} | {k: version(k) for k in ("numpy", "pandas", "scipy", "numba", "matplotlib", "pyarrow", "openpyxl", "plotly", "markdown")}}
(F / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False)[:600])
