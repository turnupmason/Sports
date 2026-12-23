"""冻结清单：B+、A2、第一二阶段关键文件的 SHA-256。python3 configs/frozen.py 写；verify 参数只核对。"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("frozen_hashes.json")
A, B = ROOT / "strategy_validation", ROOT / "strategy_research_phase2"
files = [*sorted((A / "frozen_strategy").glob("*.*")), *sorted((A / "scripts").glob("*.py")), *sorted((B / "scripts").glob("*.py")), *sorted((B / "configs").glob("*")), B / "Experiment_Registry.csv", B / "Risk_Management/daybot_v3.py", B / "Risk_Management/risk_config.json", B / "Forward_Testing/forward.py", B / "Forward_Testing/forward_config.json", *sorted((B / "Raw_Results").glob("*"))]
got = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}
if "verify" in sys.argv:
    old = json.loads(OUT.read_text())
    bad = [k for k in old if got.get(k) != old[k]]
    sys.exit(f"改动过：{bad}" if bad else print(f"{len(old)} 个冻结文件都没变"))
OUT.write_text(json.dumps(got, indent=1, ensure_ascii=False))
print(len(got))
