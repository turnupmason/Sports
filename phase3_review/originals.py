"""原始结果指纹：开工前写一次，收工时核对。python3 originals.py write|verify"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("config") / "originals_sha256.json"
YES = OUT.with_name("approved_changes.json")  # 用户同意改过的文件：只认登记的那一版
SKIP = {"__pycache__", "checkpoints", ".pytest_cache", "records", "reports"}  # records、reports 是前向账，每个交易日会正常增加


def now():
    f = [p for d in ("strategy_validation", "strategy_research_phase2", "strategy_research_phase3") for p in (ROOT / d).rglob("*")] + [ROOT / "daybot.py", ROOT / "test_fx.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(f) if p.is_file() and not SKIP & set(p.parts) and p.suffix != ".zip"}


if __name__ == "__main__":
    if sys.argv[1] == "write":
        assert not OUT.exists(), "已经写过，不许覆盖"
        OUT.write_text(json.dumps(now(), ensure_ascii=False, indent=0))
        print(len(now()), "个文件")
    else:
        yes, b = json.loads(YES.read_text())["文件"], now()
        a = json.loads(OUT.read_text()) | yes
        bad = [k for k in a if a[k] != b.get(k)] + [k for k in b if k not in a]
        sys.exit(f"原始文件变了：{bad}" if bad else print(len(a) - len(yes), "个原始文件一个没变；", len(yes), "个经用户同意改过，和登记的一致"))
