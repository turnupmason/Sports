"""登记文件和输入的指纹。先于任何新场景写一次，之后只核对。python3 seal.py write|verify"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT, OUT = HERE.parent, HERE / "config/指纹.json"
IN = [HERE / "config/登记.json", HERE / "下一轮复核指令.md", ROOT / "phase3_review/engine_fix.py", ROOT / "phase3_review/results/main_daily.csv", ROOT / "phase3_review/results/main_orders.parquet", ROOT / "strategy_research_phase3/configs/cost_model.json", ROOT / "cache/long/DGS3MO.csv", ROOT / "cache/long/NASDAQ100.csv",
      *sorted((ROOT / "strategy_research_phase3/checkpoints").glob("*QQ*")), *[ROOT / f"strategy_research_phase3/checkpoints/px_{s}.npz" for s in ("SGOV", "SPY", "IEF")], ROOT / "cache/us/BIL.pkl"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

if __name__ == "__main__":
    now = {str(p.relative_to(ROOT)): sha(p) for p in IN if p.exists()}
    if sys.argv[1] == "write":
        assert not OUT.exists(), "已经写过，不许覆盖"
        OUT.write_text(json.dumps(now, ensure_ascii=False, indent=1))
        print(len(now), "个文件，登记指纹", now["exec_review/config/登记.json"][:16])
    else:
        old = json.loads(OUT.read_text())
        bad = [k for k in old if old[k] != now.get(k)]
        sys.exit(f"变了：{bad}" if bad else print(len(old), "个输入一个没变"))
