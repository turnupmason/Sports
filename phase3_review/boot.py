"""所有复核脚本先 import 它：把第三阶段脚本里的 engine3 换成修正版，把它们的输出位置换到 results/，原目录只读。"""
import json
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P3 = ROOT / "strategy_research_phase3"
sys.dont_write_bytecode = True
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "cache/numba_review"))  # 编译缓存也不写进原目录
sys.path[:0] = [str(HERE), str(P3 / "Engine"), str(P3 / "scripts")]
import engine_fix as E  # noqa
import market as M  # noqa

RAW3, OUT = P3 / "Raw_Results", HERE / "results"
CFG = json.loads((HERE / "config/review.json").read_text())
OUT.mkdir(exist_ok=True)
sys.modules["engine3"] = E  # 之后 import c6_portfolio、c2_transfer 等，用的都是修正版引擎
M.RAW = OUT  # 它们读写的 Raw_Results 换成 results/
SEED, (FULL, COMMON, CROSS) = CFG["种子"], CFG["区间"].values()



def original():
    """没改过的 engine3，用来对照。"""
    if "engine3_original" not in sys.modules:
        spec = spec_from_file_location("engine3_original", P3 / "Engine/engine3.py")
        sys.modules["engine3_original"] = m = module_from_spec(spec)
        spec.loader.exec_module(m)
    return sys.modules["engine3_original"]


def save(df, name, index=False):
    df.to_csv(OUT / f"{name}.csv", index=index, encoding="utf-8-sig")
    return df
