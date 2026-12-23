"""把每只的行情和信号整理好存盘（两路并行）。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Engine"))
import market as M  # noqa


def go(s):
    M.price(s)
    if s in M.GROUP:
        M.signals(s)
    return s


if __name__ == "__main__":
    import pandas as pd
    want = M.SYMS + [s for v in M.UNI["leveraged"].values() for s in v] + ["QQQM", "SGOV"]
    ok = [s for s in want if s in M.PROXY or ((M.US / f"{s}.pkl").exists() and not (M.CK / f"px_{s}.npz").exists() and str(pd.read_pickle(M.US / f"{s}.pkl").index[-1].date()) == "2026-12-22")]
    with ProcessPoolExecutor(2) as p:
        print(*p.map(go, ok))
