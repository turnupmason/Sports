"""用全部数据训练实盘模型，导出成 MT5 能编译的 Model.mqh。python export.py fit 之后 python export.py write"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import fast
import minute

OUT = Path(__file__).parent / "Model.mqh"


def fit(h):
    x, y = np.load(fast.DIR / "x.npy", mmap_mode="r"), pd.read_pickle(fast.DIR / "info.pkl")[f"y{h}"].to_numpy()
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(x[:, 9]))
    rows = rows[np.random.default_rng(0).random(len(rows)) < 0.2]
    with open(fast.DIR / f"live_{h}.pkl", "wb") as f:
        pickle.dump(fast.model().fit(np.asarray(x[rows]), y[rows]), f)


def live():
    return {h: pickle.load(open(fast.DIR / f"live_{h}.pkl", "rb")) for h in fast.AHEAD}


def flat(tree):
    """节点按先左后右排开：左孩子就是下一个，skip 是右孩子离自己多远；feature=255 表示叶子。"""
    nodes, out = tree.nodes, []

    def walk(i):
        n, at = nodes[i], len(out)
        if n["is_leaf"]:
            out.append([255, float(n["value"]), 0])
            return
        out.append([int(n["feature_idx"]), float(n["num_threshold"]), 0])
        walk(n["left"])
        out[at][2] = len(out) - at
        walk(n["right"])
    walk(0)
    return out


def write():
    feature, value, skip, start, base = [], [], [], [], []
    for m in live().values():
        base.append(float(m._baseline_prediction.ravel()[0]))
        for (tree,) in m._predictors:
            start.append(len(feature))
            for f, v, s in flat(tree):
                feature.append(f)
                value.append(repr(v))
                skip.append(s)
    split = np.linalg.pinv(np.array([[(n[:3] == c) - (n[3:] == c) + 0.0 for c in fast.CURRENCIES] for n in minute.PAIRS]))
    rows = lambda a: ",\n".join(",".join(map(str, a[i:i + 40])) for i in range(0, len(a), 40))
    OUT.write_text(f"""// export.py 自动生成，不要手改。{len(fast.AHEAD)} 个模型，每个 {len(start) // len(fast.AHEAD)} 棵树。
#define MODELS {len(fast.AHEAD)}
#define TREES {len(start) // len(fast.AHEAD)}
const double BASE[{len(base)}] = {{{rows(base)}}};
const double SPLIT[{split.shape[0]}][{split.shape[1]}] = {{{",".join("{" + ",".join(repr(float(v)) for v in r) + "}" for r in split)}}};
const int START[{len(start)}] = {{{rows(start)}}};
const uchar FEATURE[{len(feature)}] = {{{rows(feature)}}};
const ushort SKIP[{len(skip)}] = {{{rows(skip)}}};
const double VALUE[{len(value)}] = {{{rows(value)}}};
""")
    print(len(feature), "个节点", OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(fit, fast.AHEAD))
    write()
