"""公共部分：先 import 它。E 是可执行性引擎 engine_x；旧引擎叫 F0（phase3_review/engine_fix）。"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "cache/numba_exec")
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE / "scripts"), str(ROOT / "phase3_review")]
import boot  # noqa  旧复核的公共部分（原目录只读）
import engine_x as E  # noqa
from boot import M  # noqa

F0 = boot.E
REG = json.loads((HERE / "config/登记.json").read_text())
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
FULL, END, SEED, MONEY = *REG["区间"]["全程"], REG["种子"], REG["本金"]
Q = {"QQQ": ("QQQ", "QQQM", 1.0, 1.0)}
RUN = {"B+": dict(legs=E.FIRST), "A2": dict(legs=E.FIRST, thr=.4), "七成A2": dict(legs=E.FIRST, thr=.4, f=[.7]), "A2用QQQ": dict(legs=Q, thr=.4)}
VS = list(RUN)
DAY = lambda v: "QQQ" if v == "A2用QQQ" else "TQQQ"
days, half, _ = M.cal()
K = np.asarray((days >= FULL) & (days <= END))
rf = M.riskfree()
BP = E.measured() | {"BIL": E.measured()["SGOV"]}  # shortcut: BIL 没有自己的报价成本，借 SGOV 的；BIL 只在 2d 一列用到
_px = E.px


def px(s):  # BIL 只在这里用到；算出来的价存自己的缓存，不写进原目录
    if s == "BIL" and s not in E._px:
        f = ROOT / "cache/us/exec/px_BIL.npz"
        if not f.exists():
            t = M.table(s, raw=True)  # 本来就是当天真实价；并股那天股数跟着变
            np.savez(f, o=t["o"], c=t["c"], v=t["v"], close=t["close"], div=t["div"], ratio=np.r_[1, t["f"][:-1] / t["f"][1:]])
        E._px[s] = dict(np.load(f))
    return _px(s)


E.px = px


def play(v, bp=None, **o):
    a = E.run(["QQQ"], bp=bp or BP, **RUN[v] | o)
    return (*a, a[0].attrs.pop("分钟")) if o.get("keep") else a  # keep：最后多返回一份每分钟净值


def intraday_dd(lo, hi_in, dd_in, c, start):
    """逐分钟回撤，由每天的（最低、当天内最大跌幅、最高）合成，和逐分钟算完全一样。返回每天看到的最深回撤。"""
    pk = np.r_[start, np.maximum.accumulate(np.maximum(np.maximum(hi_in, c), start))[:-1]]
    return np.maximum(1 - lo / pk, dd_in)


def line(T, m0=MONEY):
    """登记文件里的输出字段。盘中回撤用引擎每分钟的净值。"""
    s = E.stats(T.r, T)
    y = lambda a: (1 + T.r[T.index.year == int(a)]).prod() - 1 if (T.index.year == int(a)).any() else np.nan
    n0 = T.nav.shift().fillna(m0)
    return {"年化": s["年化"], "波动": s["波动"], "夏普": s["夏普"], "收盘回撤": s["回撤"], "盘中回撤": s["盘中回撤"], "最差一天": T.r.min(), "2018": y("2018"), "2020": y("2020"), "2022": y("2022"), "2026": y("2026"),
            "实际有空仓的天数": int((T.有空仓的分钟 > 0).sum()), "空头毛利合计（占前一日净值）": (T.空头毛利 / n0).sum(), "最大等效倍": T.最大等效倍.max(), "最大保证金占用": T.最大保证金倍.max(), "终值": T.nav.iloc[-1]}


def save(df, name, index=False):
    df.to_csv(OUT / f"{name}.csv", index=index, encoding="utf-8-sig")
    return df


@lru_cache(None)
def quotes():
    """旧复核和这次补取的报价合在一起。"""
    a = [pd.read_csv(p) for p in (boot.M.US / "phase3_review_quotes.csv", boot.M.US / "exec/quotes.csv")]
    return pd.concat(a).drop_duplicates("键", keep="last")
