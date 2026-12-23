"""我们自己的综合策略：日内（day.py 噪音区突破，QQQ，最多 2 倍）加波段（chart.py 过线四条平均，最多 1 倍），闲钱算三个月国债利息。daybot.py 跑的就是这个。
python combo.py"""
import numpy as np
import pandas as pd

import chart
import day
from options import series


def legs(bp=0.5):
    """每天收益：日内、波段（都已扣成本）、纳指、现金。bp：日内每边成本，波段按两倍算。"""
    q = series("NASDAQ100")
    cash = series("DGS3MO").reindex(q.index, method="ffill") / 100 / 252
    s, move = chart.signals(q), q.pct_change()
    w = sum(s[k] for k in chart.CHOSEN) / 4
    d = day.Day("QQQ", "2015-12-01", "2027-01-01")
    size = np.nan_to_num(np.minimum(0.02 / d.vol, 2.0))[:, None]
    fast, _ = d.result(day.rules(d)["噪音区突破 30分"] * size, bp * 1e-4)
    out = pd.DataFrame({"波段": w.shift() * (move - cash) - w.diff().abs().shift() * 2 * bp * 1e-4, "纳指": move - cash, "现金": cash})
    out = out[out.index >= "2016-02-01"].dropna()
    return out.assign(日内=fast.reindex(out.index).fillna(0))


def grade(x, cash):
    e = (1 + x).cumprod()
    return {"年化": e.iloc[-1] ** (252 / len(x)) - 1, "波动": x.std() * 252 ** 0.5, "夏普": (x - cash).mean() / x.std() * 252 ** 0.5, "最大回撤": (1 - e / e.cummax()).max()}


if __name__ == "__main__":
    for bp in (0.5, 1, 2):
        z = legs(bp)
        mixes = {"综合": z.日内 + z.波段 + z.现金, "只做日内": z.日内 + z.现金, "只做波段": z.波段 + z.现金, "一直拿纳指": z.纳指 + z.现金}
        for a, b in (("2016", "2021"), ("2022", "2026")):
            print(f"\n日内每边 {bp}bp，{a}–{b}\n" + pd.DataFrame({k: grade(x[a:b], z.现金[a:b]) for k, x in mixes.items()}).T.round(3).to_string())
        if bp == 1:
            year = pd.DataFrame({k: (1 + mixes[k]).groupby(z.index.year).prod() - 1 for k in ("综合", "一直拿纳指")})
            print("\n每年\n" + year.T.round(3).to_string())
