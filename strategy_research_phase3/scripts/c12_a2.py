"""阶段四：A2 专项。阈值敏感性（不选最好的，只看平不平）；省成本占多少；少做掉的是什么单；突破日还剩多少。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SYMS  # noqa

THR = (0.0, .25, .4, .6, .75, .95)
NO = dict(swing=False, bills=False)


def one(s):
    st, bp, f = M.start_of(s.strip("!")), E.measured(), M.riskfree()
    sh = lambda r: (r - f.reindex(r.index)).mean() / r.std() * 252 ** .5
    rows, out = [], {}
    legs = E.FIRST if s == "QQQ!" else {}
    k = s.strip("!")
    for t in THR:
        a = E.run([k], bills=False, thr=t, start=st, bp=bp, legs=legs)[0]
        z = E.run([k], bills=False, thr=t, start=st, bp=0.0, fee=0.0, legs=legs)[0]
        q = E.stats(a.r, a)
        rows.append({"标的": s, "类别": GROUP[k], "阈值": t, "年化": q["年化"], "夏普": q["夏普"], "回撤": q["回撤"], "换手": q["换手"], "成本年": q["成本年"], "零成本年化": E.stats(z.r)["年化"], "零成本夏普": sh(z.r)})
    # 只看日内：六份和 A2 按同样的价比
    a, pa, La = E.run([k], start=st, bp=bp, log=True, legs=legs, **NO)
    b, pb, Lb = E.run([k], start=st, bp=bp, log=True, thr=.4, legs=legs, **NO)
    n = lambda T: T.nav.shift().fillna(1e4)
    x, y = pa[:, 0, 0] / n(a).to_numpy(), pb[:, 0, 0] / n(b).to_numpy()
    p = E.px(k)
    ix = M.cal()[0].get_indexer(a.index)
    c = p["c"][ix]
    move = np.abs(c[:, 389] / c[:, 0] - 1)
    ok = np.isfinite(move) & ~M.cal()[1][ix]
    trend = ok & (move >= np.nanquantile(move[ok], .9))
    flat = ok & (move <= np.nanquantile(move[ok], .5))
    # 错信号：开进去后当天亏着（毛利<0）全部退出的一段
    from c2_transfer import pieces
    u, v = pieces(La, 0), pieces(Lb, 0)
    bad = lambda q: (q.毛利 < 0).mean()
    yrs = len(a) / 252
    r = {"标的": s, "类别": GROUP[k], "六份单子/年": len(La) / yrs, "A2单子/年": len(Lb) / yrs, "单子少了": 1 - len(Lb) / len(La), "换手少了": 1 - (b.日内成交额 / n(b)).sum() / (a.日内成交额 / n(a)).sum(), "六份段数/年": len(u) / yrs, "A2段数/年": len(v) / yrs, "六份亏钱段比例": bad(u), "A2亏钱段比例": bad(v), "六份亏钱段/年": (u.毛利 < 0).sum() / yrs, "A2亏钱段/年": (v.毛利 < 0).sum() / yrs,
         "六份毛利/年": x.sum() / yrs, "A2毛利/年": y.sum() / yrs, "大走势日（前10%）六份毛利/年": x[trend].sum() / yrs, "大走势日A2毛利/年": y[trend].sum() / yrs, "平静日（后50%）六份毛利/年": x[flat].sum() / yrs, "平静日A2毛利/年": y[flat].sum() / yrs, "六份成本/年": pa[:, 0, 2].__truediv__(n(a).to_numpy()).sum() / yrs, "A2成本/年": pb[:, 0, 2].__truediv__(n(b).to_numpy()).sum() / yrs, "日收益相关": np.corrcoef(a.r, b.r)[0, 1], "做了日内的天 六份": (La.groupby("日期").size() > 0).sum() / len(a), "做了日内的天 A2": (Lb.groupby("日期").size() > 0).sum() / len(b)}
    r["大走势日留住"] = r["大走势日A2毛利/年"] / r["大走势日（前10%）六份毛利/年"] if r["大走势日（前10%）六份毛利/年"] > 0 else np.nan
    r["夏普改善"] = rows[2]["夏普"] - rows[0]["夏普"]
    r["零成本下夏普改善"] = rows[2]["零成本夏普"] - rows[0]["零成本夏普"]
    r["年化改善"] = rows[2]["年化"] - rows[0]["年化"]
    r["其中省下的成本"] = rows[0]["成本年"] - rows[2]["成本年"]
    r["其中毛利变化"] = r["年化改善"] - r["其中省下的成本"]
    return rows, r


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        o = list(p.map(one, SYMS + ["QQQ!"]))
    t = pd.DataFrame([x for a, _ in o for x in a])
    base = t[t.阈值 == 0].set_index("标的")
    t["夏普差"] = t.夏普 - t.标的.map(base.夏普)
    t["年化差"] = t.年化 - t.标的.map(base.年化)
    t["零成本夏普差"] = t.零成本夏普 - t.标的.map(base.零成本夏普)
    t.to_csv(RAW / "c12_thresholds.csv", index=False, encoding="utf-8-sig")
    m = pd.DataFrame([b for _, b in o])
    m.to_csv(RAW / "c12_mechanism.csv", index=False, encoding="utf-8-sig")
    g = t[t.标的 != "QQQ!"]
    print(g.groupby("阈值")[["夏普差", "零成本夏普差", "年化差", "换手"]].agg(["mean", "median"]).round(3).to_string())
    print(g[g.标的 != "QQQ"].groupby("阈值").夏普差.apply(lambda x: (x > 0).mean()).round(2).to_string())
    print(m.round(3).to_string())
