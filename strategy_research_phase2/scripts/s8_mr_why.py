"""日内均值回归为什么不赚：离均价线越远，后面到底回来多少？只做归因，不拿来挑参数。QQQ 自己的真实价，进出都用下一分钟开盘。"""
import numpy as np
import pandas as pd

import ev
from ev import RAW
from sig2 import Feat

desk = ev.Desk()
s, mk, F = desk.s, desk.s.mk, Feat(desk.s)
o = desk.D["QQQ"]["o"]
ok = np.asarray((desk.days >= ev.START) & (desk.days <= ev.END) & s.full)
at = np.arange(35, 325, 10)
c, z = mk.c[:, at], F.noise[:, at]
dev = (c / mk.vwap[:, at] - 1) / z
inside = (c < F.hi * (1 + z)) & (c > F.lo * (1 - z))
er = F.er[:, at]
chop = (F.cross[:, at] >= 4) & (er < pd.DataFrame(er).expanding(60).median().shift().to_numpy())
rows = {}
for lab, m0 in (("噪音区里面、全部", inside), ("噪音区里面、震荡（穿越4次以上且效率低）", inside & chop), ("噪音区外面（突破那边）", ~inside)):
    for a, b in ((0, .25), (.25, .5), (.5, .75), (.75, 1), (1, 9)):
        m = m0 & (abs(dev) > a) & (abs(dev) <= b) & ok[:, None]
        i, j = np.nonzero(m)
        if len(i) < 200:
            continue
        r = {"次数": len(i)}
        for h in (5, 15, 30, 60):
            g = -np.sign(dev[i, j]) * (o[i, at[j] + 1 + h] / o[i, at[j] + 1] - 1) * 1e4
            d = pd.Series(g).groupby(i).sum()  # 按天合计；按天取平均会偏向很快就回来的日子
            r |= {f"反着做、拿{h}分钟 毛bp": g.mean(), f"t（{h}分）": d.mean() / d.std() * len(d) ** .5}
        rows[lab, f"偏离均价线 {a}–{b if b < 9 else '以上'} 个噪音宽"] = r
t = pd.DataFrame(rows).T
t.to_csv(RAW / "s8_mr_why.csv", encoding="utf-8-sig")
print(t.round(2).to_string())
