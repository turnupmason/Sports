"""未：“每年都赚”这个筛法有没有用。指标大网的日内规则，每日净收益现成。python3 every_year.py → results/未_*.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = Path(__file__).resolve().parents[1] / "results"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P = []
for s in ("QQQ", "SPY", "IWM", "DIA"):
    for k in (5, 15, 30):
        x = pd.read_parquet(ROOT / f"cache/sweep/{s}_{k}.parquet").astype("float32")
        x.index = pd.DatetimeIndex(x.index).tz_localize(None)
        x = x.loc[:, (x != 0).mean() >= .3]
        P.append(x.add_prefix(f"{s} {k}分 "))
X = pd.concat(P, axis=1).fillna(0)
yr = X.groupby(X.index.year).sum()  # 单利，占净值
print("规则", X.shape[1], "天", len(X), "年", list(yr.index))
a, b = yr.loc[2016:2021], yr.loc[2022:2026]
n = (a > 0).sum()
sr = lambda z: z.mean() / z.std() * 252 ** .5
s1, s2 = sr(X[:"2021"]), sr(X["2022":])
g = pd.DataFrame({"前六年几年为正": n, "后五年每年": b.mean(), "后五年几年为正": (b > 0).sum(), "后五年夏普": s2, "前六年夏普": s1})
t1 = g.groupby("前六年几年为正").agg(条数=("后五年每年", "size"), 前六年夏普=("前六年夏普", "mean"), 后五年每年=("后五年每年", "mean"), 后五年夏普=("后五年夏普", "mean"), 后五年合计为正=("后五年每年", lambda z: (z > 0).mean()), 后五年年年为正=("后五年几年为正", lambda z: (z == 5).mean()))
t1.to_csv(RES / "未_分组.csv", encoding="utf-8-sig"); print(t1.round(4).to_string())
# 11 年全为正：实际几条，运气该有几条。用“顺、反”成对的多空规则拆出毛收益和成本
all_ = (yr > 0).all()
c = [k for k in X if k.endswith("|顺|多空") and k.replace("|顺|", "|反|") in X]
F, R = X[c].to_numpy(), X[[k.replace("|顺|", "|反|") for k in c]].to_numpy()
G, C = (F - R) / 2, -(F + R) / 2
mon = pd.factorize(X.index.strftime("%Y%m"))[0]; ym = pd.Series(X.index.year).groupby(mon).first().to_numpy()
S = lambda Z: np.add.reduceat(Z, np.r_[0, np.flatnonzero(np.diff(mon)) + 1], axis=0)
Gm, Cm = S(G), S(C); y0 = np.r_[0, np.flatnonzero(np.diff(ym)) + 1]; Cy = np.add.reduceat(Cm, y0, axis=0)
def count(sign):
    gy = np.add.reduceat(Gm * sign[:, None], y0, axis=0)
    return ((gy - Cy > 0).all(0) | (-gy - Cy > 0).all(0)).sum(), max((gy - Cy > 0).sum(0).max(), (-gy - Cy > 0).sum(0).max())
rng = np.random.default_rng(20261225)
real = count(np.ones(len(Gm)))
null = np.array([count(rng.choice([-1.0, 1.0], len(Gm))) for _ in range(500)])
print("成对规则", len(c), "｜11 年全为正：实际", real[0], "条；纯运气平均", null[:, 0].mean(), "，95% 分位", np.quantile(null[:, 0], .95), "，至少有一条的机会", (null[:, 0] > 0).mean(), "｜最多几年为正：实际", real[1], "运气", np.bincount(null[:, 1]).tolist())
print("全部口径里 11 年全为正的：", int(all_.sum())); w = [k for k in X if all_[k]]
if w: print(pd.DataFrame({"夏普": sr(X[w]), "每年": yr[w].mean(), "最差一年": yr[w].min()}).sort_values("夏普", ascending=False).head(25).round(3).to_string())
# 照着做：每年初把以前每年都为正的等权拿一年
out = []
for y in range(2019, 2027):
    k = (yr.loc[:y - 1] > 0).all(); z = X.loc[str(y), k[k].index]
    out.append(z.mean(axis=1) if z.shape[1] else pd.Series(0.0, X.loc[str(y)].index)); print(y, "选中", int(k.sum()), "这一年", round(out[-1].sum(), 4))
o = pd.concat(out); print("照着做 2019–2026：夏普", round(sr(o), 2), "每年", round(o.mean() * 252, 4))
pd.DataFrame([{"成对规则": len(c), "实际": real[0], "运气平均": null[:, 0].mean(), "运气95%": np.quantile(null[:, 0], .95), "照着做夏普": sr(o)}]).to_csv(RES / "未_运气.csv", index=False, encoding="utf-8-sig")
