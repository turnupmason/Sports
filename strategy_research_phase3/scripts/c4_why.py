"""阶段三：什么样的标的适合这套规则。只作事后解释，不拿来挑标的。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Engine"), str(HERE / "scripts")]
import engine3 as E  # noqa
import market as M  # noqa
from market import GROUP, RAW, SYMS, TECH  # noqa
from c3_general import holm  # noqa

days, half, _ = M.cal()


def feats(s):
    st = M.start_of(s)
    k = np.asarray(days >= max(st, "2016-04-01")) & ~half
    p = E.px(s)
    c, o, v = p["c"][k], p["o"][k], p["v"][k]
    o0 = pd.DataFrame(o[:, :10]).bfill(axis=1).to_numpy()[:, 0]
    o0 = np.where(np.isnan(o0), c[:, 0], o0)
    r = c[:, 29::30] / np.c_[o0, c[:, 29:-30:30]] - 1  # 13 段半小时
    d = c[:, -1] / o0 - 1
    prev = np.r_[np.nan, (p["close"][k])[:-1]] / p["ratio"][k]
    gap = o0 / prev - 1
    path = np.abs(r).sum(1)
    vw = np.cumsum(c * v, 1) / np.maximum(np.cumsum(v, 1), 1)
    side = np.sign(c - vw)[:, 30::5]
    b = M.signals(s)["base"][k]
    fut = c[:, np.minimum(M.DEC + 60, 389)] / c[:, M.DEC] - 1
    m30 = b[:, :-12] != 0
    hit = (np.sign(b) * fut)[:, :-12][m30]
    x = E.hold(s)[st:]
    q = E.hold("QQQ")[st:]
    spy = E.hold("SPY")[st:]
    aw = np.nanmean([np.corrcoef(r[:, j], r[:, j + 1])[0, 1] for j in range(12)])
    late = np.corrcoef(c[:, 329] / o0 - 1, c[:, 389] / c[:, 329] - 1)[0, 1]
    return {"年波动": x.std() * 252 ** .5, "日内波动": np.nanstd(d) * 252 ** .5, "隔夜波动": np.nanstd(gap) * 252 ** .5, "日收益自相关": x.autocorr(), "半小时自相关": aw, "上午到尾盘延续": late, "日内趋势效率": np.nanmean(np.abs(d) / np.maximum(path, 1e-9)), "日内方差比（全天÷13段）": np.nanvar(d) / np.nansum(np.nanvar(r, 0)), "突破后1小时延续率": (hit > 0).mean(), "突破后1小时平均bp": hit.mean() * 1e4, "一天穿均价次数": (np.diff(side, axis=1) != 0).sum(1).mean(), "平均跳空": np.nanmean(np.abs(gap)), "日成交额对数": np.log(np.median((c * v).sum(1))), "长期年化": E.stats(x)["年化"], "长期夏普": E.stats(x)["夏普"], "偏度": x.skew(), "峰度": x.kurt(), "对标普贝塔": np.cov(x, spy)[0, 1] / spy.var(), "和QQQ相关": x.corr(q), "报价成本bp": E.measured()[s][0], "报价成本÷日波动": E.measured()[s][0] / (x.std() * 1e4)}


F = pd.DataFrame({s: feats(s) for s in SYMS}).T
T = pd.read_csv(RAW / "c2_transfer.csv")
m, z = T[T.成本 == "主"].set_index(["标的", "版本"]), T[T.成本 == "0bp"].set_index(["标的", "版本"])
Y = pd.DataFrame({"日内零成本年化": z.年化.xs("T04", level="版本"), "日内净夏普": m.夏普.xs("T04", level="版本"), "波段阿尔法": m.阿尔法.xs("T08", level="版本"), "整套夏普": m.夏普.xs("T15", level="版本"), "整套比长期持有夏普高多少": m.夏普.xs("T15", level="版本") - m.夏普.xs("T01", level="版本"), "A2改善夏普": m.夏普.xs("T14", level="版本") - m.夏普.xs("T13", level="版本"), "整套回撤": m.回撤.xs("T15", level="版本"), "盈亏平衡成本bp": m.盈亏平衡成本bp.xs("T04", level="版本")}).reindex(SYMS)
F.join(Y).assign(类别=[GROUP[s] for s in SYMS]).to_csv(RAW / "c4_features.csv", encoding="utf-8-sig")
g = np.random.default_rng(M.SEED)
lab = np.array([GROUP[s] for s in SYMS])
gs = list(dict.fromkeys(lab))
from scipy.stats import rankdata
Z = np.c_[F.to_numpy(float), Y.to_numpy(float)]
nf = F.shape[1]
bs = np.full((2000, nf, Y.shape[1]), np.nan)
with np.errstate(all="ignore"):
    for j in range(2000):  # 按类别整块重抽：同类标的不算独立证据
        i = np.concatenate([np.flatnonzero(lab == k) for k in g.choice(gs, len(gs))])
        bs[j] = np.corrcoef(rankdata(Z[i], axis=0), rowvar=False)[:nf, nf:]
nt = ~np.isin(SYMS, TECH)
out = []
for v, y in enumerate(Y):
    for u, x in enumerate(F):
        r, p = spearmanr(Z[:, u], Z[:, nf + v])
        out.append({"结果": y, "特征": x, "秩相关": r, "普通p（当成独立，偏乐观）": p, "按类别重抽低": np.nanquantile(bs[:, u, v], .025), "按类别重抽高": np.nanquantile(bs[:, u, v], .975), "去掉科技组后": spearmanr(Z[nt, u], Z[nt, nf + v])[0]})
o = pd.DataFrame(out)
o["Holm p"] = holm(o["普通p（当成独立，偏乐观）"])
o["站得住"] = (o["按类别重抽低"] * o["按类别重抽高"] > 0) & (o["Holm p"] < .05) & (np.sign(o["去掉科技组后"]) == np.sign(o.秩相关)) & (o["去掉科技组后"].abs() > .3)
o.to_csv(RAW / "c4_links.csv", index=False, encoding="utf-8-sig")
print(o[o.站得住].round(3).to_string())
print(o[o.结果 == "日内零成本年化"].sort_values("秩相关").round(2).to_string())
# 赚的钱落在什么日子：按标普当天涨跌、按 VIX
D = pd.read_parquet(RAW / "c2_daily.parquet").astype(float)
spy = E.hold("SPY").reindex(D.index)
bins = pd.cut(spy, [-1, -.03, -.015, 0, .015, .03, 1], labels=["标普跌3%以上", "跌1.5–3%", "跌0–1.5%", "涨0–1.5%", "涨1.5–3%", "涨3%以上"])
pd.DataFrame({f"{v} {s}": D[f"{s}|{v}"].groupby(bins, observed=True).mean() * 1e4 for v in ("T04", "T08", "T15") for s in SYMS}).T.to_csv(RAW / "c4_by_market.csv", encoding="utf-8-sig")
