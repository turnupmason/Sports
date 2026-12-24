"""九乙：两条超跌规则换到各行业。python3 sector_dip.py → results/九乙.csv"""
import json, zipfile

from last_swing import *  # chart、own、french、sh

CB = {k: v["normal"] * 1e-4 for k, v in json.load(open(ROOT / "strategy_research_phase3/configs/cost_model.json"))["bp"].items()}
sys.path.insert(0, str(ROOT / "exec_review/scripts"))
from base import M, days  # noqa


def book_(m, rf, R, cost):
    """R：各行业含息日收益。返回等份篮子扣成本的超额收益、扣掉贝塔后的部分。"""
    out = []
    for s in R:
        c = (1 + R[s].fillna(0)).cumprod()[R[s].first_valid_index():]; g = chart.signals(c); w = (g[chart.CHOSEN[0]] + g[chart.CHOSEN[1]]) / 2
        out.append((w.shift() * (R[s] - rf) - w.diff().abs().shift().fillna(0) * cost[s]).rename(s))
    y = pd.concat(out, axis=1).mean(axis=1).dropna(); mm = m.reindex(y.index); g = y.index.year
    beta = pd.DataFrame({"y": y, "m": mm}).groupby(g).apply(lambda d: d.y.cov(d.m) / d.m.var())
    return y, (y - mm * beta.reindex(g).to_numpy()).dropna()


def ols_t(y, x):
    X = np.c_[np.ones(len(x)), x]; b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    se = np.sqrt(np.linalg.inv(X.T @ X)[0, 0] * (e @ e) / (len(y) - 2)); return b[0] * 252, b[0] / se, b[1]


ff = french("F-F_Research_Data_Factors_daily")
z = zipfile.ZipFile(ROOT / "cache/french_new/12_Industry_Portfolios_daily.zip"); rows = []
for l in z.read(z.namelist()[0]).decode("latin1").splitlines():
    p = l.split(",")
    if len(p) == 13 and len(p[0].strip()) == 8 and p[0].strip().isdigit():
        if rows and p[0].strip() <= rows[-1][0]: break  # 第二张表是等权，不用
        rows.append([p[0].strip(), *map(float, p[1:])])
I = pd.DataFrame(rows).set_index(0); I.index = pd.to_datetime(I.index); I = I.where(I > -99) / 100
J = "XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH IBB XBI IGV".split(); F = {}
for s in J:
    p = M.price(s); c = pd.Series(p["close"], days); F[s] = ((c * p["ratio"] + p["div"]) / c.shift() - 1).where(c.shift() > 0)
    F[s] = F[s][F[s].notna().cumsum() > 0]
F = pd.DataFrame(F); print("行业", I.shape, I.index[0].date(), I.index[-1].date(), "基金最大单日", F.abs().max().round(2).to_dict())
out = []; own_ = {}
for name, R, cost in (("法兰西 12 行业", I["1989":], dict.fromkeys(I, 2e-4)), ("行业基金 15 只", F, CB)):
    y, a = book_(ff.m, ff.rf.reindex(R.index).ffill(), R, cost)
    c = (1 + ff.m + ff.rf).cumprod()["1985":]; g = chart.signals(c); w = (g[chart.CHOSEN[0]] + g[chart.CHOSEN[1]]) / 2; _, big = own(ff["1985":], w)
    for lab, s in ((("1990–2015", slice("1990", "2015")), ("2016–2026", slice("2016", "2026"))) if "法" in name else (("2016–2026", slice("2016", "2026")),)):
        x = a[s]; j = x.index.intersection(big.index); i0, it, b = ols_t(x[j].to_numpy(), big[j].to_numpy()); yy = x.groupby(x.index.year).sum()
        out.append({"哪里": name, "段": lab, "自己多赚每年": x.mean() * 252, "夏普": sh(x), "t": sh(x) * (len(x) / 252) ** .5, "为正年份": (yy > 0).mean(), "和大盘超跌相关": x[j].corr(big[j]), "扣掉大盘超跌后每年": i0, "截距 t": it, "大盘超跌自己每年": big[j].mean() * 252})
t = pd.DataFrame(out); t.to_csv(RES / "九乙.csv", index=False, encoding="utf-8-sig"); print(t.round(3).T.to_string())
