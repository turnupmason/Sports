"""波段四条自己：扣掉跟大盘涨跌的部分，挑选段和没看过的年份各多赚多少。python3 keep3.py → results/寅_波段四条.csv"""
from keep import *

z, raw = daily()
rows = []
c = series("NASDAQ100"); cash = series("DGS3MO").reindex(c.index, method="ffill").fillna(5) / 100 / 252
m = (c.pct_change() - cash)["1987":]
W = {**{k: raw[k] for k in chart.CHOSEN}, "四条平均": raw[chart.CHOSEN].mean(axis=1)}
for k, x in W.items():
    for n, s in {"挑选段 1987–2010": slice("1987", "2010"), "没看过 2011–2026": slice("2011", "2026"), "其中 2011–2015": slice("2011", "2015"), "其中 2016–2026": slice("2016", "2026")}.items():
        y, b = x[s], m[s]
        beta = y.cov(b) / b.var(); a = y - beta * b
        rows.append({"规则": k, "段": n, "原样夏普": sh(y), "对大盘贝塔": beta, "自己多赚每年（1 倍）": a.mean() * 252, "自己的夏普": sh(a), "t": sh(a) * (len(a) / 252) ** .5})
t = pd.DataFrame(rows); t.to_csv(Path(__file__).resolve().parents[1] / "results/寅_波段四条.csv", index=False, encoding="utf-8-sig")
print(t.round(3).to_string())
