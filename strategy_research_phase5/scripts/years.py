"""在用的规则每年各赚多少：日内、波段、闲钱分开；有没有慢慢变弱。python3 years.py → results/逐年分腿.csv"""
from keep2 import *

T, L = run(bond="IEF", late=True, log=True)
b = T.nav.shift().fillna(MONEY)
x = legs(T, L).div(b, axis=0)
x["波段"] += T.利息 / b
q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
yr = lambda s: (1 + s).groupby(s.index.year).prod() - 1
t = pd.DataFrame({"整套": yr(T.r), "日内": x.日内.groupby(x.index.year).sum(), "波段": x.波段.groupby(x.index.year).sum(), "闲钱": x.闲钱.groupby(x.index.year).sum(), "QQQ": yr(q)})
t["日内为正的月份"] = x.日内.groupby([x.index.year, x.index.month]).sum().gt(0).groupby(level=0).mean()
t.to_csv(RES / "逐年分腿.csv", encoding="utf-8-sig"); print(t.round(3).to_string())
for n in ("日内", "波段"):
    s = x[n]; m = s.resample("ME").sum(); k = np.arange(len(m))
    b1, b0 = np.polyfit(k, m, 1); e = m - b0 - b1 * k
    se = (e.var(ddof=2) / ((k - k.mean()) ** 2).sum()) ** .5
    r = s.rolling(252).sum().dropna()
    print(n, "每月收益随时间的斜率（每年多几个百分点/年）", round(b1 * 144 * 100, 2), "t", round(b1 / se, 2), "｜任意连续 252 天：最差", round(r.min(), 3), "亏的比例", round((r < 0).mean(), 3), "｜连续 126 天亏的比例", round((s.rolling(126).sum().dropna() < 0).mean(), 3))
