"""第七批：QQQ 打底＋日内，税后和一直拿 QQQ 比。python3 beat.py → results/七.csv、七_逐年.csv、七_长历史.csv"""
from acct import *
from acct import line as L_
from first import cagr
from keep2 import legs
from second import five, taxed
sys.path.insert(0, str(ROOT))
import chart
from options import series

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
ndx = series("NASDAQ100")


def line10(c, at=None):
    """每月最后一个交易日定：价在最近 10 个月月末价平均之上才拿。返回每天收盘后的份量。"""
    last = c.groupby([c.index.year, c.index.month]).transform(lambda x: x.index[-1] == x.index) if False else pd.Series(c.index.to_period("M"), c.index).ne(pd.Series(c.index.to_period("M"), c.index).shift(-1))
    m = c[last]
    on = (m > m.rolling(10).mean()).where(m.rolling(10).mean().notna()) * 1.0
    return on.reindex(c.index).ffill()


if __name__ == "__main__":
    on = line10(ndx).reindex(days).ffill()  # 用当天收盘代替 15:51 的价，下面另核对差几天
    kw = dict(bond="IEF", late=True)
    V = {"一直拿 QQQ": dict(share=1.0, tilt=0.0), "新组合 G": {}, "G 放大 1.5 倍": dict(s=1.5), "七甲 QQQ 打底＋日内": dict(share=1.0, day=2.6), "七乙 打底加十月线保护＋日内": dict(share=on.to_numpy(), day=2.6), "（只有保护的底仓，不做日内）": dict(share=on.to_numpy(), tilt=0.0)}
    q = pd.Series(E.px("QQQ")["close"], days); q = (q + E.px("QQQ")["div"]) / q.shift() - 1
    rows, year, keep = [], {}, {}
    for n, o in V.items():
        T, L = run(**kw, **o, log=True); keep[n] = T
        b, f = T.nav.shift().fillna(MONEY), rf.reindex(T.index); x = legs(T, L).div(b, axis=0); x["波段"] += T.利息 / b
        own = np.polyfit(q.reindex(T.index) - f, x.波段, 1)[1] if n in ("新组合 G", "G 放大 1.5 倍") else 0.0
        r = T.r - x.日内.mean() * .35 - own * .74
        a, tax = L_(T), taxed(T, L)["税后 24%"]
        drag = 1 - np.log1p(tax) / np.log1p(a["年化"])
        rows.append({"": n, "每年": a["年化"], "税后": tax, "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "最差一天": a["最差一天"], "维持保证金最高": a["维持保证金最高"], "日内赚": x.日内.mean() * 252, "底仓或波段赚": x.波段.mean() * 252, "打折后每年": cagr(r), "打折后税后（按同样税负比例估）": np.expm1(np.log1p(cagr(r)) * (1 - drag)), "五年跌过30%": five(T)["跌过30%"], "五年不到本金": five(T)["五年后不到本金"]})
        year[n] = (1 + T.r).groupby(T.index.year).prod() - 1
    t, y = pd.DataFrame(rows).set_index(""), pd.DataFrame(year)
    t["赢 QQQ 的年数"] = [(y[n] > y["一直拿 QQQ"]).sum() for n in t.index]
    t.to_csv(RES / "七.csv", encoding="utf-8-sig"); y.to_csv(RES / "七_逐年.csv", encoding="utf-8-sig")
    print(t.T.round(4).to_string()); print(y.round(3).to_string())
    # 长历史：只看底仓
    cash = series("DGS3MO").reindex(ndx.index, method="ffill").fillna(5) / 100 / 252; m = ndx.pct_change()
    sg = chart.signals(ndx); w4 = sum(sg[k] for k in chart.CHOSEN) / 4 * 1.5
    def play(w):
        h = w.shift().fillna(0); return h * m + (1 - h) * cash - (h - 1).clip(lower=0) * .025 / 252 - h.diff().abs().fillna(0) * 1e-4
    P = {"一直拿": play(pd.Series(1.0, ndx.index)), "十月线保护": play(line10(ndx).fillna(0)), "现在的波段四条（1.5 倍）": play(w4)}
    rows = []
    for a, z in (("1987", "2015"), ("1987", "1999"), ("2000", "2002"), ("2000", "2015"), ("2003", "2015"), ("2016", "2026"), ("1987", "2026")):
        for n, r in P.items():
            r = r[a:z]; e = (1 + r).cumprod(); rows.append({"段": f"{a}–{z}", "底仓": n, "每年": cagr(r), "收盘最深跌": (1 - e / e.cummax()).max()})
    h = pd.DataFrame(rows).pivot(index="段", columns="底仓"); h.to_csv(RES / "七_长历史.csv", encoding="utf-8-sig"); print(h.round(3).to_string())
