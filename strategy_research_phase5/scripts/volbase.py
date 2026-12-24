"""九甲：底仓在波动大时按比例少拿。python3 volbase.py → results/九甲_市场.csv、九甲.csv、九甲_逐年.csv"""
from mix import *

sh = lambda x: x.mean() / x.std() * 252 ** .5


def target(r):
    """今天收盘前能算的：过去 20 天波动对过去五年中位数。"""
    v = r.rolling(20).std(); return (v.rolling(1260, min_periods=252).median() / v).clip(upper=1)


def band(w, b=.1):
    out, now = np.empty(len(w)), np.nan
    for i, x in enumerate(w.to_numpy()):
        if np.isnan(now) or abs(x - now) > b:
            now = x
        out[i] = now
    return pd.Series(out, w.index)


def play(w, m, cash, bp=1e-4):
    h = w.shift().fillna(0); return h * m + (1 - h) * cash - (h - 1).clip(lower=0) * .025 / 252 - h.diff().abs().fillna(0) * bp


if __name__ == "__main__":
    rows = []
    for name, t in markets().items():
        r = t.m + t.rf; w = band(target(r))
        for a, z in {"美国全市场": (("1931", "1989"), ("1990", "2026"))}.get(name, (("1990", "2026"),)) + ((("1987", "2015"),) if name == "纳指 100" else ()):
            o = {"市场": name, "段": f"{a}–{z}", "平均拿几倍": w[a:z].mean()}
            for k, v in (("一直拿", pd.Series(1.0, r.index)), ("缩放", w)):
                x = play(v, r, t.rf)[a:z]; e = (1 + x).cumprod(); o |= {k + "·每年": cagr(x), k + "·夏普": sh(x - t.rf[a:z]), k + "·最深跌": (1 - e / e.cummax()).max()}
            rows.append(o)
    g = pd.DataFrame(rows); g["更好"] = (g["缩放·夏普"] > g["一直拿·夏普"]) & (g["缩放·最深跌"] < g["一直拿·最深跌"]); g.to_csv(RES / "九甲_市场.csv", index=False, encoding="utf-8-sig"); print(g.round(3).to_string())
    nav, at = held((.24,)); r0 = nav.pct_change().fillna(nav.iloc[0] / MONEY - 1); y0 = (1 + r0).groupby(r0.index.year).prod() - 1
    q = pd.Series(E.px("QQQ")["close"], days); q = (q + E.px("QQQ")["div"]) / q.shift() - 1
    w = target(ndx.pct_change()).reindex(days).ffill().to_numpy()
    rows, year = [], {"买 QQQ 放着": y0}
    for n, o in {"七甲（一直拿 1 倍）": dict(share=1.0, day=2.6), "九甲（波动大时少拿）": dict(share=w, day=2.6), "旁证：只有缩放的底仓": dict(share=w, tilt=0.0)}.items():
        T, L = run(bond="IEF", late=True, **o, log=True); a, tax, b, f = L_(T), two_books(T, L), T.nav.shift().fillna(MONEY), rf.reindex(T.index)
        x = legs(T, L).div(b, axis=0); r = T.r - x.日内.mean() * .35; y = (1 + T.r).groupby(T.index.year).prod() - 1
        rows.append({"": n, "每年": a["年化"], "税后": tax, "打折后每年": cagr(r), "打折后税后（估）": np.expm1(np.log1p(cagr(r)) * np.log1p(tax) / np.log1p(a["年化"])), "盘中最深跌": a["盘中回撤"], "夏普": a["夏普"], "最差一天": a["最差一天"], "最差一年": y.min(), "赢 QQQ 年数": (y > y0).sum(), "维持保证金最高": a["维持保证金最高"], "日内赚": x.日内.mean() * 252, "底仓赚": x.波段.mean() * 252, "五年赢": beats(T.r, r0, 1260), "打折后五年赢": beats(r, r0, 1260), "五年跌过30%": five(T)["跌过30%"]}); year[n] = y
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "九甲.csv", encoding="utf-8-sig"); y = pd.DataFrame(year); y.to_csv(RES / "九甲_逐年.csv", encoding="utf-8-sig"); print(t.T.round(4).to_string()); print(y.round(3).to_string())
