"""八乙：在用的日内规则（六份时间、四成门槛）原样放到所有有分钟数据的基金；八丙：五个市场各年代的日收益相关。
python3 cross.py → results/八乙.csv、八丙.csv"""
import json
from concurrent.futures import ThreadPoolExecutor

from acct import *
from last_swing import markets

CB = {k: v["normal"] * 1e-4 for k, v in json.load(open(ROOT / "strategy_research_phase3/configs/cost_model.json"))["bp"].items()}
KIND = {"美股宽基": "QQQ SPY IWM DIA MDY VTI", "科技和半导体": "XLK SMH SOXX IGV XLC XLY", "其他美股行业": "XLF XLE XLV XLI XLP XLU XLB XLRE IBB XBI VNQ IYR", "海外股票": "EFA EEM VEA VWO EWJ FXI KWEB", "债券": "TLT IEF SHY TIP HYG LQD", "商品和汇率": "GLD SLV GDX USO UNG DBC UUP"}
sh = lambda x: x.mean() / x.std() * 252 ** .5
pd.set_option("display.width", 250)


@nb.njit(cache=True, nogil=True)
def walk1(W, at, O, C, thr):
    """满仓 1 倍。返回每天毛收益（占开盘）、换手。"""
    n = len(W); g, t = np.zeros(n), np.zeros(n)
    for i in range(n):
        h, px, want, k = 0.0, np.nan, 0.0, 0
        o0 = np.nan
        for m in range(390):
            if want != h and not np.isnan(O[i, m]):
                p = O[i, m]
                if np.isnan(o0): o0 = p
                if h != 0: g[i] += h * (p - px) / o0
                t[i] += abs(want - h); h, px = want, p
            if k < len(at) and m == at[k]:
                w = W[i, k]
                if not np.isnan(w) and (w == 0 or abs(w - h) >= thr - 1e-9):
                    want = w
                k += 1
            if m == 388: want = 0.0
        if h != 0:
            g[i] += h * (C[i, 389] - px) / o0; t[i] += abs(h)
    return g, t


def one(s):
    g = M.signals(s); W = M.way(g["base"]).copy(); W[g["stale"][:, np.arange(len(M.DEC))]] = np.nan
    p = E.px(s) if s in ("QQQ",) else M.price(s)
    a, t = walk1(W, M.DEC, p["o"], p["c"], .4)
    k = np.asarray((days >= FULL) & (days <= END) & ~half) & (np.arange(len(days)) >= g["first"] + 15) & (np.abs(W).sum(1) >= 0)
    size = np.minimum(g["size"], 2.0)
    return s, pd.DataFrame({"毛": a * size, "换": t * size, "毛1": a}, days)[k]


if __name__ == "__main__":
    names = [s for v in KIND.values() for s in v.split()]
    with ThreadPoolExecutor(4) as ex:
        got = dict(ex.map(one, names))
    rows = []
    for kind, v in KIND.items():
        for s in v.split():
            t = got[s]; net = t.毛 - t.换 * CB[s]; y = net.groupby(net.index.year).sum()
            rows.append({"类": kind, "基金": s, "毛夏普": sh(t.毛), "毛 t": sh(t.毛) * (len(t) / 252) ** .5, "净夏普": sh(net), "2016–2021 毛": sh(t.毛[:"2021"]), "2022–2026 毛": sh(t.毛["2022":]), "每天换手": t.换.mean(), "每边成本bp": CB[s] * 1e4, "扣成本后为正的年份": (y > 0).mean()})
    r = pd.DataFrame(rows); r.to_csv(RES / "八乙.csv", index=False, encoding="utf-8-sig"); print(r.round(2).to_string())
    print(r.groupby("类", sort=False)[["毛夏普", "净夏普", "2016–2021 毛", "2022–2026 毛"]].mean().round(2).to_string())
    x = r[r.基金 != "QQQ"]; print("除 QQQ 外", len(x), "只：毛夏普为正", round((x.毛夏普 > 0).mean(), 2), "平均毛 t", round(x["毛 t"].mean(), 2), "净夏普为正", round((x.净夏普 > 0).mean(), 2))
    G = pd.DataFrame({s: got[s].毛 / got[s].毛.std() for s in names if s != "QQQ"}); m = G.mean(axis=1); print("除 QQQ 外等风险篮子：毛夏普", round(sh(m), 2), "t", round(sh(m) * (len(m) / 252) ** .5, 2), "｜2016–2021", round(sh(m[:"2021"]), 2), "2022–2026", round(sh(m["2022":]), 2))
    out = []
    for n, t in markets().items():
        for a in range(1930, 2030, 10):
            z = t.m[str(a):str(a + 9)]
            if len(z) > 500: out.append({"市场": n, "年代": f"{a}s", "隔 1 天": z.autocorr(1), "隔 1–5 天合计": sum(z.autocorr(k) for k in range(1, 6)), "误差": len(z) ** -.5})
    a = pd.DataFrame(out); a.to_csv(RES / "八丙.csv", index=False, encoding="utf-8-sig"); print(a.pivot(index="市场", columns="年代", values="隔 1 天").round(3).to_string()); print(a.pivot(index="市场", columns="年代", values="隔 1–5 天合计").round(3).to_string())
