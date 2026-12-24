"""申、酉：今天比大盘强（弱）得反常就跟着它、反着做 SPY，回到零就平，收盘平。5 分钟看一次，门槛 2 倍 14 天同一分钟平均差距。
申：QQQ 对 SPY，两边各 0.5 倍，叠进新组合 G。酉：30 只股票类基金全用，贝塔用过去 60 天。python3 spread.py → results/申.csv、申_逐年.csv、酉.csv、酉_逐只.csv"""
import json
from concurrent.futures import ProcessPoolExecutor

from acct import *
from acct import line as L_
from first import boot, cagr
from keep2 import legs
sys.path.insert(0, str(ROOT))
import day as D  # noqa

FUNDS = "DIA IWM MDY VTI XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH SOXX IGV IBB XBI EFA EEM VEA VWO EWJ FXI KWEB VNQ IYR GDX".split()
CB = {k: v["normal"] * 1e-4 for k, v in json.load(open(ROOT / "strategy_research_phase3/configs/cost_model.json"))["bp"].items()}
SPAN = ("2016-01-01", "2027-01-01")
sh = lambda x: x.mean() / x.std() * 252 ** .5
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def want(rel, k=5):
    """rel[天, 分]：开盘以来多涨了多少。返回 ±1：跟着它。"""
    noise = pd.DataFrame(np.abs(rel)).rolling(14).mean().shift().to_numpy()
    way = D.every(np.where(np.isnan(noise), 0, np.where(rel > 2 * noise, 1.0, np.where(rel < -2 * noise, -1.0, 0.0))), k)
    return D.carry(way, lambda i, now: now * rel[:, i] < 0)


def pnl(d, ix, w, cost):
    """w[天, 分] 想要的份量（占净值）。返回：每天毛、每天换手、每分钟累计净盈亏（占净值）。"""
    o, c = d.o[ix], d.c[ix]
    held = np.c_[np.zeros(len(w)), w[:, :-1]]
    step = np.c_[o[:, 1:], c[:, -1]] / o - 1
    turn = np.abs(np.diff(np.c_[np.zeros(len(w)), held, np.zeros(len(w))], axis=1))
    path = np.cumsum(held * step - turn[:, :390] * cost, 1)
    path[:, -1] -= turn[:, 390] * cost
    return (held * step).sum(1), turn.sum(1), path


def one(f):
    """一只基金：贝塔中性，1 份它、反着 β 份 SPY。"""
    a, s = D.Day(f, *SPAN), D.Day("SPY", *SPAN)
    dd = a.days.intersection(s.days); ia, js = a.days.get_indexer(dd), s.days.get_indexer(dd)
    ra, rs = (pd.Series(x.c[i][:, -1], dd).pct_change() for x, i in ((a, ia), (s, js)))
    ra[ra.abs() > .4] = np.nan  # 拆股那天
    b = (ra.rolling(60, min_periods=40).cov(rs) / rs.rolling(60, min_periods=40).var()).shift()
    v = (ra - b * rs).rolling(60, min_periods=40).std().shift()
    rel = (a.c[ia] / a.o[ia][:, :1] - 1) - b.to_numpy()[:, None] * (s.c[js] / s.o[js][:, :1] - 1)
    w = want(rel)
    g1, t1, _ = pnl(a, ia, w, 0); g2, t2, _ = pnl(s, js, -w * np.nan_to_num(b.to_numpy())[:, None], 0)
    return f, pd.DataFrame({"毛": g1 + g2, "成本": t1 * CB[f] + t2 * CB["SPY"], "v": v, "趟": t1 / 2}, dd)[lambda t: t.v.notna()]


def keeps(y):
    """留得住的前三条：几成年份为正、三段每段、斜率 t。y：每日收益。"""
    a = y.groupby(y.index.year).sum(); n = len(y) // 3
    x = np.arange(len(a)); c = np.polyfit(x, a, 1); e = a - np.polyval(c, x)
    t = c[0] / (np.sqrt((e ** 2).sum() / (len(a) - 2)) / np.sqrt(((x - x.mean()) ** 2).sum()))
    p = [y.iloc[i * n:(i + 1) * n].mean() * 252 for i in range(3)]
    return {"为正年份": (a > 0).mean(), "一段": p[0], "二段": p[1], "三段": p[2], "斜率t": t, "留得住": bool((a > 0).mean() >= .75 and min(p) > 0 and t > -1.65)}


def shen():
    q, s = D.Day("QQQ", *SPAN), D.Day("SPY", *SPAN)
    dd = q.days.intersection(s.days); iq, js = q.days.get_indexer(dd), s.days.get_indexer(dd)
    rel = (q.c[iq] / q.o[iq][:, :1] - 1) - (s.c[js] / s.o[js][:, :1] - 1)
    w = want(rel) * .5
    T, L = run(bond="IEF", late=True, log=True); b0 = T.nav.shift().fillna(MONEY)
    # 当天要给日内留多少保证金：昨晚的波段闲钱×0.3，加日内最多那块（按做空 1:1 算）
    q_ = L[L.格子 >= 2].pivot_table(index="天", columns="代码", values="股数", aggfunc="sum").reindex(range(len(T))).fillna(0)
    k = np.asarray((days >= T.index[0]) & (days <= T.index[-1])); hold = 0
    for c in q_:
        r = E.block((c,))
        n = np.zeros(len(T)); h = 0.0
        for i in range(len(T)):
            h *= r[5][0][k][i]; h += q_[c].iloc[i]; n[i] = h * r[3][0][k][i]
        hold = hold + n
    calm = pd.Series(hold, T.index).div(T.nav).shift().fillna(0) * .3
    size = pd.Series(np.minimum(M.signals("QQQ")["size"], 2.0)[k], T.index).fillna(0)
    room = ((.92 - calm - size / 3) / .30).clip(0, 1)
    rows, yr = [], {}
    for n, cq, cs in (("实测成本", CB["QQQ"], CB["SPY"]), ("每边 0.8 基点", .8e-4, .8e-4), ("不算成本", 0, 0)):
        g1, t1, p1 = pnl(q, iq, w, cq); g2, t2, p2 = pnl(s, js, -w, cs)
        y = pd.Series(g1 + g2 - t1 * cq - t2 * cs, dd).reindex(T.index).fillna(0)
        r = T.r + y * room; add = y * room
        path = pd.DataFrame(p1 + p2, dd).reindex(T.index).fillna(0).mul(room, axis=0)
        # 盘中最深跌取最坏情形：组合当天最低和这条腿当天最低凑在同一分钟
        nav = (1 + r).cumprod() * MONEY; prev = nav.shift().fillna(MONEY); lo = prev * (T.最低 / b0 + path.min(axis=1)); hi = prev * (T.最高 / b0 + path.max(axis=1)); dd_ = (1 - lo / hi.cummax()).max()
        m, a, z, p = boot(add, q=.95)
        rows.append({"": n, "这条腿每年（1 倍）": y.mean() * 252, "夏普": sh(y), "2016–2021 夏普": sh(y[:"2021"]), "2022–2026 夏普": sh(y["2022":]), "每天趟数": pd.Series(t1).mean(), "平均能放几成": room.mean(), "加进 G 每年多": cagr(r) - cagr(T.r), "多赚单利": m, "95%低": a, "95%高": z, "p": p, "和 G 相关": y.corr(T.r), "和日内相关": y.corr(legs(T, L).日内 / b0), "G 夏普": sh(T.r - rf.reindex(T.index)), "加后夏普": sh(r - rf.reindex(T.index)), "G 盘中最深跌": L_(T)["盘中回撤"], "加后盘中最深跌（最坏凑法）": dd_, **keeps(y)})
        if n == "实测成本":
            yr = {"这条腿": y.groupby(y.index.year).sum(), "G": (1 + T.r).groupby(T.index.year).prod() - 1, "G 加它": (1 + r).groupby(r.index.year).prod() - 1}
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "申.csv", encoding="utf-8-sig"); y = pd.DataFrame(yr); y.to_csv(RES / "申_逐年.csv", encoding="utf-8-sig")
    print(t.T.to_string()); print(y.round(4).to_string())


def you():
    with ProcessPoolExecutor(4) as ex:
        got = dict(ex.map(one, FUNDS))
    out = pd.DataFrame({f: {"夏普": sh(t.毛 - t.成本), "毛夏普": sh(t.毛), "2016–2021": sh((t.毛 - t.成本)[:"2021"]), "2022–2026": sh((t.毛 - t.成本)["2022":]), "每年毛": t.毛.mean() * 252, "每年成本": t.成本.mean() * 252, "每天趟数": t.趟.mean()} for f, t in got.items()}).T
    out.to_csv(RES / "酉_逐只.csv", encoding="utf-8-sig"); print(out.round(3).to_string())
    w = pd.DataFrame({f: 1 / t.v for f, t in got.items()}); w = w.div(w.sum(axis=1), axis=0)
    g, c = (pd.DataFrame({f: t[k] for f, t in got.items()}).mul(w).sum(axis=1) for k in ("毛", "成本"))
    rows = []
    for n, y in (("扣成本", g - c), ("不算成本", g)):
        t1 = sh(y[:"2021"]) * (len(y[:"2021"]) / 252) ** .5
        rows.append({"": n, "每年": y.mean() * 252, "波动": y.std() * 252 ** .5, "2016–2021 t": t1, "2016–2021 夏普": sh(y[:"2021"]), "2022–2026 夏普": sh(y["2022":]), "p": boot(y, q=.95)[3], **keeps(y)})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "酉.csv", encoding="utf-8-sig"); print(t.T.to_string()); print((g - c).groupby(g.index.year).sum().round(4).to_dict())
    (g - c).to_frame("篮子").to_csv(RES / "酉_每日.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    {"shen": shen, "you": you}[sys.argv[1]]()
