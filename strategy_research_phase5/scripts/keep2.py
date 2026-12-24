"""新组合的钱从哪来（按每一笔成交逐条腿记账），再按量出来的折扣（寅）分腿打折。python3 keep2.py"""
from acct import *

LEG = np.array([0, 0, 1, 2, 2])  # 五个格子 → 日内、波段、闲钱
NAME = ["日内", "波段", "闲钱"]


def legs(T, L):
    """每条腿每天赚的钱（已扣自己的成本，含分红拆股）。三条腿加借款利息必须等于净值变化。"""
    k = np.asarray((days >= T.index[0]) & (days <= T.index[-1]))
    _, _, _, CL, DV, RT = (x[:, k] for x in E.block(NAMES))
    j = {s: a for a, s in enumerate(NAMES)}
    ix = [j["TQQQ"], j["TQQQ"], j["QQQM"], j["SGOV"], j["IEF"]]
    q, out, by, w = np.zeros(5), np.zeros((len(T), 3)), dict(list(L.groupby("天"))), np.zeros(len(T))
    for i in range(len(T)):
        w[i] = q[2] * CL[ix[2], i - 1] / T.nav.iloc[i - 1] if i else 0.0  # 昨晚波段占净值几倍
        for a in range(5):
            if q[a]:
                old = q[a] * CL[ix[a], i - 1]
                q[a] *= RT[ix[a], i]
                out[i, LEG[a]] += q[a] * DV[ix[a], i] - old
        if i in by:
            for r in by[i].itertuples():
                a = int(r.格子)
                assert int(r.品种) == ix[a], "只认真做空 TQQQ 的版本"
                out[i, LEG[a]] -= r.股数 * r.价 + r.成本
                q[a] += r.股数
        for a in range(5):
            if q[a]:
                out[i, LEG[a]] += q[a] * CL[ix[a], i]
    out = pd.DataFrame(out, T.index, NAME)
    out.attrs["波段倍数"] = pd.Series(w, T.index)
    gap = (out.sum(axis=1) + T.利息 - T.nav.diff().fillna(T.nav.iloc[0] - MONEY)).abs().max()
    assert gap < 1e-6, gap
    return out


def split(s, w, q, f):
    """波段每天赚的 s（占净值）拆成跟大盘的贝塔和自己的本事。先扣掉那 w 倍钱本来就能拿的短债利息，否则利息会被当成本事。"""
    return np.polyfit(q - f, s - w * f, 1)


if __name__ == "__main__":
    T, L = run(bond="IEF", late=True, log=True)
    b, f = T.nav.shift().fillna(MONEY), rf.reindex(T.index)
    x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0).assign(利息=T.利息 / b)
    q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
    yr = lambda s: s.mean() * 252
    cagr = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
    print("一年赚（单利，占净值）", x.apply(yr).round(4).to_dict(), "合计", round(yr(T.r), 4), "短债利率", round(yr(f), 4))
    for a, z in (("2016", "2021"), ("2022", "2026")):
        print(a, z, x[a:z].apply(yr).round(4).to_dict(), "合计", round(yr(T.r[a:z]), 4))
    s = x.波段 + x.利息  # 借的钱都是波段借的
    beta, own = split(s, w, q, f); own *= 252
    ib, io = np.polyfit(q - f, x.日内, 1)
    print("波段扣掉借款利息", round(yr(s), 4), "对大盘贝塔", beta.round(2), "跟大盘涨跌赚的", round(yr(s) - own, 4), "自己多赚的", round(own, 4), "｜日内对大盘贝塔", ib.round(2), "自己的", round(io * 252, 4))
    rows = []
    for n, k1, k2 in (("照历史", 1, 1), ("日内留 65%，波段自己的本事留 26%（按量出来的）", .65, .26), ("日内留 65%，波段自己的本事留 51%（在用的四条单独量）", .65, .51), ("日内留一半，波段自己的本事全没", .5, 0), ("日内全没了，波段照旧", 0, 1), ("两样本事全没，只剩跟大盘和利息", 0, 0)):
        r = T.r - x.日内.mean() * (1 - k1) - own / 252 * (1 - k2)
        e = (1 + r).cumprod()
        rows.append({"": n, "每年": cagr(r), "收盘最深跌": (1 - e / e.cummax()).max(), "夏普": (r - f).mean() / r.std() * 252 ** .5})
    e = (1 + q).cumprod(); rows.append({"": "一直拿 QQQ", "每年": cagr(q), "收盘最深跌": (1 - e / e.cummax()).max(), "夏普": (q - f).mean() / q.std() * 252 ** .5})
    t = pd.DataFrame(rows).set_index(""); t.to_csv(RES / "寅_分腿.csv", encoding="utf-8-sig"); print(t.round(4).to_string())
