"""测试06：历史危机、市场状态、人为冲击。2016 年以前没有 QQQ 分钟数据，只能用纳指 100 日线看波段那条腿，标为代理。"""
import numpy as np
import pandas as pd

import engine as E
import chart
from common import SETS, cagr, drawdown, minute_nav, quick

if __name__ == "__main__":
    b = E.Book()
    V, legs = E.versions(b)
    mk, k = b.mk, b.ok
    D = pd.read_csv(E.RES / "baseline/daily_returns.csv", index_col=0, parse_dates=True)
    T = {v: pd.read_csv(E.RES / f"baseline/account_{v.replace('+', 'plus')}.csv", index_col=0, parse_dates=True) for v in V}
    D = D.loc[T["B"].index]
    tr = pd.read_csv(E.RES / "baseline/trades_B.csv", index_col=0, parse_dates=["归属日"])
    span = {"2018 四季度下跌": ("2018-10-01", "2018-12-24"), "2020 疫情暴跌": ("2020-02-20", "2020-03-23"), "2020-04 到 12 反弹": ("2020-04-01", "2020-12-31"), "2021 上涨": ("2021", "2021"), "2022 加息熊市": ("2022", "2022"), "2023": ("2023", "2023"), "2024": ("2024", "2024"), "2025": ("2025", "2025"), "2025 二到四月急跌": ("2025-02-19", "2025-04-08"), "2026 至今": ("2026", "2026")}
    rows = []
    for n, (a, z) in span.items():
        for v in list(V) + ["QQQ 一直拿"]:
            x = D[v][a:z].fillna(0)
            e = (1 + D[v].fillna(0)).cumprod()
            top = e[:x.index[0]].max()
            back = e[x.index[-1]:][e[x.index[-1]:] >= max(top, e[a:z].max())]
            rows.append({"时期": n, "版本": v, "收益": (1 + x).prod() - 1, "最大回撤": drawdown(x).max(), "年化波动": x.std() * 252 ** .5, "最差单日": x.min(), "结束后几天创新高": len(e[x.index[-1]:back.index[0]]) - 1 if len(back) else np.nan,
                         "日内贡献": (T[v].日内盈亏 / T[v].nav.shift())[a:z].sum() if v in T else np.nan, "波段贡献": (T[v].波段盈亏 / T[v].nav.shift())[a:z].sum() if v in T else np.nan, "平均隔夜敞口": T[v].波段倍数[a:z].mean() if v in T else 1.0, "日内交易笔数": int(tr[(tr.类别 == "日内") & tr.归属日.between(x.index[0], x.index[-1])].shape[0]) if v == "B" else np.nan})
    P = pd.DataFrame(rows)
    E.save(P, "stress_test", "periods")
    print(P[P.版本.isin(["A", "B", "C", "QQQ 一直拿"])].pivot(index="时期", columns="版本", values=["收益", "最大回撤"]).round(3).to_string())
    # 代理：1987 年以来只看波段 1.5 倍，纳指 100 指数，收盘定信号；晚一天成交作为保守版
    px = b.sw.c.copy()
    rf = pd.to_numeric(pd.read_csv(E.ROOT / "cache/long/DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna().reindex(px.index, method="ffill").fillna(5) / 100 / 252
    s = chart.signals(px)
    w = sum(s[c] for c in chart.CHOSEN) / 4 * 1.5
    r = px.pct_change()
    def acct(w, lag):
        h = w.shift(lag)
        return h * r - (h - 1).clip(lower=0) * np.maximum(.0675 / 252, rf + .015 / 252) - h.diff().abs().fillna(0) * 1e-4
    old = {"1987-10 股灾": ("1987-08-25", "1987-12-04"), "2000–2002 互联网泡沫": ("2000-03-27", "2002-10-09"), "2008–2009 金融危机": ("2007-11-01", "2009-03-09"), "2011 震荡": ("2011-07-01", "2011-12-31"), "2015 震荡": ("2015-07-20", "2016-02-11")}
    rows = {}
    for n, (a, z) in old.items():
        for lab, lag in (("收盘成交", 1), ("晚一天成交", 2)):
            x = acct(w, lag)[a:z]
            rows[f"{n}·{lab}"] = {"波段收益": (1 + x).prod() - 1, "波段最大回撤": drawdown(x).max(), "最差单日": x.min(), "纳指收益": (1 + r[a:z]).prod() - 1, "纳指最大回撤": drawdown(r[a:z]).max()}
    O = pd.DataFrame(rows).T
    E.save(O, "stress_test", "proxy_before_2016")
    x = acct(w, 1)["1987":]
    print(O.round(3).to_string(), "\n代理全程 1987–2026 1.5 倍", quick(x, rf), "晚一天", quick(acct(w, 2)["1987":], rf))
    E.save({"1987–2026 波段1.5倍（收盘成交）": quick(x, rf), "1987–2026 波段1.5倍（晚一天成交）": quick(acct(w, 2)["1987":], rf), "一直拿纳指": quick(r["1987":], rf)}, "stress_test", "proxy_full")
    # 市场状态：都只用昨天以前的信息分类（事后归因，不用于交易）
    q = pd.Series(mk.close, mk.days)
    past = b.sw.c
    ret = past.pct_change()
    m60, a200 = past.pct_change(60).shift(), (past / past.rolling(200).mean() - 1).shift()
    vol = ret.rolling(20).std().shift() * 252 ** .5
    vq = vol.rolling(756, min_periods=252).rank(pct=True)
    d5 = past.pct_change(5).shift()
    er = (past.diff(20).abs() / past.diff().abs().rolling(20).sum()).shift()
    amount = pd.Series((mk.c * mk.v).sum(1), mk.days)
    thin = (amount / amount.rolling(120).median()).shift()
    I = D.index
    f = lambda s: s.reindex(I)
    flips = pd.Series(np.abs(np.diff(np.sign(mk.c[:, 29::30] - mk.vwap[:, 29::30]), axis=1)).sum(1) / 2, mk.days)
    state = {"强牛市（60 天涨超 10%，在 200 日线上）": (f(m60) > .10) & (f(a200) > 0), "普通牛市（在 200 日线上，涨 0–10%）": f(m60).between(0, .10) & (f(a200) > 0), "熊市（200 日线下，60 天跌）": (f(a200) < 0) & (f(m60) < 0), "震荡（60 天涨跌 5% 以内）": f(m60).abs() < .05, "高波动（近三年最高 20%）": f(vq) > .8, "低波动（近三年最低 20%）": f(vq) < .2, "快速暴跌后（5 天跌超 5%）": f(d5) < -.05, "快速反弹后（5 天涨超 5%）": f(d5) > .05, "成交清淡（低于中位 30%）": f(thin) < .7, "日线连续趋势（20 天效率比>0.5）": f(er) > .5, "当天反复穿越均价线 4 次以上（事后）": f(flips) >= 4, "当天几乎单边（穿越 0 次，事后）": f(flips) == 0}
    rows = []
    for n, m in state.items():
        m = m.fillna(False).to_numpy(bool)
        for v in list(V) + ["QQQ 一直拿"]:
            x = D[v].fillna(0)[m]
            if len(x) > 20:
                i = (T[v].日内盈亏 / T[v].nav.shift()).fillna(0)[m] if v in T else None
                rows.append({"状态": n, "版本": v, "天数": len(x), "平均每天bp": x.mean() * 1e4, "折合年化": x.mean() * 252, "夏普": x.mean() / x.std() * 252 ** .5, "t": x.mean() / x.std() * len(x) ** .5, "赚钱日比例": (x > 0).mean(), "最差单日": x.min(), "占总收益": x.sum() / D[v].sum(), "其中日内每天bp": i.mean() * 1e4 if i is not None else np.nan})
    S = pd.DataFrame(rows)
    E.save(S, "stress_test", "regimes")
    print(S[S.版本 == "B"].drop(columns="版本").round(3).to_string())
    # 人为冲击：隔夜跳空砸在哪一天是随机的，用历史上每天真实的隔夜敞口算
    rows = {}
    for v in V:
        h = T[v].波段倍数
        for g in (.03, .05, .10, .15, .20):
            loss = h * g
            rows[f"{v}·隔夜跳空 -{int(g * 100)}%"] = {"平均损失": loss.mean(), "敞口 95% 分位时的损失": loss.quantile(.95), "最坏（敞口最大那天）": loss.max(), "赔光的天数": int((loss >= 1).sum())}
        full = (T[v].日内倍数 + h.shift().fillna(0)).clip(upper=1.95)
        for g in (.05, .10, .20):
            rows[f"{v}·盘中突然 -{int(g * 100)}% 且 15 分钟平不掉（日内正好满仓做多）"] = {"平均损失": (full * g).mean(), "敞口 95% 分位时的损失": (full * g).quantile(.95), "最坏（敞口最大那天）": (full * g).max(), "赔光的天数": 0}
    shock = pd.DataFrame(rows).T
    E.save(shock, "stress_test", "gap_shocks")
    print(shock.filter(regex="^B·", axis=0).round(3).to_string())
    # 把冲击加进整段历史：每年一次随机砸
    rng = np.random.default_rng(E.SEED + 6)
    rows = {}
    for v in ("A", "B", "C", "B+"):
        x, h = D[v].fillna(0).to_numpy(), T[v].波段倍数.shift().fillna(0).to_numpy()
        for g in (.03, .05, .1, .2):
            sims = []
            for _ in range(2000):
                y = x.copy()
                at = rng.choice(len(y), 11 if g < .1 else 3 if g < .2 else 1, False)
                y[at] = (1 + y[at]) * (1 - h[at] * g) - 1
                sims.append((cagr(y), drawdown(y).max()))
            s_ = np.array(sims)
            rows[f"{v}·{'每年一次' if g < .1 else '十年三次' if g < .2 else '十年一次'}隔夜 -{int(g * 100)}%"] = {"年化中位": np.median(s_[:, 0]), "回撤中位": np.median(s_[:, 1]), "回撤P95": np.quantile(s_[:, 1], .95)}
    # 波动、价差、流动性、所有份一起亏、几样一起
    leg, w_, _ = V["B"]
    for m in (1.5, 2, 3):
        x = D.B.fillna(0)
        y = x.mean() + m * (x - x.mean())
        rows[f"B·每日波动放大 {m} 倍（均值不变）"] = {"年化中位": cagr(y), "回撤中位": drawdown(y).max(), "回撤P95": np.nan}
    for m in (2, 5, 10):
        y = b.run(leg, w_, bp=1 * m)
        rows[f"B·价差滑点扩大 {m} 倍"] = {"年化中位": cagr(y), "回撤中位": drawdown(y).max(), "回撤P95": np.nan}
    hi = f(vq).fillna(.5).to_numpy() > .8
    y = D.B.fillna(0).to_numpy() - np.where(hi, T["B"].成交额倍.to_numpy() * 9e-4, 0)
    rows["B·只在高波动日价差扩大 10 倍（流动性消失）"] = {"年化中位": cagr(y), "回撤中位": drawdown(y).max(), "回撤P95": np.nan}
    late = [E.phase_leg(mk, p, delay=30) for p in E.SIX]
    y = b.run(E.mean_leg(late), w_)
    rows["B·每次进出都晚 30 分钟（止损平不掉）"] = {"年化中位": cagr(y), "回撤中位": drawdown(y).max(), "回撤P95": np.nan}
    U = np.column_stack([legs[p][0] for p in E.SIX])[k]
    worst = U.min(0).sum() / 6 * 1.4
    rows["B·六份同一天各自出现史上最差（日内 1.4 倍）"] = {"年化中位": worst, "回撤中位": np.nan, "回撤P95": np.nan}
    y = D.B.fillna(0) - T["B"].成交额倍 * 4e-4 - D.B.mean() * .5
    y = y.mean() + 1.5 * (y - y.mean())
    rows["B·一起坏：收益减半、价差 5 倍、波动 1.5 倍"] = {"年化中位": cagr(y), "回撤中位": drawdown(y).max(), "回撤P95": np.nan}
    H = pd.DataFrame(rows).T
    E.save(H, "stress_test", "scenario_runs")
    print(H.round(3).to_string())
    # 保证金强平线：QQQ 维持 30%，TQQQ 75%
    E.save({"隔夜 1.5 倍 QQQM，一夜跌多少触发追保": 1 - (1.5 - 1) / (1.5 * (1 - .30)), "合计 1.9 倍 QQQ/QQQM 多头，一下跌多少触发追保": 1 - .9 / (1.9 * .7), "隔夜 1.5 倍，一夜跌多少赔光": 1 / 1.5, "合计 1.9 倍赔光": 1 / 1.9, "史上单日最大跌幅（QQQ，2016 起）": float((q.pct_change()).min()), "1987-10-19 纳指 100": float(ret["1987-10-19"])}, "stress_test", "margin_lines")
