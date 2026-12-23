"""逐项核查：未来函数（改坏未来数据看过去变不变）、数据质量、日子取舍、杠杆、成本口径。结果写 checks.json。
python3 strategy_validation/audit/checks.py（先跑 independent_replay.py）"""
import json

import attribution as A
import numpy as np
import pandas as pd

import calm
import chart
import combo
import day
import health
import luck
from options import series

R, out = A.R, {}
dates, x, c, nxt, count, half, raw, div = A.data
idx = A.idx
t_stat = lambda s: s.mean() / s.std() * len(s) ** .5
real_read = pd.read_pickle
bars = real_read("cache/us/QQQ.pkl")


def corrupted(day_, minute):
    """把某天第 minute 分钟以后的所有价量全改乱。"""
    b = bars.copy()
    late = b.index > pd.Timestamp(day_, tz="America/New_York") + pd.Timedelta(minutes=570 + minute)
    rng = np.random.default_rng(1)
    noise = np.exp(rng.normal(0, .02, late.sum()))
    for k in "ohlc":
        b.loc[late, k] = b.loc[late, k] * noise * 1.1
    b.loc[late, "v"] = rng.integers(1, 10**7, late.sum())
    return b


# 1 未来函数：研究版日内规则、错开时刻版、波段投票、独立重放
clean = day.Day("QQQ", "2015-12-01", "2027-01-01")
w0 = day.rules(clean)["噪音区突破 30分"] * np.nan_to_num(np.minimum(.02 / clean.vol, 2))[:, None]
l0 = luck.curve("QQQ")[1]
saved = real_read("cache/us/luck.pkl")["QQQ"]
out["luck_pkl_reproduced_max_diff"] = float((l0 - saved).abs().max().max())
bad = {}
for when, minute in (("2018-06-13", 95), ("2022-05-11", 203), ("2025-04-07", 58)):
    b = corrupted(when, minute)
    pd.read_pickle = lambda p, b=b: b.copy() if str(p).endswith("QQQ.pkl") else real_read(p)
    d = day.Day("QQQ", "2015-12-01", "2027-01-01")
    n = d.days.get_loc(pd.Timestamp(when))
    w1 = day.rules(d)["噪音区突破 30分"] * np.nan_to_num(np.minimum(.02 / d.vol, 2))[:, None]
    l1 = luck.curve("QQQ")[1]
    pd.read_pickle = real_read
    same = d.days[:n].equals(clean.days[:n])
    bad[when] = {"rules_changed_before": int((w1[:n] != w0[:n]).sum() + (w1[n, :minute + 1] != w0[n, :minute + 1]).sum()), "rules_changed_after": int((w1[n, minute + 1:] != w0[n, minute + 1:]).sum()),
                 "luck_days_changed_before": int((l1.iloc[:n] != l0.iloc[:n]).sum().sum()), "same_days": bool(same)}
q = series("NASDAQ100")
q2 = q.copy()
q2[q2.index > "2021-03-04"] *= np.exp(np.random.default_rng(2).normal(0, .03, (q2.index > "2021-03-04").sum()))
s0, s1 = chart.signals(q), chart.signals(q2)
bad["swing_votes_changed_before"] = int(sum((s0[k][:"2021-03-04"] != s1[k][:"2021-03-04"]).sum() for k in chart.CHOSEN))
out["look_ahead_test"] = bad

# 2 数据质量
d = bars
minute = d.index.hour * 60 + d.index.minute - 570
jump = np.log(d.c).diff()[minute != 0].abs()
day_ = d.index.normalize()
hh, ll = d.h.groupby(day_).max(), d.l.groupby(day_).min()
adj = real_read("cache/us/day_QQQ.pkl")
f = raw / adj.c.to_numpy()
hi, lo = adj.h * f, adj.l * f
full = ~half & (count == 390)
vol0 = d.v[minute == 0].groupby(d.index[minute == 0].month).median()
vol1 = d.v[minute == 1].groupby(d.index[minute == 1].month).median()
z0 = combo.legs(1)
out["data"] = {"duplicate_bars": int(d.index.duplicated().sum()), "nan": int(d.isna().sum().sum()), "nonpositive_price": int((d[list("ohlc")] <= 0).sum().sum()), "zero_volume": int((d.v <= 0).sum()),
               "ohlc_inconsistent": int(((d.h < d[["o", "c"]].max(axis=1) - 1e-9) | (d.l > d[["o", "c"]].min(axis=1) + 1e-9)).sum()),
               "minute_moves_over_2pct": {str(k): round(float(v), 4) for k, v in jump[jump > .02].items()},
               "open_vs_prev_close_same_day_over_1pct": int((np.abs(d.o / d.c.shift() - 1)[(minute != 0)] > .01).sum()),
               "spike_wicks_over_3pct": int(((d.h / d[["o", "c"]].max(axis=1) > 1.03) | (d.l / d[["o", "c"]].min(axis=1) < .97)).sum()),
               "last_minute_close_vs_daily_close_bp_p50_p99_max": [round(float(v), 2) for v in np.quantile(np.abs(c[full, 389] / raw[full] - 1) * 1e4, [.5, .99, 1])],
               "minute_high_above_daily_high_over_10bp_days": int((hh.to_numpy()[full] / hi.to_numpy()[full] - 1 > 1e-3).sum()), "minute_low_below_daily_low_over_10bp_days": int((ll.to_numpy()[full] / lo.to_numpy()[full] - 1 < -1e-3).sum()),
               "dst_first_minute_volume_ratio_by_month": {int(k): round(float(v), 2) for k, v in (vol0 / vol1).items()},
               "missing_minutes_on_backtest_days": int((390 - count[count > 380]).sum()), "backtest_days": int((count > 380).sum()),
               "non_trading_days_in_index_file": [str(t.date()) for t in z0.index.difference(idx)]}

# 3 日子取舍
day_only, _ = R.replay(A.data, A.sig, legs="day", keep_trades=False)
pnl = pd.Series(day_only.intraday_pnl.to_numpy() - day_only.costs.to_numpy(), idx[-len(day_only):]) / day_only.nav.shift().fillna(1e4).to_numpy()
skipped = idx[(count <= 380) & ~half & (idx >= "2016-02-01")]
all_minutes = bars.groupby(bars.index.normalize().tz_localize(None)).size().reindex(idx).to_numpy()  # 含盘后，day.py 就是这样数的
fake = idx[(all_minutes > 380) & half]
out["days"] = {"full_days_backtest_skips": {str(t.date()): round(float(pnl[t]), 4) for t in skipped}, "half_days_backtest_trades": {str(t.date()): round(float(A.luck[[0, 5, 10, 15, 20, 25]].mean(axis=1)[t]), 5) for t in fake}, "half_days_total": int(half[idx >= "2016-02-01"].sum())}

# 4 波段：收盘价成交对 15:51 成交，拆成“信号不同”和“成交价不同”
row, prev = A.row, A.prev
fill = np.where(half[row], raw[row], nxt[row, 381])
E, L = (np.array([v[t] for t in range(A.T[A.z.index[0]] - 1, A.T[A.z.index[0]] + len(row))]) * 1.5 for v in (A.ends, A.lates))
r1, r2, whole = fill / raw[prev] - 1, raw[row] / fill - 1, raw[row] / raw[prev] - 1
close_all, late_all = E[:-1] * whole, L[:-1] * r1 + L[1:] * r2
late_signal_close_fill = L[:-1] * whole
diff = pd.Series(late_all - close_all, A.z.index)
out["swing_1551"] = {"per_year": round(float(diff.mean() * 252), 5), "t": round(float(t_stat(diff)), 2), "from_signal": round(float((late_signal_close_fill - close_all).mean() * 252), 5), "from_fill_price": round(float((late_all - late_signal_close_fill).mean() * 252), 5),
                     "days_votes_differ": int((E[1:] != L[1:]).sum()), "days": len(row), "first_half_per_year": round(float(diff[:"2020"].mean() * 252), 5), "second_half_per_year": round(float(diff["2021":].mean() * 252), 5),
                     "without_worst5_days": round(float(diff.drop(diff.abs().nlargest(5).index).mean() * 252), 5)}

# 5 杠杆
rep = pd.read_csv(R.OUT / "replay_daily.csv", parse_dates=["date"]).set_index("date")
tr = pd.read_csv(R.OUT / "replay_trades.csv", parse_dates=["date"])
nav = rep.nav.shift().fillna(1e4)
q_, s_, over, total = 0, 0, 0, 0
for r in tr.itertuples():
    sign = r.qty if r.side == "buy" else -r.qty
    if r.symbol == "QQQ":
        q_ += sign
        if abs(q_) > abs(q_ - sign):
            total += 1
            over += abs(q_) * r.price + s_ * r.price * R.QQQM > 2 * nav[r.date]
    else:
        s_ += sign
out["leverage"] = {"days_gross_over_1.9": int((rep.max_gross_exposure > 1.9).sum()), "days_gross_over_2.0": int((rep.max_gross_exposure > 2).sum()), "max": float(rep.max_gross_exposure.max()), "opening_orders": total, "opening_orders_past_2x_prior_nav": int(over), "nights_borrowing": int((rep.cash < 0).sum()), "average_overnight_gross": float((rep.swing_value / rep.nav).mean())}
wide, _ = R.replay(A.data, A.sig, keep_trades=False, room=10.0)
out["leverage"]["cap_off"] = {k: v for k, v in R.summary(wide).items() if k in ("cagr", "max_dd_close", "max_gross")}

# 6 研究脚本之间口径
B = A.B0
half_tax = lambda s: health.after_tax(s, .2975)
own = A.fast(0, 0, 0)[1]
pick = [0, 5, 10, 15, 20, 25]
out["versions"] = {n: calm.pain(s) | {"after_tax": half_tax(s)} for n, s in {"A": A.A0, "B": B, "C": A.C0}.items()}
z = combo.legs(1)
out["combo_idle_cash"] = {"combo_mix_cagr": combo.grade(z.日内 + z.波段 + z.现金, z.现金)["年化"], "same_without_idle_interest": combo.grade(z.日内 + z.波段 + z.现金 * z.波段.ne(0) * 0 + z.现金 * 0, z.现金)["年化"],
                          "health_1.5x": combo.grade(health.version(z, 1.5), z.现金)["年化"], "honest_same": calm.pain(A.honest.book(z, z.日内, A.honest.votes()[0].shift().reindex(z.index).fillna(0), pd.Series(np.nan_to_num(np.minimum(.02 / clean.vol, 2)), clean.days).reindex(z.index).fillna(0), 1.5))["年化"]}
excess = B - z.现金
out["sharpe_minus_cash"] = {"B_raw": float(B.mean() / B.std() * 252 ** .5), "B_excess": float(excess.mean() / excess.std() * 252 ** .5)}

mean6 = lambda j: A.luck[[j + k for k in pick]].mean(axis=1)
full_votes, zall = A.honest.votes()[0].shift().reindex(z.index).fillna(0), z
sd_all = (.02 / series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index)).clip(upper=2).fillna(0)
own_vol = pd.Series(np.nan_to_num(np.minimum(.02 / clean.vol, 2)), clean.days).reindex(z.index).fillna(0)
cg = lambda s: {k: round(float(v), 4) for k, v in calm.pain(s).items() if k in ("年化", "回撤", "夏普")}
out["six_phase_offset_minutes"] = {j: cg(A.honest.book(z, mean6(j), full_votes, sd_all, 1.5)) for j in range(5)}
out["cap_uses_index_vol_instead_of_own"] = {"index_vol": cg(B), "own_vol": cg(A.honest.book(z, mean6(0), full_votes, own_vol, 1.5))}
out["swing_leg_picks"] = {"original_votes": cg(B), "neighbour_votes": cg(A.honest.book(z, mean6(0), A.honest.votes()[1].shift().reindex(z.index).fillna(0), sd_all, 1.5))}
gap6 = (pd.Series(A.fast(0, 0, 0)[0], A.z.index) - A.six).abs()
out["my_intraday_vs_luck_six_phase"] = {"corr": float(pd.Series(A.fast(0, 0, 0)[0], A.z.index).corr(A.six)), "max_daily_gap": float(gap6.max()), "days_gap_over_1bp": {str(k.date()): float(v) for k, v in gap6[gap6 > 1e-4].items()}}

# 7 日内这条腿：论文 2024-05 公开之后
p = pd.Series(pnl)
out["intraday_leg_replay"] = {k: {"per_year": round(float(s.mean() * 252), 4), "sharpe": round(float(s.mean() / s.std() * 252 ** .5), 2), "t": round(float(t_stat(s)), 2)} for k, s in {"all": p, "2016-2021": p[:"2021"], "2022+": p["2022":], "after_paper_2024-06": p["2024-06":]}.items()}
free, _ = R.replay(A.data, A.sig, legs="day", keep_trades=False, bp=0)
out["intraday_leg_replay"]["cagr_by_cost_bp"] = {b: round(R.summary(R.replay(A.data, A.sig, legs="day", keep_trades=False, bp=b * 1e-4)[0])["cagr"], 4) for b in (0, .5, 1, 2, 3)}
out["whole_strategy_cagr_by_cost_bp"] = {b: round(R.summary(R.replay(A.data, A.sig, keep_trades=False, bp=b * 1e-4)[0])["cagr"], 4) for b in (0, .5, 1, 2, 3)}

# 8 QQQM 代理：价格粗细（整数股）影响
for name, scale in (("price_x1", 1.0), ("price_x0.414", R.QQQM)):
    old, R.QQQM = R.QQQM, scale
    out.setdefault("proxy_scale", {})[name] = R.summary(R.replay(A.data, A.sig, keep_trades=False)[0])["cagr"]
    R.QQQM = old
ret = rep.nav.pct_change().fillna(rep.nav.iloc[0] / 1e4 - 1)
cash_ = z.现金.reindex(ret.index).fillna(0)
out["replay_extra"] = calm.pain(ret) | {"after_tax_29.75%": half_tax(ret), "sharpe_excess_cash": float((ret - cash_).mean() / (ret - cash_).std() * 252 ** .5), "corr_with_B": float(ret.corr(B)), "worst_week": float(((1 + ret).resample("W-FRI").prod() - 1).min()),
                      "beta_to_nasdaq": float(np.cov(ret.reindex(z.index).fillna(0), z.纳指 + z.现金)[0, 1] / (z.纳指 + z.现金).var()), "qqq_total_return_cagr": float((adj.c.iloc[-1] / adj.c[adj.index < "2016-02-01"].iloc[-1]) ** (252 / len(ret)) - 1)}
out["drawdown_windows"] = {n: round(float((s / s.cummax() - 1).min()), 4) for n, s in {"replay_2020_covid": rep.nav["2020-02":"2020-04"], "backtest_2020_covid": (1 + B).cumprod()["2020-02":"2020-04"]}.items()}
(R.OUT / "checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
