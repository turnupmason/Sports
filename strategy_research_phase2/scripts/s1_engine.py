"""阶段一：逐项修复前后对比、全部基准重算、真实 ETF 期间、代理偏差、TQQQ 跟踪、成交延迟。"""
import inspect
import json
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd

import ev
from ev import RAW, V1
from judge import row

# ---- 第一阶段 account() 的逐项修复：只改有错的那几行，其余一字不动 ----
src = inspect.getsource(V1.account).replace("def account(", "def account_fix(").replace("cache=True", "").replace("bills, times):", "bills, times, gp, tp, sp2, nx, f1, f2, f3):")
for old, new in (("now = cash + hold * p_in[i] + bil\n", "now = cash + hold * p_in[i] + bil - f1 * nav * fit * (g[i] - gp[i] - (t[i] - tp[i]) * bp / (times if f3 else 1.0) - (s[i] - sp2[i]) * fee / times)\n"),
                 ("nxt = min(size[min(i + 1, n - 1)], 2.0)", "nxt = nx[i] if f2 else min(size[min(i + 1, n - 1)], 2.0)"),
                 ("c1 = nav * fit * (t[i] * bp + s[i] * fee / times)", "c1 = nav * fit * (t[i] * bp / (times if f3 else 1.0) + s[i] * fee / times)")):
    assert src.count(old) == 1, old
    src = src.replace(old, new)
exec(compile(src, "account_fix", "exec"), scope := {"np": np, "nb": nb})
account_fix = scope["account_fix"]


def early(bk, x, times):
    """六份日内到 15:51（第 381 分钟开盘）为止的浮动毛利、成交额、卖出额，按 1 倍名义。"""
    out = []
    mk = bk.mk
    for p in V1.SIX:
        at = V1.looks(p)
        pos = mk.state(at)
        keep = at < 380
        g, t, s = V1.legpnl(pos[:, keep], x.o[:, at[keep] + 1], x.o[:, 381], x.o0)
        last = pos[:, keep][:, -1]
        px = x.o[:, 381] / x.o0
        out.append((g / times, t - abs(last) * px, s - np.maximum(last, 0) * px))
    return V1.mean_leg(out)


def bridge(desk):
    bk = V1.Book()
    V, _ = V1.versions(bk)
    rows, k = {}, bk.ok
    size = np.nan_to_num(np.minimum(.02 / bk.mk.vol(14), 2.0))
    for name in ("B", "B+"):
        leg, w, o = V[name]
        times, bills = (3.0, True) if o else (1.0, False)
        ea = early(bk, V1.market("TQQQ") if o else bk.mk, times)
        z = lambda a: np.nan_to_num(a[k]).astype(float)
        def go(f1, f2, f3):
            x = account_fix(1e4, w[k].astype(float), *map(z, leg), size[k], bk.mk.full[k], bk.mk.o0[k], bk.p_in[k], bk.mk.close[k], bk.prev[k], bk.div[k], np.r_[0.0, bk.gap[k][1:]], bk.bill[k], np.ones(k.sum()), 1.5, 1.9, .0675, 0.0, 1e-4, 3e-5, .1, 0.0, 0.0, bills, times, *map(z, ea), desk.s.nxt[k], float(f1), f2, f3)
            nav = pd.Series(x[:, 0], bk.mk.days[k])
            r = nav.pct_change()
            r.iloc[0] = nav.iloc[0] / 1e4 - 1
            return r
        base = go(0, 0, 0)
        assert abs(ev.stats(base)["年化"] - ev.stats(bk.run(leg, w, **o))["年化"]) < 1e-9
        steps = [("第一阶段原样（碎股、碎步记账）", base), ("只修 15:51 偷看 15:59 盈亏", go(1, 0, 0))]
        if o:
            steps += [("只修短债用了次日仓位", go(0, 1, 0)), ("只修 TQQQ 滑点换算", go(0, 0, 1)), ("三处都修", go(1, 1, 1))]
        opt = {} if o else {"trade": "QQQ", "bills": False}
        steps += [("换成事件引擎，代理行情，碎股", desk_p.run(lots=False, **opt).r), ("事件引擎，QQQM/SGOV 上市后用真行情，碎股", desk.run(lots=False, **opt).r), ("再按当时真实价格取整股（最终口径）", desk.run(**opt).r)]
        for n, r in steps:
            q = ev.stats(r, desk.rf)
            rows[name, n] = {a: q[a] for a in ("年化", "回撤", "夏普", "波动")} | {"和原样差（年化）": q["年化"] - ev.stats(base)["年化"]}
    return pd.DataFrame(rows).T


def setups(desk):
    """各基准在新引擎里的写法。"""
    s, z = desk.s, np.zeros(desk.s.n)
    m30 = np.arange(29, 385)
    old = {"trade": "QQQ", "bills": False}
    return {"A 半点整": old | {"at": V1.looks(0), "way": s.tranche(at=V1.looks(0))}, "B 六份": old, "C 全合": old | {"at": m30, "way": s.way(s.tranche(at=m30), 30), "w": s.sw.near()}, "B+ 修正版": {},
            "只有波段（QQQM）": {"intraday": False, "bills": False}, "只有日内（TQQQ）": {"w": z, "bills": False}, "只有日内（QQQ）": old | {"w": z}}


if __name__ == "__main__":
    desk = ev.Desk()
    desk_p = ev.Desk(desk.s, ev.build(real=False))
    b = bridge(desk)
    b.to_csv(RAW / "s1_bridge.csv", encoding="utf-8-sig")
    print(b.round(4).to_string())

    # 全部基准
    S, tab, daily = setups(desk), {}, {}
    for n, o in S.items():
        T = desk.run(**o)
        T2 = desk.run(**o, bp=2.0, fee=6e-5)
        tab[n] = row(desk, T.r, T, twice=T2.r) | {"盘中最大回撤": (1 - T.盘中最低 / T.盘中最高.cummax()).max(), "最大等效倍": T.最大等效倍.max(), "最大保证金占用倍": T.最大保证金占用倍.max()}
        daily[n] = T.r
        T.to_csv(RAW / f"s1_account_{n.split('（')[0].replace(' ', '_').replace('+', 'plus')}{'_QQQ' if 'QQQ）' in n and 'TQQQ' not in n and '日内' in n else ''}.csv", encoding="utf-8-sig")
    tab = pd.DataFrame(tab).T
    tab.to_csv(RAW / "s1_baselines.csv", encoding="utf-8-sig")
    pd.DataFrame(daily).to_csv(RAW / "s1_daily.csv", encoding="utf-8-sig")
    print(tab.astype(float).round(4).T.to_string())
    T, L = desk.run(log=True)
    L.to_parquet(RAW / "s1_orders_Bplus.parquet")

    # 真实 ETF 期间 vs 同期代理
    D3 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in desk_p.D.items()}
    q, t = D3["QQQ"], D3["TQQQ"]
    for f in "oc":
        t[f] = t["o"][:, :1] * (1 + 3 * (q[f] / q["o"][:, :1] - 1)) if f == "c" else t[f]
    t["o"] = desk_p.D["TQQQ"]["o"][:, :1] * (1 + 3 * (q["o"] / q["o"][:, :1] - 1))
    desk_s = ev.Desk(desk.s, D3)
    out = {}
    for a, z, lab in (("2016-02-01", "2020-10-13", "2016-02～2020-10（QQQM、SGOV 只能用代理）"), ("2020-10-14", ev.END, "2020-10-14 起（两只都已上市，早期成交很稀）"), ("2023-01-03", ev.END, "2023-01-03 起（都活跃，行情可靠）")):
        for n, d in (("真实 ETF（TQQQ、QQQM、SGOV）", desk), ("TQQQ 真、QQQM/SGOV 用代理", desk_p), ("全代理（三倍 QQQ 走势、QQQ 折算、BIL 折算）", desk_s)):
            T = d.run(start=a, end=z)
            nav0 = T.nav.shift().fillna(1e4)
            out[lab, n] = ev.stats(T.r, d.rf, T) | {"期末美元": T.nav.iloc[-1], "滑点＋规费美元": (T.滑点 + T.规费).sum(), "利息美元": T.利息.sum(), "分红美元": T.分红.sum()}
            if n.startswith("真实"):
                real = T.r
            out[lab, n]["和真实的日跟踪误差（年化）"] = (T.r - real).std() * 252 ** .5
    out = pd.DataFrame(out).T
    out.to_csv(RAW / "s1_real_vs_proxy.csv", encoding="utf-8-sig")
    print(out.round(4).to_string())

    # TQQQ 跟踪：当天开盘到收盘、每半小时
    k = (desk.days >= ev.START) & (desk.days <= ev.END) & desk.s.full
    q, t = desk.D["QQQ"], desk.D["TQQQ"]
    trk = {}
    for lab, a, z in (("开盘到 15:59", 0, 389), ("10:00 到 15:59", 30, 389), ("半小时（全部半点拼起来）", None, None)):
        if a is None:
            i = np.arange(30, 390, 30)
            x = (q["o"][k][:, i[1:]] / q["o"][k][:, i[:-1]] - 1).ravel()
            y = (t["o"][k][:, i[1:]] / t["o"][k][:, i[:-1]] - 1).ravel()
        else:
            x, y = q["o"][k, z] / q["o"][k, a] - 1, t["o"][k, z] / t["o"][k, a] - 1
        e = y - 3 * x
        trk[lab] = {"回归倍数": np.polyfit(x, y, 1)[0], "相关": np.corrcoef(x, y)[0, 1], "平均偏差bp": e.mean() * 1e4, "偏差标准差bp": e.std() * 1e4, "偏差绝对值P99 bp": np.quantile(abs(e), .99) * 1e4, "最大偏差bp": abs(e).max() * 1e4}
    trk = pd.DataFrame(trk).T
    trk.to_csv(RAW / "s1_tqqq_tracking.csv", encoding="utf-8-sig")
    print(trk.round(3).to_string())

    # 延迟、按成交量限量、不同本金
    ex = {}
    for d_ in (0, 1, 2, 3, 4):
        ex[f"晚 {d_} 分钟成交"] = ev.stats((T := desk.run(delay=d_)).r, desk.rf, T)
    for p in (.01, .05):
        for m in (1e4, 1e5, 1e6):
            ex[f"每单最多吃那一分钟成交量的 {p:.0%}，剩下撤掉，本金 {m:,.0f}"] = ev.stats((T := desk.run(part=p, money=m)).r, desk.rf, T, m)
    for m in (3e3, 5e3, 1e4, 2.5e4, 1e5):
        ex[f"整股，本金 {m:,.0f}"] = ev.stats((T := desk.run(money=m)).r, desk.rf, T, m)
    ex = pd.DataFrame(ex).T
    ex.to_csv(RAW / "s1_execution.csv", encoding="utf-8-sig")
    print(ex.round(4).to_string())
