"""第五阶段的小账户引擎：一本账五个格子——日内做多、日内做空（真做空 TQQQ，或改买 SQQQ）、波段、短债、月末国债。
规则和 exec_review/scripts/engine_x.py 一份时逐条相同，原版参数下逐日相等（tests/test_acct.py）；多出来的只有：做空改买反向基金、波段换三倍基金、月末把短债换成国债、不许借钱。"""
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "exec_review/scripts"))
from base import BP, E, END, FULL, MONEY, M, days, half, rf  # noqa

RES = Path(__file__).resolve().parents[1] / "results"
OUT = ["nav", "最低", "最高", "利息", "分红", "滑点", "规费", "成交额", "最大等效倍", "最低现金", "钱不够砍掉的单", "过夜的日内仓", "有反向基金的分钟", "国债市值", "当天跌幅", "开仓保证金最高", "维持保证金最高"]


@nb.njit(cache=True, nogil=True)
def walk(money, act, inv, bond, way, at, size, nxt, w, f, O, C, V, CL, DV, RT, gap, ix, bp, fee, loan, thr, swing, cap, vcap, marg, ts, band, cash_only, nlog, topup, late, tm):
    """tm：日内那只是几倍（TQQQ 3，QQQ 1）。ix：五个格子各是哪只。inv[天]：这天做空改买反向基金。bond[天]：这天收盘后短债换成国债。ts：波段那只是几倍。
    cap：等效倍数上限；vcap：占用额度上限，日内每块算 marg 块。cash_only：钱不够就少买，绝不透支。topup：月末国债借钱补满 1 倍。late：波段和短债等到 15:59 才调。"""
    n, K = len(act), len(at)
    out, log, L = np.zeros((n, 17)), np.zeros((nlog, 7)), 0
    q, d, m0, cash, nav = np.zeros(5), np.zeros(5), np.full(5, -1), money, money
    for i in range(n):
        r, full, k, share, prot = out[i], np.zeros(2), 0, -1.0, False
        ready = False
        if i:
            r[3] = min(cash, 0.0) * loan / 360 * gap[i]
            cash += r[3]
            for a in range(5):
                q[a] *= RT[ix[a], i]
                r[4] += q[a] * DV[ix[a], i]
            cash += r[4]
            for a in range(2):
                if q[a] != 0:
                    d[a], m0[a], prot = -q[a], -1, True
        lo, hi, low, top = 1e18, 0.0, cash, nav
        short = 1 if inv[i] else 0  # 0：做空的格子是 TQQQ，股数为负；1：是 SQQQ，股数为正
        for m in range(390):
            c3 = 2 if m == 389 else (1 if m == 381 else 0)
            for sell in (True, False):
                for a in range(5):
                    x = d[a]
                    if x == 0 or (x < 0) != sell or m <= m0[a]:
                        continue
                    s = ix[a] if a != 1 or q[1] + x > 0 or q[1] > 0 else ix[0]
                    px = O[s, i, m]
                    if np.isnan(px):
                        continue
                    if abs(x) > V[s, i, m]:
                        x = np.sign(x) * np.floor(V[s, i, m])
                    if cash_only and x > 0 and x * px * (1 + bp[s, c3]) > cash:
                        z = max(np.floor(cash / (px * (1 + bp[s, c3]))), 0.0)
                        r[10] += (x - z) * px
                        d[a] = x = z
                    if x == 0:
                        continue
                    sl, fe = abs(x) * px * bp[s, c3], max(-x, 0.0) * px * fee
                    cash -= x * px + sl + fe
                    q[a] += x; d[a] -= x
                    r[5] += sl; r[6] += fe; r[7] += abs(x) * px
                    low = min(low, cash)
                    if L < nlog:
                        log[L, 0], log[L, 1], log[L, 2], log[L, 3], log[L, 4], log[L, 5], log[L, 6] = i, m, a, s, x, px, sl + fe
                    L += 1
            v = cash
            P = np.zeros(5)
            for a in range(5):
                s = ix[0] if a == 1 and q[1] < 0 else ix[a]
                P[a] = C[s, i, m]
                v += q[a] * P[a] if q[a] != 0 else 0.0
            if act[i] or m < 210:
                lo, hi = min(lo, v), max(hi, v)
                r[8] = max(r[8], ((q[0] * P[0] + abs(q[1]) * P[1]) * tm + q[2] * P[2] * ts) / v)
                r[12] += q[1] > 0
                top = max(top, v)
                r[14] = max(r[14], 1 - v / top)
                calm = (q[2] * P[2]) * (.5 if ts == 1 else .75) + (q[3] * P[3] + q[4] * P[4]) * .5
                keep = (q[2] * P[2]) * (.3 if ts == 1 else .75) + (q[3] * P[3] + q[4] * P[4]) * .3
                hot = q[0] * P[0] * .75 + (q[1] * P[1] * .75 if q[1] > 0 else -q[1] * P[1])
                if tm == 1:
                    hot = (q[0] * P[0] + abs(q[1]) * P[1]) * .3
                r[15], r[16] = max(r[15], (calm + hot) / v), max(r[16], (keep + hot) / v)
            prot = prot and (q[0] != 0 or q[1] != 0)
            if not act[i]:
                continue
            P[1] = C[ix[1], i, m] if short else C[ix[0], i, m]
            Ev = f * v
            sv = (q[2] + d[2]) * P[2]
            bills = (q[3] + d[3]) * P[3] + (q[4] + d[4]) * P[4]
            if k < K and m == at[k]:
                g = way[i, k]
                if not prot and not np.isnan(g):
                    if not ready:
                        o = np.full(2, np.nan)
                        for z in range(2):
                            for j in range(m + 1):
                                if not np.isnan(O[ix[z], i, j]):
                                    o[z] = O[ix[z], i, j]
                                    break
                        ready = True
                        u = min(min(Ev * size[i], max(cap * Ev - sv * ts, 0.0)) / tm, max(vcap * Ev - sv - max(bills - vcap * (1 - f) * v, 0.0), 0.0) / marg)
                        full[0], full[1] = u / o[0], u / (o[1] if short else o[0])
                    h = (q[0] + d[0]) / full[0] if full[0] > 0 else 0.0
                    h -= abs(q[1] + d[1]) / full[1] if full[1] > 0 else 0.0
                    z = 0 if g >= 0 else 1
                    x = np.rint(full[z] * abs(g))
                    t = x / full[z] * (1 if z == 0 else -1) if full[z] > 0 else 0.0
                    if not (thr > 0 and x != 0 and abs(t - h) < thr - 1e-9 / max(full[z], 1e-9)):
                        for a in range(2):
                            y = (x if a == z else 0.0) * (-1.0 if a == 1 and not short else 1.0)
                            y -= q[a] + d[a]
                            if abs(y) > 1e-9:
                                if d[a] == 0:
                                    m0[a] = m
                                d[a] += y
                k += 1
            if m == 380 and not np.isnan(w[i]):
                share = min(w[i] * swing, cap)
            if m == 388:
                for a in range(2):
                    if q[a] + d[a] != 0:
                        if d[a] == 0:
                            m0[a] = m
                        d[a] = -q[a]
            if (m == 380 and not late or m == 388) and share >= 0:
                h = q[2] + d[2]
                want = np.floor(Ev * share / ts / P[2])
                if abs(want - h) * P[2] * ts <= band * Ev:
                    want = h
                y = want * P[2]
                need = f * marg * min(nxt[i], max(cap - y * ts / Ev, 0.0)) / tm
                sp = max(min(1.0 if topup and bond[i] else .98 - y / v, vcap - y / v - need), 0.0)
                b, c = (4, 3) if bond[i] else (3, 4)
                hB = q[b] + d[b]
                tB = np.floor(v * sp / P[b])
                if tB > 0 and abs(tB - hB) * P[b] <= .05 * v:
                    tB = hB
                i_ = (q[0] + d[0]) * P[0] * marg + abs(q[1] + d[1]) * P[1] * marg
                if want > h:
                    old = (q[c] + d[c]) * P[c]  # 换基金那天，旧的还没卖掉也算占着额度，波段照平时等到 15:59
                    bv = max((tB if tB < hB or want - h > tB - hB else hB) * P[b] - vcap * (1 - f) * v, 0.0) if old == 0 else max(old - vcap * (1 - f) * v, 0.0)
                    want = h + min(want - h, max(np.floor(max(vcap * Ev - i_ - bv, 0.0) / P[2]) - h, 0.0))
                if tB > hB:
                    tB = hB + min(tB - hB, max(np.floor(max(vcap * v - want * P[2] - i_, 0.0) / P[b]) - hB, 0.0))
                for a, y in ((2, want), (b, tB), (c, 0.0)):
                    y -= q[a] + d[a]
                    if abs(y) > 1e-9:
                        if d[a] == 0:
                            m0[a] = m
                        d[a] += y
        nav = cash
        for a in range(5):
            s = ix[0] if a == 1 and q[1] < 0 else ix[a]
            nav += q[a] * CL[s, i]
            d[a] = 0.0
        r[0], r[1], r[2], r[9], r[11], r[13] = nav, min(lo, nav), max(hi, nav), low, abs(q[0]) + abs(q[1]), q[4] * CL[ix[4], i]
    return out, log[:min(L, nlog)]


def window(sym_days=days, last=5):
    """收盘后该拿国债的日子：每月倒数第 6 天收盘起，到倒数第 2 天收盘止（拿最后 5 天的涨跌）。"""
    k = pd.Series(1, sym_days).groupby([sym_days.year, sym_days.month]).cumcount(ascending=False).to_numpy()  # 0＝月末
    z = (k >= 1) & (k <= last)
    z[-6:] = False  # 样本最后一个月没走完，不知道哪天是月末，不做
    return z


NAMES = ("TQQQ", "SQQQ", "QQQM", "SGOV", "IEF", "TLT", "QQQ")


def run(f=1.0, thr=.4, inv=False, bond=None, roth=False, s=1.0, topup=False, loan=None, late=False, tilt=None, bp=None, start=FULL, end=END, money=MONEY, log=False, day=None, share=None, lim=(1.9, 2.0), fund="TQQQ", way=None):
    """way：原始方向（天 × 时刻），None 就是在用的。fund：日内买卖哪只，TQQQ 或 QQQ。day：白天合计最多几倍，None 就是 1.9×s，波段和过夜不受它管。share：波段直接指定每天几倍（一个数或每天一个），不看四条规则。lim：（额度上限，日内一块算几块）；(3.0, 10/3) 就是全部维持保证金不过净值九成（TQQQ 按 100%、别的按 30%）。inv：做空改买 SQQQ（True 天天，或每天一个真假）。bond：None 或 "IEF"、"TLT"。roth：不借钱、不做空、波段用 TQQQ。s：日内风险、波段、总上限一起放大几倍，保证金额度不跟着放。topup：月末国债借钱补到 1 倍。tilt：每天日内仓乘几，上限照旧 2 倍。"""
    k = np.asarray((days >= start) & (days <= end))
    j = {s: a for a, s in enumerate(NAMES)}
    g = M.signals("QQQ")
    W = M.way(g["base"] if way is None else way)[k]
    W[g["stale"][k][:, np.arange(len(M.DEC))]] = np.nan
    sw = np.where(g["stale380"], np.nan, g["rules"].mean(1))[k]
    if share is not None:
        sw = np.broadcast_to(np.asarray(share, float), len(days))[k] / (1.5 * s)
    O, C, V, CL, DV, RT = (x[:, k] for x in E.block(NAMES))
    gap = np.r_[0, np.diff(days[k].values).astype("timedelta64[D]").astype(float)]
    iv = np.broadcast_to(inv or roth, len(days))[k].astype(np.bool_)
    bd = window()[k] if bond else np.zeros(k.sum(), np.bool_)
    cc = M.CFG["costs"]
    ix = np.array([j[fund], j["SQQQ"], j["TQQQ" if roth else "QQQM"], j["SGOV"], j[bond or "IEF"]])
    o, lg = walk(money, ~half[k], iv, bd, W, M.DEC, np.minimum(g["size"] * (1 if tilt is None else tilt), 2.0)[k] * s, g["nxt"][k] * s, sw, float(f), O, C, V, CL, DV, RT, gap, ix, E.costs(bp or BP, NAMES), float(cc["sell_fee"]), float(loan or cc["loan_rate"]),
                 float(thr), 1.5 * s, day or 1.9 * s, *((1.0, 1.0) if roth else lim), 3.0 if roth else 1.0, .1, bool(roth), 400_000 if log else 1, bool(topup), bool(late), 3.0 if fund == "TQQQ" else 1.0)
    T = pd.DataFrame(o, days[k], OUT)
    T["r"] = T.nav / T.nav.shift().fillna(money) - 1
    T.attrs["money"] = money
    if not log:
        return T
    lg = pd.DataFrame(lg, columns=["天", "分钟", "格子", "品种", "股数", "价", "成本"])
    return T, lg.assign(日期=days[k][lg.天.astype(int)], 代码=np.array(NAMES)[lg.品种.astype(int)])


def line(T, r=None):
    r = T.r if r is None else r
    e, y = (1 + r).cumprod(), lambda a: (1 + r[str(a)]).prod() - 1
    x = r - rf.reindex(r.index)
    return {"年化": e.iloc[-1] ** (252 / len(r)) - 1, "波动": r.std() * 252 ** .5, "夏普": x.mean() / x.std() * 252 ** .5, "盘中回撤": (1 - T.最低 / T.最高.cummax()).max(), "最差一天": r.min(), "2018": y(2018), "2022": y(2022), "最大等效倍": T.最大等效倍.max(), "开仓保证金最高": T.开仓保证金最高.max(), "维持保证金最高": T.维持保证金最高.max(), "最低现金占比": (T.最低现金 / T.nav).min(), "成本年": ((T.滑点 + T.规费) / T.nav.shift().fillna(MONEY)).mean() * 252, "过夜的日内仓": (T.过夜的日内仓 > 0).sum(), "砍单": T.钱不够砍掉的单.sum()}
