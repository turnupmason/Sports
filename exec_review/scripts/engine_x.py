"""【可执行性版】由 patch_engine.py 从 engine_fix.py 生成，差异见 engine_x.diff。默认参数逐单等于 engine_fix。
加了什么：①不许新开空（ban：当天第几分钟起没券）、强制买回、开空被拒、反手只平不反、预约费 ②每一单可用自己的真实报价和对手量 ③只让 15:59 的单晚到
④撤单状态不明跨日保留，对完账才许开仓 ⑤基金成立前换成真能买的基金或现金 ⑥多空、现金、每分钟净值分开记账。
无论怎么限空，平多、买回空仓、15:59 强平都照常下单。

【复核版】在 strategy_research_phase3/Engine/engine3.py 上改，差异见 engine3.diff。fix=False 时逐日逐单等于原版。
改了什么：①15:59 没有真实成交就不成交，不再按估值价补 ②15:59 也受参与率和延迟约束 ③收盘没成交的当日单作废，剩下的日内仓过夜，第二天一有真实成交先平掉，平完才许开新仓
④改单要等撤单回报（cxl 分钟），回报没到之前不发新单，记“终态不明” ⑤估值价（C、CL）只用来算净值。

第三阶段事件引擎：一本账、多只 ETF、一分钟一分钟往前走。
每只 ETF 一份（sleeve）：日内腿用 I 成交，波段腿用 S 成交，闲钱共用一只短债。份额 f（占净值几成）事先给定，每份在自己的份额里照冻结规则算仓位。
次序：①挂着的单遇到这一分钟真有成交才按开盘价成交，否则继续挂 ②改现金持仓 ③按收盘价估值 ④判断下单，最早下一分钟成交。
只有一份、f=1 时逐单等于第二阶段的独立重放（Tests/test_engine3.py）。"""
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "strategy_research_phase3/Engine"))
import market as M  # noqa
from market import CFG, DEC, END, START

LOG = ["天", "判断分钟", "成交分钟", "份", "腿", "股数", "价", "滑点", "规费", "现金后", "原仓", "目标", "满仓", "那分钟成交量", "状态"]  # 状态：0 全部成交，1 只成交一部分，2 按估值价假成交（只有原版会出现），3 收盘没成交作废，4 次日补平
OUT = ["nav", "利息", "分红", "短债毛利", "滑点", "规费", "日内成交额", "波段成交额", "短债成交额", "盘中最低", "盘中最高", "最大等效倍", "最大净敞口倍", "最大保证金倍", "最低现金", "超1.9分钟", "超2.0分钟", "超限盈亏", "没成交的单", "等了的单", "收盘等效倍", "超限最差", "1551后最大", "1551前最大", "作废的单", "部分成交的单", "补平的单", "终态不明", "收盘残留日内倍", "借券费", "隔夜盈亏", "短债分红"]


@nb.njit(cache=True, nogil=True)
def settle_on(x, h, thr, full):
    """A2 的动不动（和冻结的 ev.py 同一条式子）：目标 x、现仓 h 差不到 满仓×thr 就留在 h；目标是 0 一律清仓。"""
    return h if thr > 0 and x != 0 and abs(x - h) < thr * full - 1e-9 else x


@nb.njit(cache=True, nogil=True)
def walk(money, act, way, at, size, nxt, w, f, O, C, V, CL, DV, RT, gap, I, S, B, times, marg, bills, swing, cap, gcap, loan, bp, fee, band, lots, part, thr, strict, trim, mode, delay, fix, borrow, cxl, nlog, ban, buyin, rej, noflip, locate, dend, recon, cashr, SI, BI, bon, XB, XS, KB, KS, keep):
    """way[份,天,次]（空值＝行情停了，这次不动）；w[份,天] 波段目标 0–1（空值同理）；bp[品种,3]：平时、15:51、15:59 每边成本。
    strict：15:51 按真实等效倍数算剩余额度；trim：每次判断都把等效总敞口压回 cap；mode：0 照旧，1 波段只在 15:59 调，2 日内 15:51 先平。"""
    N, n, K = len(I), len(act), len(at)
    out, pnl = np.zeros((n, 32)), np.zeros((n, N, 4))
    log = np.zeros((nlog, 15))
    mv = np.zeros((n, 390, 4)) if keep else np.zeros((1, 1, 4))  # 每分钟：日内市值（带正负）、波段市值、短债市值、现金
    ls = np.zeros((n, 9))  # 多头毛利、空头毛利、多头成本、空头成本、有空仓的分钟、空仓最大等效倍、新开空金额、预约费、换基金成本
    mk, unk, S, B = np.zeros(N), np.zeros(N, nb.boolean), SI[:, 0].copy(), BI[0]
    prot, cx, nx = np.zeros(N, nb.boolean), np.full(N, -1), np.zeros(N)  # 补平中；撤单回报几点到；回报到了以后的目标
    L = 0
    cash, qB, dB, mB = money, 0.0, 0.0, -1
    qI, qS, dI, dS = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    mI, mS = np.full(N, -1), np.full(N, -1)
    tI, tS = np.zeros(N), np.zeros(N)
    fullq, ready, share, want = np.zeros(N), np.zeros(N, nb.boolean), np.full(N, -1.0), np.zeros(N)
    nav, prev = money, 0.0
    for i in range(n):
        r = out[i]
        if i:
            it = min(cash, 0.0) * loan / 360 * gap[i] + max(cash, 0.0) * cashr[i]
            cash += it
            r[1] = it
            for a in range(N):
                if qI[a] != 0:  # 昨天没平掉的日内仓：拆股、分红、借券费照算，开盘先平
                    z = I[a]
                    fe = max(-qI[a], 0.0) * CL[z, i - 1] * borrow / 360 * gap[i]
                    pnl[i, a, 0] -= qI[a] * CL[z, i - 1]
                    qI[a] *= RT[z, i]
                    d = qI[a] * DV[z, i]
                    cash += d - fe; r[2] += d; r[29] += fe; pnl[i, a, 0] += d; pnl[i, a, 2] += fe
                    mk[a] = CL[z, i - 1] / RT[z, i]; ls[i, 0 if qI[a] > 0 else 1] += d; ls[i, 3] += fe
                    if fix:
                        prot[a], dI[a], mI[a], tI[a] = True, -qI[a], recon - 1 if unk[a] else -1, 0.0
                s = S[a]
                qS[a] *= RT[s, i]
                if qS[a] != 0:
                    d = qS[a] * DV[s, i]
                    cash += d; r[2] += d; pnl[i, a, 1] += d
            qB *= RT[B, i]
            cash += qB * DV[B, i]; r[2] += qB * DV[B, i]; dvb = qB * DV[B, i]
        else:
            dvb = 0.0
        r[31] = dvb
        for a in range(N):
            if i:
                pnl[i, a, 1] -= qS[a] * CL[S[a], i - 1] / RT[S[a], i]
            ready[a], share[a], fullq[a] = False, -1.0, 0.0
        if i:
            r[3] -= qB * CL[B, i - 1] / RT[B, i]
        # 换基金：开盘第一笔卖旧买新，两边都付成本
        for a in range(N + 1):
            old, new = (S[a], SI[a, i]) if a < N else (B, BI[i])
            q0 = qS[a] if a < N else qB
            if old != new and q0 != 0:
                p0, p1 = 0.0, 0.0
                for j in range(390):
                    p0 = O[old, i, j] if p0 == 0 and not np.isnan(O[old, i, j]) else p0
                    p1 = O[new, i, j] if p1 == 0 and not np.isnan(O[new, i, j]) else p1
                q1 = np.floor(q0 * p0 * (1 - bp[old, 0] - bp[new, 0] - fee) / p1)
                sl, fe = q0 * p0 * bp[old, 0] + q1 * p1 * bp[new, 0], q0 * p0 * fee
                cash += q0 * p0 - q1 * p1 - sl - fe
                r[4] += sl; r[5] += fe; ls[i, 8] += sl + fe
                if a < N:
                    pnl[i, a, 1] += q0 * p0 - q1 * p1; pnl[i, a, 3] += sl + fe; qS[a] = q1; r[7] += q0 * p0 + q1 * p1
                else:
                    r[3] += q0 * p0 - q1 * p1; qB = q1; r[8] += q0 * p0 + q1 * p1
            if a < N:
                S[a] = new
            else:
                B = new
        bn, located = ban[i], 0.0
        lo, hi, g1, g2, g3, low, prev, k = 1e18, 0.0, 0.0, 0.0, 0.0, cash, nav, 0
        over = False
        r[21] = 0.0
        for m in range(390):
            # ①② 成交
            c3 = 2 if m == 389 else (1 if m == 381 else 0)
            end = m == 389
            for a in range(N):
                if cx[a] >= 0 and m >= cx[a]:  # 撤单回报到了：按真实持仓重新算要下多少
                    dI[a], mI[a], tI[a], cx[a] = nx[a] - qI[a], m - 1, nx[a], -1
                if dI[a] != 0 and m > mI[a] + (0 if end and not fix else delay) + (dend if mI[a] == 388 else 0):
                    s, st = I[a], 4 if prot[a] else 0
                    px, q = O[s, i, m], dI[a]
                    if q < 0 and m >= bn and qI[a] + q < min(qI[a], 0.0):  # 单子还没成交就没券了：只成交平多的部分，剩下的撤掉
                        q = min(qI[a], 0.0) - qI[a]
                        dI[a] = q; tI[a] = min(qI[a], 0.0)
                        if q == 0:
                            continue
                    if np.isnan(px) and end and not fix:
                        px = C[s, i, m]; r[18] += 1; st = 2
                    if not np.isnan(px):
                        top = part * V[s, i, m] if part > 0 and (fix or not end) else np.inf
                        b = bp[s, c3]
                        if len(XB) > 1:
                            x = XB[i, m] if q > 0 else XS[i, m]
                            b = b if np.isnan(x) else x
                        if len(KB) > 1:
                            x = KB[i, m] if q > 0 else KS[i, m]
                            top = top if np.isnan(x) else min(top, x)
                        if abs(q) > top:
                            q = np.sign(q) * np.floor(top); st = 1; r[25] += 1
                        if q != 0:
                            sl, fe = abs(q) * px * b, max(-q, 0.0) * px * fee
                            q0 = qI[a]
                            if q0 != 0:
                                ls[i, 0 if q0 > 0 else 1] += q0 * (px - mk[a])
                            mk[a] = px
                            z = min(abs(q), abs(q0)) if q * q0 < 0 else 0.0  # 过零的单按股数拆：先平旧仓，剩下的算新仓
                            if z > 0:
                                ls[i, 2 if q0 > 0 else 3] += (sl + fe) * z / abs(q)
                            ls[i, 2 if q > 0 else 3] += (sl + fe) * (abs(q) - z) / abs(q)
                            ls[i, 6] += (abs(q) - z) * px if q < 0 else 0.0
                            cash -= q * px + sl + fe
                            r[4] += sl; r[5] += fe; r[6] += abs(q) * px; r[19] += m > mI[a] + 1 + delay
                            pnl[i, a, 0] -= q * px; pnl[i, a, 2] += sl + fe
                            if L < nlog:
                                log[L, 0], log[L, 1], log[L, 2], log[L, 3], log[L, 4], log[L, 5], log[L, 6], log[L, 7], log[L, 8], log[L, 9], log[L, 10], log[L, 11], log[L, 12] = i, mI[a], m, a, 0, q, px, sl, fe, cash, qI[a], tI[a], fullq[a]
                                log[L, 13], log[L, 14] = V[s, i, m], st
                            r[26] += prot[a]
                            L += 1
                            qI[a] += q; dI[a] -= q
            for sell in (True, False):  # 先卖后买，只影响当中的最低现金
                for a in range(N + 1):
                    if a < N:
                        s, q, m0 = S[a], dS[a], mS[a]
                    else:
                        s, q, m0 = B, dB, mB
                    if q == 0 or (q < 0) != sell or m <= m0 + (0 if end and not fix else delay) + (dend if m0 == 388 else 0):
                        continue
                    px, st = O[s, i, m], 0
                    if np.isnan(px) and end and not fix:
                        px = C[s, i, m]; r[18] += 1; st = 2
                    if np.isnan(px):
                        continue
                    if part > 0 and (fix or not end) and abs(q) > part * V[s, i, m]:
                        q = np.sign(q) * np.floor(part * V[s, i, m]); st = 1; r[25] += 1
                        if q == 0:
                            continue
                    sl, fe = abs(q) * px * bp[s, c3], max(-q, 0.0) * px * fee
                    cash -= q * px + sl + fe
                    low = min(low, cash)
                    r[4] += sl; r[5] += fe; r[19] += m > m0 + 1 + delay
                    if L < nlog:
                        log[L, 0], log[L, 1], log[L, 2], log[L, 3], log[L, 4], log[L, 5], log[L, 6], log[L, 7], log[L, 8], log[L, 9] = i, m0, m, a, 1 if a < N else 2, q, px, sl, fe, cash
                        log[L, 10], log[L, 11] = (qS[a], tS[a]) if a < N else (qB, qB + dB)
                        log[L, 13], log[L, 14] = V[s, i, m], st
                    L += 1
                    if a < N:
                        qS[a] += q; dS[a] -= q; r[7] += abs(q) * px
                        pnl[i, a, 1] -= q * px; pnl[i, a, 3] += sl + fe
                    else:
                        qB += q; dB -= q; r[8] += abs(q) * px
                        r[3] -= q * px
            # ③ 估值
            v, gross, net, mar = cash, 0.0, 0.0, 0.0
            for a in range(N):
                x, y = qI[a] * C[I[a], i, m] if qI[a] != 0 else 0.0, qS[a] * C[S[a], i, m] if qS[a] != 0 else 0.0
                v += x + y
                if qI[a] != 0:
                    p = C[I[a], i, m]
                    ls[i, 0 if qI[a] > 0 else 1] += qI[a] * (p - mk[a]); mk[a] = p
                if keep:
                    mv[i, m, 0] += x; mv[i, m, 1] += y
                gross += abs(x) * times[a] + y; net += x * times[a] + y; mar += abs(x) * marg[a] + y
            y = qB * C[B, i, m] if qB != 0 else 0.0
            v += y; mar += y
            if keep:
                mv[i, m, 2], mv[i, m, 3] = y, cash
            for a in range(N):
                if qI[a] < 0:
                    ls[i, 4] += 1
                    ls[i, 5] = max(ls[i, 5], -qI[a] * C[I[a], i, m] * times[a] / v)
            if act[i] or m < 210:
                lo, hi = min(lo, v), max(hi, v)
                g1, g2, g3 = max(g1, gross / v), max(g2, abs(net) / v), max(g3, mar / v)
                if over:
                    r[17] += v - prev; r[21] = min(r[21], v / prev - 1)
                over = gross > 1.9 * v
                r[15] += over; r[16] += gross > 2.0 * v
                if m >= 381:
                    r[22] = max(r[22], gross / v)
                else:
                    r[23] = max(r[23], gross / v)
            if m == 0:
                r[30] = v / nav - 1
            prev = v
            for a in range(N):
                prot[a] = prot[a] and qI[a] != 0
            if not act[i]:
                continue
            if m == buyin[i]:  # 券商强制买回：空仓全买回，当天不许再开
                bn = min(bn, m)
                for a in range(N):
                    if qI[a] < 0:
                        dI[a], mI[a], tI[a], cx[a] = -qI[a], m, 0.0, -1
            # ④ 判断下单。held 连同已下未成的单
            F = 0.0
            for a in range(N):
                F += f[a, i]
            if F <= 0 and not (m == 380 or m == 388):
                F = 1.0
            if k < K and m == at[k]:
                base, inc = 0.0, 0.0
                for a in range(N):
                    pI, h = C[I[a], i, m], qI[a] + dI[a]
                    want[a] = h
                    E = f[a, i] * v
                    sv = (qS[a] + dS[a]) * C[S[a], i, m] if qS[a] + dS[a] != 0 else 0.0
                    bv = max((qB + dB) * C[B, i, m] - cap * max(1 - F, 0.0) * v, 0.0) * f[a, i] / F  # 没分出去的本金先装短债，装不下的才占各份额度
                    if not prot[a] and cx[a] < 0 and not (unk[a] and m < recon) and not np.isnan(way[a, i, k]) and (E > 0 or h != 0):  # 没平干净、终态不明时不开新仓
                        if not ready[a]:
                            o0 = np.nan
                            for j in range(m + 1):
                                if not np.isnan(O[I[a], i, j]):
                                    o0 = O[I[a], i, j]
                                    break
                            if not np.isnan(o0):
                                ready[a] = True
                                fullq[a] = min(min(E * size[a, i], max(cap * E - sv, 0.0)) / times[a], max(cap * E - sv - bv, 0.0) / marg[a]) / o0
                        x = fullq[a] * way[a, i, k]
                        x = np.rint(x) if lots else x
                        x = settle_on(x, h, thr, fullq[a])
                        if trim:
                            top = max(cap * E - sv, 0.0) / (times[a] * pI)
                            top = np.floor(top) if lots else top
                            x = min(max(x, -top), top)
                        if x < 0 and h > 0 and noflip:
                            x = 0.0
                        if x < min(h, 0.0):
                            if rej[i, k] == 2 and h > 0:
                                x = h
                            elif m >= bn or rej[i, k] > 0:
                                x = min(h, 0.0)
                            if locate > 0 and -x > located:
                                fe = (-x - located) * pI * locate
                                cash -= fe; ls[i, 7] += fe; located = -x
                        want[a] = x
                    g0, g_ = abs(h) * pI * times[a] if h != 0 else 0.0, abs(want[a]) * pI * times[a] if want[a] != 0 else 0.0
                    base += min(g0, g_) + sv; inc += max(g_ - g0, 0.0)
                lam = 1.0
                if inc > 0 and base + inc > gcap * v:
                    lam = max(gcap * v - base, 0.0) / inc
                for a in range(N):
                    h = qI[a] + dI[a]
                    if lam < 1 and abs(want[a]) > abs(h):
                        z = h if h * want[a] >= 0 else 0.0
                        want[a] = z + (want[a] - z) * lam
                        want[a] = np.trunc(want[a]) if lots else want[a]
                    if abs(want[a] - h) > 1e-9:
                        if cxl > 0 and dI[a] != 0:
                            cx[a], nx[a] = m + 1 + cxl, want[a]
                            continue
                        if dI[a] == 0:
                            mI[a] = m
                        dI[a] += want[a] - h; tI[a] = want[a]
                k += 1
            if (m == 380 and mode != 1) or m == 388:
                if m == 388 or mode == 2:
                    for a in range(N):
                        if cx[a] >= 0 or (cxl > 0 and dI[a] != 0 and dI[a] != -qI[a]):  # 还有单子没收到终态：先撤，等回报
                            cx[a], nx[a] = cx[a] if cx[a] >= 0 else m + 1 + cxl, 0.0
                            continue
                        if qI[a] + dI[a] != 0:
                            if dI[a] == 0:
                                mI[a] = m
                            dI[a] = -qI[a]; tI[a] = 0.0
                    if mode == 2:
                        k = K
            if m == 380:
                for a in range(N):
                    if not np.isnan(w[a, i]):
                        share[a] = min(w[a, i] * swing, cap)
            if (m == 380 and mode != 1) or m == 388:
                pB = C[B, i, m]
                SH, need, base, inc, any_ = 0.0, 0.0, 0.0, 0.0, False
                for a in range(N):
                    pS, h, E = C[S[a], i, m], qS[a] + dS[a], f[a, i] * v
                    want[a] = h
                    any_ = any_ or share[a] >= 0
                    if share[a] >= 0 and (E > 0 or h != 0):
                        x = E * min(share[a], cap) / pS
                        x = np.floor(x) if lots else x
                        if not (E > 0 and abs(x - h) * pS <= band * E):
                            want[a] = x
                    y = want[a] * pS if want[a] != 0 else 0.0
                    SH += y / v
                    if E > 0:
                        need += f[a, i] * marg[a] * min(nxt[a, i], max(cap - y / E, 0.0)) / times[a]
                if not any_:
                    continue
                tB, hB = qB + dB, qB + dB
                if bills and bon[i]:
                    sp = max(min(.98 - SH, cap * max(F, 1.0) - SH - need), 0.0)
                    tB = v * sp / pB
                    tB = np.floor(tB) if lots else tB
                    if tB > 0 and abs(tB - hB) * pB <= .05 * v:
                        tB = hB
                buyfirst = N == 1 and want[0] - (qS[0] + dS[0]) > tB - hB  # 单份时照机器人：变动小的先下
                gS = 0.0
                for a in range(N):
                    pS, h, E = C[S[a], i, m], qS[a] + dS[a], f[a, i] * v
                    pI = C[I[a], i, m]
                    i_ = abs(qI[a] + dI[a]) * pI * (times[a] if strict else marg[a]) if qI[a] + dI[a] != 0 else 0.0
                    if want[a] > h:
                        bv = max((tB if (tB < hB or buyfirst) else hB) * pB - cap * max(1 - F, 0.0) * v, 0.0) * f[a, i] / max(F, 1e-9)
                        rm = max(cap * E - i_ - bv, 0.0) / pS
                        rm = np.floor(rm) if lots else rm
                        want[a] = h + min(want[a] - h, max(rm - h, 0.0))
                    y0, y1 = h * pS if h != 0 else 0.0, want[a] * pS if want[a] != 0 else 0.0
                    base += min(y0, y1) + (abs(qI[a] + dI[a]) * pI * times[a] if qI[a] + dI[a] != 0 else 0.0); inc += max(y1 - y0, 0.0)
                lam = max(gcap * v - base, 0.0) / inc if inc > 0 and base + inc > gcap * v else 1.0
                used = 0.0
                for a in range(N):
                    pS, h = C[S[a], i, m], qS[a] + dS[a]
                    if lam < 1 and want[a] > h:
                        want[a] = h + (np.floor((want[a] - h) * lam) if lots else (want[a] - h) * lam)
                    if abs(want[a] - h) > 1e-9:
                        if dS[a] == 0:
                            mS[a] = m
                        dS[a] += want[a] - h; tS[a] = want[a]
                    used += (want[a] * pS if want[a] != 0 else 0.0) + (abs(qI[a] + dI[a]) * C[I[a], i, m] * marg[a] if qI[a] + dI[a] != 0 else 0.0)
                if tB > hB:
                    rm = max(cap * max(F, 1.0) * v - used, 0.0) / pB
                    rm = np.floor(rm) if lots else rm
                    tB = hB + min(tB - hB, max(rm - hB, 0.0))
                if abs(tB - hB) > 1e-9:
                    if dB == 0:
                        mB = m
                    dB += tB - hB
        # 收盘
        nav = cash
        g = 0.0
        if fix:  # 当日单收盘作废；终态不明的记下来
            for a in range(N + 1):
                for leg in range(2):
                    q = dB if a == N else (dI[a] if leg == 0 else dS[a])
                    if q == 0 or (a == N and leg == 1):
                        continue
                    r[24] += 1
                    if L < nlog:
                        log[L, 0], log[L, 1], log[L, 2], log[L, 3], log[L, 4], log[L, 5], log[L, 9], log[L, 14] = i, mB if a == N else (mI[a] if leg == 0 else mS[a]), 390, a, 2 if a == N else leg, q, cash, 3
                        log[L, 10] = qB if a == N else (qI[a] if leg == 0 else qS[a])
                    L += 1
                if a < N:
                    r[27] += cx[a] >= 0; unk[a] = cx[a] >= 0
                    dI[a], dS[a], cx[a] = 0.0, 0.0, -1
                else:
                    dB = 0.0
        for a in range(N):
            y = qS[a] * CL[S[a], i] if qS[a] != 0 else 0.0
            nav += y; g += y
            pnl[i, a, 1] += y
            if qI[a] != 0:
                z = qI[a] * (CL[I[a], i] if fix else C[I[a], i, 389])
                nav += z; pnl[i, a, 0] += z; ls[i, 0 if qI[a] > 0 else 1] += z - qI[a] * mk[a]; r[28] += abs(z) * times[a]
        y = qB * CL[B, i] if qB != 0 else 0.0
        nav += y; r[3] += y
        prev = nav
        r[0], r[9], r[10], r[11], r[12], r[13], r[14], r[20] = nav, min(lo, nav), max(hi, nav), g1, g2, g3, low, g / nav
        r[28] /= nav
    return out, pnl, log[:min(L, nlog)], L, ls, mv


# ---------- 装数据 ----------
_px, _lock = {}, threading.Lock()


def px(sym):
    with _lock:
        if sym not in _px:
            _px[sym] = M.price(sym)
        return _px[sym]


@lru_cache(8)
def block(syms):
    """几只品种叠成 品种×天×390。"""
    P = [px(s) for s in syms]
    n = len(M.cal()[0])
    C = np.stack([p["c"] for p in P])
    CL = np.stack([p["close"] for p in P])
    return np.stack([p["o"] for p in P]), np.nan_to_num(C, nan=0.0), np.stack([p["v"] for p in P]), np.nan_to_num(CL), np.stack([p["div"] for p in P]), np.stack([p["ratio"] for p in P])


BPC = {}


def costs(bp, syms):
    """bp：一个数，或 {代码: 数 或 (平时, 15:51, 15:59)}。单位 bp。"""
    out = np.zeros((len(syms), 3))
    for j, s in enumerate(syms):
        x = bp if np.isscalar(bp) else bp[s]
        out[j] = x
    return out * 1e-4


def measured(times=1.0):
    """实测成本表。没量到的品种直接报错，不拿 1bp 冒充。"""
    if not BPC:
        import json
        d = json.loads((M.HERE / "configs/cost_model.json").read_text())["bp"]
        BPC.update({k: (v["normal"], v["swing_1551"], v["flat_1559"]) for k, v in d.items()})
    return {k: tuple(np.array(v) * times) for k, v in BPC.items()}


FIRST = {"QQQ": ("TQQQ", "QQQM", 3.0, 2.0)}  # 原策略的真实成交品种


def run(syms, kind="six", w=None, f=None, legs=None, bp=1.0, intraday=True, swing=True, bills=True, start=START, end=END, money=None, lots=True, cap=1.9, gcap=1e9, mult=1.5, thr=0.0, band=.1, part=None, loan=None, fee=None,
        side=0, strict=False, trim=False, mode=0, delay=0, size=None, at=DEC, log=False, ways=None, shift=None, fix=True, borrow=0.0, cxl=0,
        ban=None, buyin=None, rej=None, noflip=False, locate=0.0, dend=0, recon=0, real=None, cost=None, depth=None, keep=False):
    """syms：几份标的。kind：six 六份，one 半点整。side：1 只多，-1 只空。legs：{标的: (日内品种, 波段品种, 倍数, 保证金倍数)}，默认全用自己。
    f：份额，数组 [份, 全日历天] 或每份一个数。
    part：一单最多占那分钟成交量几成，0 不限。不填：原版 0，修正版 1（不可能成交得比那分钟全市场还多）。
    ban：全日历天的数组，当天第几分钟起不许新开空（390＝整天可以）。real：None 原代理；'国债'、'零'、'BIL'＝成立前用真能买的 QQQ，闲钱分别是按国债计息的现金、不计息的现金、BIL。
    cost：(买, 卖) 两个 天×390 的成本（小数，空值用固定成本表）；depth：(买, 卖) 能吃到的股数。keep：留下每分钟净值。"""
    part = (1.0 if fix else 0.0) if part is None else part
    days, half, _ = M.cal()
    k = np.asarray((days >= start) & (days <= end))
    syms = list(syms)
    legs = legs or {}
    L4 = [legs.get(s, (s, s, 1.0, 1.0)) for s in syms]
    names = tuple(sorted({x for l in L4 for x in l[:2]} | {"SGOV"} | ({"QQQ"} if real else set()) | ({"BIL"} if real == "BIL" else set())))
    j = {s: a for a, s in enumerate(names)}
    sig = [M.signals(s) for s in syms]
    N, n = len(syms), int(k.sum())
    A = np.arange(0, len(DEC), 6) if kind == "one" else np.arange(len(DEC))
    W, SZ, NX, SW = np.zeros((N, n, len(A))), np.zeros((N, n)), np.zeros((N, n)), np.zeros((N, n))
    for a, s in enumerate(sig):
        b = s["base"]
        b = np.maximum(b, 0) if side > 0 else np.minimum(b, 0) if side < 0 else b
        x = (b[:, A] if kind == "one" else M.way(b)) if ways is None else ways[a]
        W[a] = x[k] if intraday else 0
        if intraday:
            W[a][s["stale"][k][:, A]] = np.nan
        z = s["size"] if size is None else size
        SZ[a], NX[a] = z[k] * intraday, s["nxt"][k] * intraday
        v = (s["rules"].mean(1) if w is None else (w[a] if isinstance(w, list) else s["rules"][:, w])) * swing
        SW[a] = np.where(s["stale380"], np.nan, v)[k]
    f = np.ones(N) if f is None else np.asarray(f, float)
    f = np.repeat(f[:, None], n, 1) if f.ndim == 1 else f[:, k]
    O, C, V, CL, DV, RT = block(names)
    i0, i1 = np.flatnonzero(k)[[0, -1]]
    c = lambda x: x[:, i0:i1 + 1]
    gap = np.r_[0, np.diff(days[k].values).astype("timedelta64[D]").astype(float)]
    money = float(money or CFG["initial_capital"])
    cc = CFG["costs"]
    SI = np.repeat(np.array([[j[l[1]]] for l in L4]), n, 1)
    BI, bon, cr = np.full(n, j["SGOV"]), np.ones(n, np.bool_), np.zeros(n)
    if real:
        d = days[k]
        for a, l in enumerate(L4):
            if l[1] == "QQQM":
                SI[a, d < M.PROXY["QQQM"][1]] = j["QQQ"]
        old = np.asarray(d < M.PROXY["SGOV"][1])
        if real == "BIL":
            BI[old] = j["BIL"]
        else:
            bon[old] = False
            cr = np.where(old & (real == "国债"), M.riskfree().reindex(d).to_numpy(), 0.0)
    cut = lambda x, z, t: np.full(n, z, t) if x is None else np.asarray(x)[k].astype(t)
    no = np.zeros((1, 1))
    XB, XS = [no, no] if cost is None else [np.asarray(x)[k] for x in cost]
    KB, KS = [no, no] if depth is None else [np.asarray(x)[k] for x in depth]
    rj = np.zeros((n, len(A)), np.int64) if rej is None else np.asarray(rej)[k].astype(np.int64)
    o, pnl, lg, _, ls, mv = walk(money, ~half[k], W, DEC[A], SZ, NX, SW, f, c(O), c(C), c(V), c(CL), c(DV), c(RT), gap, np.array([j[l[0]] for l in L4]), np.array([j[l[1]] for l in L4]), j["SGOV"], np.array([l[2] for l in L4]), np.array([l[3] for l in L4]),
                         bool(bills), float(mult), float(cap), float(gcap), float(cc["loan_rate"] if loan is None else loan), costs(bp, names), float(cc["sell_fee"] if fee is None else fee), float(band), lots, float(part), float(thr), bool(strict), bool(trim), int(mode), int(delay), bool(fix), float(borrow), int(cxl), 600_000 if log else 1,
                         cut(ban, 390, np.int64), cut(buyin, -1, np.int64), rj, bool(noflip), float(locate), int(dend), int(recon), cr, SI, BI, bon, XB, XS, KB, KS, bool(keep))
    T = pd.DataFrame(o, days[k], OUT)
    T["r"] = T.nav / T.nav.shift().fillna(money) - 1
    T[["多头毛利", "空头毛利", "多头成本", "空头成本", "有空仓的分钟", "空仓最大等效倍", "新开空金额", "预约费", "换基金成本"]] = ls
    T["波段毛利"], T["波段成本"] = pnl[:, :, 1].sum(1), pnl[:, :, 3].sum(1)
    T.attrs["money"] = money
    if keep:
        T.attrs["分钟"] = mv
    if not log:
        return T, pnl
    lg = pd.DataFrame(lg, columns=LOG)
    lg["日期"] = days[k][lg.天.astype(int)]
    nm = {(a, 0): l[0] for a, l in enumerate(L4)} | {(a, 1): l[1] for a, l in enumerate(L4)}
    if real:
        real_name = lambda a, b, d: ("QQQ" if d < pd.Timestamp(M.PROXY["QQQM"][1]) and L4[int(a)][1] == "QQQM" else L4[int(a)][1]) if b == 1 else ("BIL" if d < pd.Timestamp(M.PROXY["SGOV"][1]) else "SGOV")
    lg["代码"] = [nm.get((int(a), int(b)), "SGOV") for a, b in zip(lg.份, lg.腿)]
    if real:
        lg["代码"] = [c if b == 0 else real_name(a, b, d) for a, b, d, c in zip(lg.份, lg.腿, lg.日期, lg.代码)]
    return T, pnl, lg.drop(columns="天")


def balance(T):
    """每天的净值变化＝多空毛利＋波段＋短债＋利息－全部成本。返回最大误差（占净值）。"""
    n0 = T.nav.shift().fillna(T.attrs["money"])
    w = T.多头毛利 + T.空头毛利 + T.波段毛利 + T.短债毛利 + T.短债分红 + T.利息 - T.滑点 - T.规费 - T.借券费 - T.预约费
    return ((T.nav - n0 - w) / n0).abs().max()


def bplus(**o):
    """原始 B+（TQQQ 日内、QQQM 波段、SGOV 闲钱）；thr=.4 就是 A2。"""
    return run(["QQQ"], legs=FIRST, **o)


def stats(r, T=None, bench=None):
    """统一指标。r 日收益；bench 对标日收益。"""
    f = M.riskfree().reindex(r.index)
    x, e, v = r - f, (1 + r).cumprod(), np.sort(r.to_numpy())
    dd = 1 - e / e.cummax().clip(lower=1)
    y = len(r) / 252
    a = e.iloc[-1] ** (1 / y) - 1
    m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    yy = (1 + r).groupby(r.index.year).prod() - 1
    neg = r[r != 0] < 0
    q = {"年数": y, "累计": e.iloc[-1] - 1, "年化": a, "波动": r.std() * 252 ** .5, "回撤": dd.max(), "夏普": x.mean() / x.std() * 252 ** .5 if x.std() > 0 else np.nan, "索提诺": x.mean() / np.sqrt((np.minimum(x, 0) ** 2).mean()) * 252 ** .5, "卡玛": a / dd.max() if dd.max() > 0 else np.nan,
         "日胜率": (r > 0).sum() / max((r != 0).sum(), 1), "盈亏比": r[r > 0].sum() / max(-r[r < 0].sum(), 1e-12), "赔率": r[r > 0].mean() / max(-r[r < 0].mean(), 1e-12) if (r < 0).any() else np.nan, "最长连亏天": neg.groupby((~neg).cumsum()).sum().max(), "最长水下": (dd > 0).groupby((dd == 0).cumsum()).sum().max(),
         "最差年": yy.min(), "最差月": m.min(), "最差12月": (e / e.shift(252) - 1).min(), "最差24月": (e / e.shift(504) - 1).min(), "盈利年比": (yy > 0).mean(), "盈利月比": (m > 0).mean(), "VaR95": -np.quantile(v, .05), "CVaR95": -v[:max(int(len(v) * .05), 1)].mean(), "偏度": r.skew(), "峰度": r.kurt()}
    if T is not None:
        n0 = T.nav.shift().fillna(T.attrs["money"])
        t = T[["日内成交额", "波段成交额", "短债成交额"]].div(n0, axis=0).sum() / y
        q |= {"盘中回撤": (1 - T.盘中最低 / T.盘中最高.cummax()).max(), "换手": t.sum(), "日内换手": t.iloc[0], "成本年": (T.滑点 + T.规费).div(n0).sum() / y, "平均收盘敞口": T.收盘等效倍.mean(), "最大等效倍": T.最大等效倍.max()}
    if bench is not None and bench is not r:
        b = bench.reindex(r.index) - f
        beta = np.cov(x, b)[0, 1] / b.var()
        u = x - beta * b
        q |= {"阿尔法": u.mean() * 252, "贝塔": beta, "信息比": u.mean() / u.std() * 252 ** .5, "阿尔法t": u.mean() / u.std() * len(u) ** .5}
    return q


@lru_cache(None)
def hold(sym):
    """长期持有的日总收益（分红当天再投），官方收盘。"""
    days = M.cal()[0]
    p = px(sym)
    c, d, r = p["close"], p["div"], p["ratio"]
    x = np.r_[0, (c[1:] * r[1:] + d[1:] * 1.0) / c[:-1] - 1]
    return pd.Series(np.nan_to_num(x), days)
