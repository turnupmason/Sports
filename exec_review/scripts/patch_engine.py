"""从 phase3_review/engine_fix.py 生成 engine_x.py：每处改动都是一条写明的精确替换，对不上就报错。默认参数下必须逐单等于 engine_fix（tests/test_engine_x.py）。"""
import difflib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "phase3_review/engine_fix.py"
s = SRC.read_text()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a)
    s = s.replace(a, b)


sub('"""【复核版】', '''"""【可执行性版】由 patch_engine.py 从 engine_fix.py 生成，差异见 engine_x.diff。默认参数逐单等于 engine_fix。
加了什么：①不许新开空（ban：当天第几分钟起没券）、强制买回、开空被拒、反手只平不反、预约费 ②每一单可用自己的真实报价和对手量 ③只让 15:59 的单晚到
④撤单状态不明跨日保留，对完账才许开仓 ⑤基金成立前换成真能买的基金或现金 ⑥多空、现金、每分钟净值分开记账。
无论怎么限空，平多、买回空仓、15:59 强平都照常下单。

【复核版】''')
sub('parents[1] / "strategy_research_phase3/Engine"', 'parents[2] / "strategy_research_phase3/Engine"')
sub("delay, fix, borrow, cxl, nlog):", "delay, fix, borrow, cxl, nlog, ban, buyin, rej, noflip, locate, dend, recon, cashr, SI, BI, bon, XB, XS, KB, KS, keep):")
sub("    prot, cx, nx = np.zeros(N, nb.boolean)", """    mv = np.zeros((n, 390, 4)) if keep else np.zeros((1, 1, 4))  # 每分钟：日内市值（带正负）、波段市值、短债市值、现金
    ls = np.zeros((n, 9))  # 多头毛利、空头毛利、多头成本、空头成本、有空仓的分钟、空仓最大等效倍、新开空金额、预约费、换基金成本
    mk, unk, S, B = np.zeros(N), np.zeros(N, nb.boolean), SI[:, 0].copy(), BI[0]
    prot, cx, nx = np.zeros(N, nb.boolean)""")
sub("            it = min(cash, 0.0) * loan / 360 * gap[i]\n", "            it = min(cash, 0.0) * loan / 360 * gap[i] + max(cash, 0.0) * cashr[i]\n")
# 昨天没平掉的日内仓：分红、借券费记到多空各自头上；状态不明时等对账
sub("cash += d - fe; r[2] += d; r[29] += fe; pnl[i, a, 0] += d; pnl[i, a, 2] += fe\n", "cash += d - fe; r[2] += d; r[29] += fe; pnl[i, a, 0] += d; pnl[i, a, 2] += fe\n                    mk[a] = CL[z, i - 1] / RT[z, i]; ls[i, 0 if qI[a] > 0 else 1] += d; ls[i, 3] += fe\n")
sub("prot[a], dI[a], mI[a], tI[a] = True, -qI[a], -1, 0.0", "prot[a], dI[a], mI[a], tI[a] = True, -qI[a], recon - 1 if unk[a] else -1, 0.0")
sub("        lo, hi, g1, g2, g3, low, prev, k = 1e18", """        # 换基金：开盘第一笔卖旧买新，两边都付成本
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
        lo, hi, g1, g2, g3, low, prev, k = 1e18""")
sub("if dI[a] != 0 and m > mI[a] + (0 if end and not fix else delay):", "if dI[a] != 0 and m > mI[a] + (0 if end and not fix else delay) + (dend if mI[a] == 388 else 0):")
sub("                    px, q = O[s, i, m], dI[a]\n", """                    px, q = O[s, i, m], dI[a]
                    if q < 0 and m >= bn and qI[a] + q < min(qI[a], 0.0):  # 单子还没成交就没券了：只成交平多的部分，剩下的撤掉
                        q = min(qI[a], 0.0) - qI[a]
                        dI[a] = q; tI[a] = min(qI[a], 0.0)
                        if q == 0:
                            continue
""")
sub("""                        if part > 0 and (fix or not end) and abs(q) > part * V[s, i, m]:
                            q = np.sign(q) * np.floor(part * V[s, i, m]); st = 1; r[25] += 1
                        if q != 0:
                            sl, fe = abs(q) * px * bp[s, c3], max(-q, 0.0) * px * fee
""", """                        top = part * V[s, i, m] if part > 0 and (fix or not end) else np.inf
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
""")
sub("m <= m0 + (0 if end and not fix else delay):", "m <= m0 + (0 if end and not fix else delay) + (dend if m0 == 388 else 0):")
sub("                v += x + y\n", """                v += x + y
                if qI[a] != 0:
                    p = C[I[a], i, m]
                    ls[i, 0 if qI[a] > 0 else 1] += qI[a] * (p - mk[a]); mk[a] = p
                if keep:
                    mv[i, m, 0] += x; mv[i, m, 1] += y
""")
sub("            v += y; mar += y\n", """            v += y; mar += y
            if keep:
                mv[i, m, 2], mv[i, m, 3] = y, cash
            for a in range(N):
                if qI[a] < 0:
                    ls[i, 4] += 1
                    ls[i, 5] = max(ls[i, 5], -qI[a] * C[I[a], i, m] * times[a] / v)
""")
sub("            # ④ 判断下单。held 连同已下未成的单\n", """            if m == buyin[i]:  # 券商强制买回：空仓全买回，当天不许再开
                bn = min(bn, m)
                for a in range(N):
                    if qI[a] < 0:
                        dI[a], mI[a], tI[a], cx[a] = -qI[a], m, 0.0, -1
            # ④ 判断下单。held 连同已下未成的单
""")
sub("if not prot[a] and cx[a] < 0 and not np.isnan(way[a, i, k])", "if not prot[a] and cx[a] < 0 and not (unk[a] and m < recon) and not np.isnan(way[a, i, k])")
sub("""                            x = min(max(x, -top), top)
""", """                            x = min(max(x, -top), top)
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
""")
sub("                if bills:\n", "                if bills and bon[i]:\n")
sub("                    r[27] += cx[a] >= 0\n", "                    r[27] += cx[a] >= 0; unk[a] = cx[a] >= 0\n")
sub("                nav += z; pnl[i, a, 0] += z;", "                nav += z; pnl[i, a, 0] += z; ls[i, 0 if qI[a] > 0 else 1] += z - qI[a] * mk[a];")
sub("    return out, pnl, log[:min(L, nlog)], L\n", "    return out, pnl, log[:min(L, nlog)], L, ls, mv\n")
# 装配
sub("ways=None, shift=None, fix=True, borrow=0.0, cxl=0):", "ways=None, shift=None, fix=True, borrow=0.0, cxl=0,\n        ban=None, buyin=None, rej=None, noflip=False, locate=0.0, dend=0, recon=0, real=None, cost=None, depth=None, keep=False):")
sub("""    part = (1.0 if fix else 0.0)""", """    ban：全日历天的数组，当天第几分钟起不许新开空（390＝整天可以）。real：None 原代理；'国债'、'零'、'BIL'＝成立前用真能买的 QQQ，闲钱分别是按国债计息的现金、不计息的现金、BIL。
    cost：(买, 卖) 两个 天×390 的成本（小数，空值用固定成本表）；depth：(买, 卖) 能吃到的股数。keep：留下每分钟净值。\"\"\"
    part = (1.0 if fix else 0.0)""")
sub('不可能成交得比那分钟全市场还多）。"""\n', '不可能成交得比那分钟全市场还多）。\n')
sub('| {"SGOV"}))', '| {"SGOV"} | ({"QQQ"} if real else set()) | ({"BIL"} if real == "BIL" else set())))')
sub("    cc = CFG[\"costs\"]\n    o, pnl, lg, _ = walk(", """    cc = CFG["costs"]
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
    o, pnl, lg, _, ls, mv = walk(""")
sub("int(cxl), 600_000 if log else 1)\n", "int(cxl), 600_000 if log else 1,\n                         cut(ban, 390, np.int64), cut(buyin, -1, np.int64), rj, bool(noflip), float(locate), int(dend), int(recon), cr, SI, BI, bon, XB, XS, KB, KS, bool(keep))\n")
sub("    T.attrs[\"money\"] = money\n", """    T[["多头毛利", "空头毛利", "多头成本", "空头成本", "有空仓的分钟", "空仓最大等效倍", "新开空金额", "预约费", "换基金成本"]] = ls
    T["波段毛利"], T["波段成本"] = pnl[:, :, 1].sum(1), pnl[:, :, 3].sum(1)
    T.attrs["money"] = money
    if keep:
        T.attrs["分钟"] = mv
""")
sub("    lg[\"代码\"] = [", "    if real:\n        real_name = lambda a, b, d: (\"QQQ\" if d < pd.Timestamp(M.PROXY[\"QQQM\"][1]) and L4[int(a)][1] == \"QQQM\" else L4[int(a)][1]) if b == 1 else (\"BIL\" if d < pd.Timestamp(M.PROXY[\"SGOV\"][1]) else \"SGOV\")\n    lg[\"代码\"] = [")
sub("return T, pnl, lg.drop(columns=\"天\")", "if real:\n        lg[\"代码\"] = [c if b == 0 else real_name(a, b, d) for a, b, d, c in zip(lg.份, lg.腿, lg.日期, lg.代码)]\n    return T, pnl, lg.drop(columns=\"天\")")
sub("def bplus(", """def balance(T):
    \"\"\"每天的净值变化＝多空毛利＋波段＋短债＋利息－全部成本。返回最大误差（占净值）。\"\"\"
    n0 = T.nav.shift().fillna(T.attrs["money"])
    w = T.多头毛利 + T.空头毛利 + T.波段毛利 + T.短债毛利 + T.短债分红 + T.利息 - T.滑点 - T.规费 - T.借券费 - T.预约费
    return ((T.nav - n0 - w) / n0).abs().max()


def bplus(""")
# 短债分红单列，账才对得平
sub("            cash += qB * DV[B, i]; r[2] += qB * DV[B, i]\n", "            cash += qB * DV[B, i]; r[2] += qB * DV[B, i]; dvb = qB * DV[B, i]\n")
sub("        for a in range(N):\n            if i:\n                pnl[i, a, 1] -= qS[a]", "        else:\n            dvb = 0.0\n        r[31] = dvb\n        for a in range(N):\n            if i:\n                pnl[i, a, 1] -= qS[a]")
sub("np.zeros((n, 31))", "np.zeros((n, 32))")
sub('"借券费", "隔夜盈亏"]', '"借券费", "隔夜盈亏", "短债分红"]')
(HERE / "engine_x.py").write_text(s)
(HERE / "engine_x.diff").write_text("".join(difflib.unified_diff(SRC.read_text().splitlines(1), s.splitlines(1), "engine_fix.py", "engine_x.py")))
print("好了")
