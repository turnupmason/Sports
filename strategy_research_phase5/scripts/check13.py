"""十三甲：日内参数在 9 段没参与过定参数的行情上一次换一个，过了前两条的再装进真 QQQ 的整套账户。
十三乙：纳指和标普同时突破才做。python3 check13.py → results/十三甲.csv、十三甲_逐段.csv、十三_账户.csv、十三乙.csv"""
from abroad import *
from acct import line as L_
from first import boot

SETS = ["纳指 2010-11 至 2015", *MK]
VAR = {"在用的": {}} | {f"回看 {k} 天": dict(look=k) for k in (7, 10, 21, 30)} | {f"边界 {k} 倍": dict(wide=k) for k in (.7, .85, 1.15, 1.3, 1.5)} | {"不看均价线": dict(vwap=False), "只用整半点那一份": dict(six=False)} | {f"门槛 {k}": dict(thr=k) for k in (0, .2, .6, .8)} | {"份量固定 1.4 倍": dict(fixed=1.4)}


def ndx15():
    """纳指差价合约，整天条件和别国指数一样。"""
    a = load(); got = a["v"] > 0; r = dict(O=a["raw_o"], c=a["c"], h=a["h"], l=a["l"], got=got, days=pd.DatetimeIndex(a["days"]), full=(got.mean(1) >= .4) & got[:, :10].any(1) & got[:, -30:].any(1))
    k = r["days"] <= "2015-12-31"; return {n: v[k] for n, v in r.items()}


def many(n):
    r, T = (ndx15(), 390) if n not in MK else (grid(*MK[n]), MK[n][3]); out = {}
    for lab, o in VAR.items():
        x = rule(r, T, **o); out[lab] = (sh(x.毛 - x.换 * 1e-4), sh(x.毛), x.换.mean())
    return n, out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: got = dict(ex.map(many, SETS))
    net, gross, turn = (pd.DataFrame({n: {v: z[i] for v, z in got[n].items()} for n in SETS}) for i in range(3))
    t = pd.DataFrame({"扣 1bp 夏普平均": net.mean(axis=1), "不算成本夏普平均": gross.mean(axis=1), "每天换手": turn.mean(axis=1), "赢在用的几段（扣成本）": (net.gt(net.loc["在用的"], axis=1)).sum(axis=1), "比在用的高": net.mean(axis=1) - net.mean(axis=1)["在用的"]})
    t["要改吗（前两条）"] = (t.比在用的高 >= .1) & (t["赢在用的几段（扣成本）"] >= 7)
    t.to_csv(RES / "十三甲.csv", encoding="utf-8-sig"); net.to_csv(RES / "十三甲_逐段.csv", encoding="utf-8-sig"); pd.set_option("display.width", 250); print(t.round(3).to_string()); print(net.round(2).to_string())
    # 第三条：装进新组合，真 QQQ 2016–2026，实测成本
    S = M.ev.Sig()
    q, s = M.signals("QQQ")["base"], M.signals("SPY")["base"]; assert np.array_equal(S.tranche(), q)
    W = {f"边界 {k} 倍": S.tranche(wide=k) for k in (1.15, 1.3, 1.5)} | {f"回看 {k} 天": S.tranche(look=k) for k in (21, 30)} | {"和标普同向才做": np.where(q == s, q, 0.0)}
    G = run(bond="IEF", late=True); g = L_(G); rows = [{"": "新组合", "每年": g["年化"], "夏普": g["夏普"], "盘中最深跌": g["盘中回撤"], "2018": g["2018"], "2022": g["2022"]}]; add = {}
    for n, w in W.items():
        T = run(bond="IEF", late=True, way=w); x = L_(T); add[n] = np.log1p(T.r) - np.log1p(G.r); m, lo, hi, p = boot(add[n], q=.95)
        rows.append({"": n, "每年": x["年化"], "夏普": x["夏普"], "盘中最深跌": x["盘中回撤"], "2018": x["2018"], "2022": x["2022"], "每年多": m, "95%低": lo, "95%高": hi, "p": p})
    a = pd.DataFrame(rows).set_index(""); a.to_csv(RES / "十三_账户.csv", encoding="utf-8-sig"); print(a.round(4).to_string())
    # 乙：2010–2015 用两个差价合约
    n0, sp = ndx15(), grid(*MK["标普 500"]); j = n0["days"].intersection(sp["days"]); cut = lambda r: {k: v[r["days"].isin(j)] for k, v in r.items()}
    n0, sp = cut(n0), cut(sp); u, v = rule(n0, 390), rule(n0, 390, agree=state(sp, 390)[0]); e0, e1 = u.毛 - u.换 * 1e-4, v.毛 - v.换 * 1e-4; dd = lambda e: (1 - (1 + e).cumprod() / (1 + e).cumprod().cummax()).max(); b = []
    for lab, x in (("2010-11 至 2015（日内这条腿）", e1 - e0), ("2016–2026（装进新组合）", add["和标普同向才做"]), ("接起来", pd.concat([e1 - e0, add["和标普同向才做"]]))):
        m, lo, hi, p = boot(x, q=.95); b.append({"段": lab, "每年多": m, "95%低": lo, "95%高": hi, "p": p})
    b = pd.DataFrame(b); b["新五年夏普 原来"], b["新五年夏普 改后"], b["新五年最深跌 原来"], b["新五年最深跌 改后"] = sh(e0), sh(e1), dd(e0), dd(e1); b.to_csv(RES / "十三乙.csv", index=False, encoding="utf-8-sig"); print(b.round(4).to_string())
