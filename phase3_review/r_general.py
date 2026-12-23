"""第 5、6、7 项：按登记标准重跑 G1、G2、G3、A2G，另列 T16−T15、T05−T04；四种成本；固定 T16 的逐年、逐类回溯诊断。约 1 分钟。
检验代码借原来的 c3_general（同一天所有标的一起按块重抽、类内等权再类间等权），只改两处：读修正版日收益；夏普分母用超额收益的样本标准差。"""
import json

import numpy as np
import pandas as pd

import boot
from boot import M, OUT, P3, RAW3
import c3_general as G
from c3_general import GROUP, SYMS, TECH, bh, holm, pool

X43 = [s for s in SYMS if s != "QQQ"]
TAG = {"报价＋规费": "", "零滑点＋规费": "|零滑点＋规费", "零滑点＋零规费": "|零滑点＋零规费", "只有滑点": "|只有滑点"}
NEW = G.D
OLD = pd.read_parquet(RAW3 / "c2_daily.parquet").astype(float)
OLD = OLD[OLD.index >= M.CFG["cross_start"]]


def sharpe(self, w):
    a, b = self.moments(w)
    k = w @ self.on.astype(np.float32)
    return a / np.sqrt((b - a * a) * k / (k - 1)) * 252 ** .5


G.Panel.sharpe = sharpe
F = {**G.KIND, "T16−T15 整套里 A2 夏普高于六份": G.diff("T16", "T15"), "T05−T04 只看日内 A2 夏普高于六份": G.diff("T05", "T04")}
G3 = lambda ss, tag="", keep=None: G.diff("T15", "T01")(ss, tag, keep, "")
sub = {"2016–2020": np.asarray(G.yr <= 2020), "2021–2026": np.asarray(G.yr >= 2021)}


def boot_all(f, block, ss=X43):
    return pool(np.concatenate([f(w) for w in np.array_split(G.wt(block), 5)]), ss)


def tests():
    rows = []
    for eng, D in (("修正版", NEW), ("原版", OLD)):
        G.D = D
        for name, f in F.items():
            for cost, tag in TAG.items() if eng == "修正版" else [("报价＋规费", ""), ("零滑点＋规费", "|0bp")]:
                g = f(X43, tag)
                v = g(G.ONE)[0]
                half = {k: pool(f(X43, tag, keep=k_)(G.ONE), X43)[0] for k, k_ in sub.items()}
                for b in (21, 5, 63) if cost == "报价＋规费" and eng == "修正版" else (21,):
                    z = boot_all(g, b)
                    hit = int((z <= 0).sum())
                    rows.append({"检验": name, "引擎": eng, "成本": cost, "块": b, "标的数": 43, "估计": pool(v[None], X43)[0], "单位": "年化" if name[:2] in ("G1", "G2") else "夏普差", "95%低": np.quantile(z, .025), "95%高": np.quantile(z, .975), "重抽次数": len(z), "小于等于0的次数": hit, "单边p": hit / len(z), "p（加一修正）": (hit + 1) / (len(z) + 1), "模拟分辨率": 1 / len(z), "p的模拟误差": (hit / len(z) * (1 - hit / len(z)) / len(z)) ** .5,
                                 "中位标的": np.median(v), "变好的标的数": int((v > 0).sum()), "2016–2020估计": half["2016–2020"], "2021–2026估计": half["2021–2026"]})
        G.D = NEW
    t = pd.DataFrame(rows)
    m = (t.引擎 == "修正版") & (t.块 == 21) & (t.成本 == "报价＋规费") & t.检验.str.match("G[123]|A2G")
    t.loc[m, "四项组内Holm"], t.loc[m, "四项组内BH"] = holm(t.单边p[m]), bh(t.单边p[m])
    g3 = m & t.检验.str.startswith("G")
    t.loc[g3, "登记口径Holm（G1–G3 三项）"] = holm(t.单边p[g3])
    t.loc[m & t.检验.str.startswith("A2G"), "登记口径Holm（G1–G3 三项）"] = t.单边p[m & t.检验.str.startswith("A2G")]
    return boot.save(t, "tests_general"), m


def verdict(t, m):
    """标准照抄 acceptance.json，不改。"""
    zero = t[(t.引擎 == "修正版") & (t.成本 == "零滑点＋零规费")].set_index("检验").估计
    out = []
    for r in t[m].itertuples():
        p = t.loc[r.Index, "登记口径Holm（G1–G3 三项）"]
        if r.检验.startswith("A2G"):
            c = {"21天块 p<0.05": r.单边p < .05, "一半以上标的夏普变好": r.变好的标的数 > 21.5, "零成本下平均差>0": zero[r.检验] > 0}
            v = "成立" if all(c.values()) else "只省成本" if r.估计 > 0 and zero[r.检验] <= 0 else "不成立"
        else:
            c = {"Holm p<0.05": p < .05, "中位数标的方向一致": r.中位标的 > 0, "两段方向一致": t.loc[r.Index, "2016–2020估计"] > 0 and t.loc[r.Index, "2021–2026估计"] > 0}
            v = "成立" if all(c.values()) else "部分成立" if r.估计 > 0 else "不成立"
        out.append({"检验": r.检验, "估计": r.估计, "单边p": r.单边p, "零滑点零规费下的估计": zero[r.检验], "结论": v, **{k: "过" if x else "没过" for k, x in c.items()}})
    return boot.save(pd.DataFrame(out), "verdict_general")


def four(t):
    """四件事分开：省没省成本、猜没猜对方向、赚没赚钱、赢没赢一直拿。"""
    S = pd.read_csv(OUT / "cross_stats.csv")
    q = lambda v, c, col: S[(S.版本 == v) & (S.成本 == c)].set_index("标的")[col].reindex(X43)
    bh_, bs = q("T01", "—", "年化"), q("T01", "—", "夏普")
    e = lambda k, c: t[(t.检验.str.startswith(k)) & (t.引擎 == "修正版") & (t.块 == 21) & (t.成本 == c)].估计.iloc[0]
    rows = []
    for a, b, k in (("T14", "T13", "A2G"), ("T16", "T15", "T16"), ("T05", "T04", "T05")):
        n, z = q(a, "报价＋规费", "年化"), q(a, "零滑点＋零规费", "年化")
        better = q(a, "报价＋规费", "夏普") > q(b, "报价＋规费", "夏普")
        s = q(a, "报价＋规费", "夏普")
        rows.append({"比较": f"{a} 对 {b}", "①夏普差（实测成本）": e(k, "报价＋规费"), "①夏普差（零滑点零规费）": e(k, "零滑点＋零规费"), "①夏普变好的只数": int(better.sum()), "②不算成本自己赚钱的只数": int((z > 0).sum()), "②不算成本类别等权年化": pool(z.to_numpy()[None], X43)[0], "③扣成本后赚钱的只数": int((n > 0).sum()), "③扣成本类别等权年化": pool(n.to_numpy()[None], X43)[0], "①变好但③仍亏的只数": int((better & (n <= 0)).sum()), "④年化赢一直拿的只数": int((n > bh_).sum()), "④夏普赢一直拿的只数": int((s > bs).sum()), "④两样都赢": "、".join(n.index[(n > bh_) & (s > bs)]) or "没有"})
    boot.save(pd.DataFrame(rows), "four_questions")
    boot.save(pd.DataFrame({"类别": [GROUP[s] for s in X43], "T14年化": q("T14", "报价＋规费", "年化"), "T14夏普": q("T14", "报价＋规费", "夏普"), "T13夏普": q("T13", "报价＋规费", "夏普"), "零成本T14年化": q("T14", "零滑点＋零规费", "年化"), "T16年化": q("T16", "报价＋规费", "年化"), "T16夏普": q("T16", "报价＋规费", "夏普"), "一直拿年化": bh_, "一直拿夏普": bs}).rename_axis("标的").reset_index(), "per_etf")
    # 方向预测本身：零滑点零规费下，日内毛收益、波段阿尔法是不是大于 0
    out = []
    for nm, f in (("六份日内，不算成本", G.g1(X43, TAG["零滑点＋零规费"])), ("A2 日内，不算成本", G.Panel("T05", X43, TAG["零滑点＋零规费"], False).mean), ("六份日内，扣成本", G.g1(X43)), ("A2 日内，扣成本", G.Panel("T05", X43, "", False).mean), ("波段阿尔法，不算成本", G.g2(X43, TAG["零滑点＋零规费"])), ("波段阿尔法，扣成本", G.g2(X43)), ("A2 整套夏普减一直拿", G.diff("T16", "T01")(X43, "", None, ""))):
        z, v = boot_all(f, 21), f(G.ONE)
        out.append({"问什么": nm, "类别等权估计": pool(v, X43)[0], "95%低": np.quantile(z, .025), "95%高": np.quantile(z, .975), "单边p": (z <= 0).mean(), "为正的只数": int((v[0] > 0).sum())})
    return pd.DataFrame(rows), boot.save(pd.DataFrame(out), "direction_tests")


def frozen_t16():
    """第 7 项：固定 T16，不挑版本。【回溯诊断】历史早就看过，不是样本外。"""
    ann = lambda r: (1 + r).prod() ** (252 / len(r)) - 1
    sh = lambda x: x.mean() / x.std() * 252 ** .5
    rf = M.riskfree().reindex(NEW.index)
    cls = {**{g: [s for s in X43 if GROUP[s] == g] for g in dict.fromkeys(GROUP.values())}, "全部 43 只": X43, "去掉科技组": [s for s in X43 if s not in TECH]}
    rows = []
    for g, ss in cls.items():
        if not ss:
            continue
        for y in ["全程", *sorted(set(G.yr))]:
            k = np.ones(len(NEW), bool) if y == "全程" else np.asarray(G.yr == y)
            g_ = [s for s in ss if NEW[f"{s}|T16"][k].notna().sum() > 60]
            a, b = ([f(NEW[f"{s}|{v}"][k].dropna()) for s in g_] for v, f in (("T16", ann), ("T01", ann)))
            c, d = ([sh((NEW[f"{s}|{v}"] - rf)[k].dropna()) for s in g_] for v in ("T16", "T01"))
            rows.append({"标签": "回溯诊断", "范围": g, "年": y, "只数": len(g_), "T16 平均年化": np.mean(a), "T16 平均夏普": np.mean(c), "一直拿平均夏普": np.mean(d), "T16 赚钱只数": int(np.sum(np.array(a) > 0)), "T16 夏普赢一直拿只数": int(np.sum(np.array(c) > np.array(d)))})
    return boot.save(pd.DataFrame(rows), "frozen_t16")


if __name__ == "__main__":
    t, m = tests()
    v = verdict(t, m)
    a, b = four(t)
    z = frozen_t16()
    pd.set_option("display.width", 250)
    print(t[["检验", "引擎", "成本", "块", "估计", "95%低", "95%高", "小于等于0的次数", "单边p", "变好的标的数", "2016–2020估计", "2021–2026估计", "四项组内Holm", "四项组内BH"]].round(4).to_string())
    print(v.T.to_string(), "\n", a.T.to_string(), "\n", b.round(4).to_string(), "\n", z[z.年 == "全程"].round(3).to_string())
