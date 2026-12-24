"""第一批：不用个股数据的 7 类。主规则和旁证都按分段报。"""
import sys
import pandas as pd
import prem as P

p = P.etf()
qqq = (p.QQQ.pct_change(fill_method=None) - P.base().rf.reindex(p.index)).dropna()
MAIN = {"A 月末国债": P.A(), "B 跟养老金再平衡反着站": P.B(), "C 国债拍卖": P.C_(), "G 商品远近月": P.G()["2016-04":], "H 多品种顺势": P.H()["2017-06":], "K 因子对冲": P.K()["2016-04":], "Q 国债利差加顺势": P.Q()["1963":]}
SIDE = {"A 月末国债": {"最后 3 天": P.A(3)}, "B 跟养老金再平衡反着站": {"只用带宽": P.B("thr"), "只用月末": P.B("cal"), "晚一天": P.B(lag=1)},
        "G 商品远近月": {"只做气": P.G("UNL-UNG")["2016-04":], "只做油": P.G("USL-USO")["2016-04":], "晚一天": P.G(lag=1)["2016-04":]}, "H 多品种顺势": {"不做空": P.H(short=False)["2017-06":], "晚一天": P.H(lag=1)["2017-06":]},
        "Q 国债利差加顺势": {"只顺势": P.Q(which="顺势")["1963":], "只利差": P.Q(which="利差")["1963":], "晚一天": P.Q(lag=1)["1963":]}, "K 因子对冲": {"晚一天": P.K(lag=1)["2016-04":]}}


def table(name, main, side):
    rows = []
    for k, x in {"主规则": main, **side}.items():
        for seg, ab in zip(("挑选段", "封存段", "更早旁证"), P.SEG[name]):
            if ab and len(x[ab[0]:ab[1]].dropna()) > 100:
                y = x[ab[0]:ab[1]]
                rows.append({"类": name, "规则": k, "段": seg, "起止": "–".join(ab), **P.line(y), "和QQQ相关": y.corr(qqq.reindex(y.index)) if y.index[-1].year > 2016 else None})
    return rows


if __name__ == "__main__":
    t = pd.DataFrame([r for n, x in MAIN.items() for r in table(n, x, SIDE.get(n, {}))])
    t.to_csv(P.ROOT / "strategy_research_phase4/results/r1.csv", index=False)
    pd.DataFrame(MAIN).to_pickle(P.P4 / "main1.pkl")
    print(t.round(4).to_string(index=False))
