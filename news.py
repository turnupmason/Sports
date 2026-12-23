"""大事日子和联储放水收水，能不能多赚。
美联储开会日、非农日（每月第一个星期五，近似）：1994–2010 挑，2011 年以后封存。
联储资产负债表净流动性、信用利差、初请失业金、收益率曲线：2003–2015 挑，2016 年以后封存；都按公布以后才用。
另看在用的日内策略在这些日子里是不是更好（2016–2021）。每次换手 1bp。
看过前段后定死：只有“开会当天不做日内”去开 2022 年以后，条件是那些天平均亏钱、少做它们夏普不降，QQQ、SPY 都要成立，少一样就不用。
python news.py           只看前段
python news.py --final   过关的开一次后段"""
import sys

import numpy as np
import pandas as pd

import chart
from options import series, stats

FED = """1994 0204 0322 0517 0706 0816 0927 1115 1220
1995 0201 0328 0523 0706 0822 0926 1115 1219
1996 0131 0326 0521 0703 0820 0924 1113 1217
1997 0205 0325 0520 0702 0819 0930 1112 1216
1998 0204 0331 0519 0701 0818 0929 1117 1222
1999 0203 0330 0518 0630 0824 1005 1116 1221
2000 0202 0321 0516 0628 0822 1003 1115 1219
2001 0131 0320 0515 0627 0821 1002 1106 1211
2002 0130 0319 0507 0626 0813 0924 1106 1210
2003 0129 0318 0506 0625 0812 0916 1028 1209
2004 0128 0316 0504 0630 0810 0921 1110 1214
2005 0202 0322 0503 0630 0809 0920 1101 1213
2006 0131 0328 0510 0629 0808 0920 1025 1212
2007 0131 0321 0509 0628 0807 0918 1031 1211
2008 0130 0318 0430 0625 0805 0916 1029 1216
2009 0128 0318 0429 0624 0812 0923 1104 1216
2010 0127 0316 0428 0623 0810 0921 1103 1214
2011 0126 0315 0427 0622 0809 0921 1102 1213
2012 0125 0313 0425 0620 0801 0913 1024 1212
2013 0130 0320 0501 0619 0731 0918 1030 1218
2014 0129 0319 0430 0618 0730 0917 1029 1217
2015 0128 0318 0429 0617 0729 0917 1028 1216
2016 0127 0316 0427 0615 0727 0921 1102 1214
2017 0201 0315 0503 0614 0726 0920 1101 1213
2018 0131 0321 0502 0613 0801 0926 1108 1219
2019 0130 0320 0501 0619 0731 0918 1030 1211
2020 0129 0429 0610 0729 0916 1105 1216
2021 0127 0317 0428 0616 0728 0922 1103 1215
2022 0126 0316 0504 0615 0727 0921 1102 1214
2023 0201 0322 0503 0614 0726 0920 1101 1213
2024 0131 0320 0501 0612 0731 0918 1107 1218
2025 0129 0319 0507 0618 0730 0917 1029 1210
2026 0128 0318 0429 0617 0729 0916 1028 1209"""
FED = pd.DatetimeIndex([y + d for y, *ds in map(str.split, FED.splitlines()) for d in ds])


def known(name, days, late):
    """数据日之后再过 late 天才算知道，铺到交易日。"""
    s = series(name)
    s.index += pd.Timedelta(days=late)
    return s.reindex(days, method="ffill")


def rules(ix):
    """当天拿着算 1。事先定好的日子直接用；数据类当天收盘前已公布，第二天起算。"""
    on = pd.Series(ix.isin(FED), ix)
    job = pd.Series((ix.weekday == 4) & (ix.day <= 7), ix)
    a = {}
    for k, v in (("开会", on), ("非农", job)):
        a |= {f"{k}日": v, f"{k}前一天": v.shift(-1, fill_value=False), f"{k}后一天": v.shift(1, fill_value=False), f"{k}前一天加当天": v | v.shift(-1, fill_value=False)}
    since = pd.Series(np.arange(len(ix)), ix) - pd.Series(np.where(on, np.arange(len(ix)), np.nan), ix).shift(-1).ffill()  # 开会前一天算第 0 天
    a["开会后偶数周"] = (since // 5 % 2 == 0) & since.notna()
    a |= {"开会日或非农日": on | job}
    a |= {"不在" + k: ~v for k, v in list(a.items())}
    late = {}
    net = known("WALCL", ix, 2) - known("WTREGEN", ix, 2) - (known("RRPONTSYD", ix, 1) * 1000).fillna(0)  # 周三的数，周四傍晚公布
    for n in (20, 65):
        late[f"净流动性 {n} 天在涨"] = net > net.shift(n)
        late[f"信用利差 {n} 天在缩"] = known("BAA10Y", ix, 2) < known("BAA10Y", ix, 2).shift(n)
        late[f"收益率曲线 {n} 天变陡"] = known("T10Y2Y", ix, 2) > known("T10Y2Y", ix, 2).shift(n)
        claims = series("ICSA").rolling(4).mean()
        late[f"初请失业金 {n} 天在降"] = claims.shift(1, freq="5D").reindex(ix, method="ffill").pipe(lambda c: c < c.shift(n))
    late |= {"反着" + k: ~v for k, v in list(late.items())}
    return a, {k: v.shift(fill_value=False) for k, v in late.items()}


if __name__ == "__main__":
    q = series("NASDAQ100")["1986":]
    cash = series("DGS3MO").reindex(q.index, method="ffill") / 100 / 252
    r, s = q.pct_change() - cash, chart.signals(q)
    w0 = (sum(s[k] for k in chart.CHOSEN) / 4).shift()
    ours = w0 * r - w0.diff().abs() * 1e-4
    dates, slow = rules(q.index)
    groups = (("日子", dates, ("1994", "2010"), ("2011", "2026")), ("数据", slow, ("2003", "2015"), ("2016", "2026")))

    def table(rs, a, b):
        rows = {}
        for k, w in rs.items():
            w = w.astype(float)
            x = (w * r - w.diff().abs().fillna(0) * 1e-4)[a:b]
            n = len(x) // 2
            m = stats(x, ours[a:b], 0, 252)
            both = np.maximum(w, w0) if k in dates else w0 * (.5 + w)  # 日子类：那天加到满仓；数据类：好时 1.5 倍坏时半仓
            y = (both * r - both.diff().abs() * 1e-4)[a:b]
            sh = lambda v: v.mean() / v.std() * 252 ** .5
            rows[k] = {"年化": m["年化"], "夏普": m["夏普"], "对波段αt": m["αt"], "对纳指αt": stats(x, r[a:b], 0, 252)["αt"], "前半": x[:n].mean() * 252, "后半": x[n:].mean() * 252, "叠进波段夏普增减": sh(y) - sh(ours[a:b])}
        return pd.DataFrame(rows).T.astype(float)

    # 核对开会日：1994 年以后联储改利率的日子，应该大多落在开会日当天或后一天
    for name in ("DFEDTAR", "DFEDTARU"):
        t = series(name)
        c = t.index[(t.diff() != 0) & t.diff().notna() & (t.index >= "1994-02-01")]
        miss = [str(d.date()) for d in c if not any(d - pd.Timedelta(days=k) in FED for k in (0, 1))]
        print(f"{name}：改利率 {len(c)} 次，不在开会日的（临时会）{miss}")
    for name, rs, old, new in groups:
        t = table(rs, *old)
        good = [k for k in t.index if t.loc[k, ["对波段αt", "对纳指αt"]].min() > 2.5 and t.loc[k, ["前半", "后半"]].min() > 0 and t.loc[k, "叠进波段夏普增减"] > .05]
        print(f"\n{name}类 {len(rs)} 条，{old[0]}–{old[1]}，过关 {good}\n" + t.sort_values("对波段αt", ascending=False).head(9).round(3).to_string())
        if "--final" in sys.argv and good:
            print(f"\n{new[0]} 年以后\n" + table({k: rs[k] for k in good}, *new).round(3).to_string())
    fast = pd.read_pickle("cache/us/luck.pkl")["QQQ"][[0, 5, 10, 15, 20, 25]].mean(axis=1)[:"2021"]
    print("\n日内策略在这些日子（2016–2021，每天平均 bp，和其余日子比的 t）")
    for k in ("开会日", "开会前一天", "开会后一天", "非农日", "非农后一天"):
        m = dates[k].reindex(fast.index).fillna(False).astype(bool)
        x, y = fast[m] * 1e4, fast[~m] * 1e4
        print(f"  {k}：{len(x)} 天 {x.mean():.1f}，其余 {y.mean():.1f}，t {(x.mean() - y.mean()) / (x.var() / len(x) + y.var() / len(y)) ** .5:.1f}")
    if "--final" in sys.argv:
        for name, g in pd.read_pickle("cache/us/luck.pkl").items():
            for a, b in (("2016", "2021"), ("2022", "2026")):
                x = g[[0, 5, 10, 15, 20, 25]].mean(axis=1)[a:b]
                m = x.index.isin(FED)
                sh = lambda v: v.mean() / v.std() * 252 ** .5
                print(f"{name} {a}–{b}：开会 {m.sum()} 天平均 {x[m].mean() * 1e4:.1f}bp（赚钱的 {(x[m] > 0).mean():.0%}），其余 {x[~m].mean() * 1e4:.1f}bp，夏普 {sh(x):.2f} → {sh(x.where(~m, 0)):.2f}")
