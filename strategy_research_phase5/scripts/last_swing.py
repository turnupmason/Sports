"""亥：波段四条换市场、换年代，一个参数不动。python3 last_swing.py → results/亥.csv、亥_年代.csv"""
import io, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import chart  # noqa
from options import series  # noqa

RES = Path(__file__).resolve().parents[1] / "results"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
sh = lambda x: x.mean() / x.std() * 252 ** .5 if x.std() > 0 else np.nan


def french(name):
    z = zipfile.ZipFile(ROOT / f"cache/french_new/{name}_CSV.zip" if (ROOT / f"cache/french_new/{name}_CSV.zip").exists() else ROOT / f"cache/french_new/{name}.zip")
    rows = [l.split(",") for l in z.read(z.namelist()[0]).decode("latin1").splitlines()]
    rows = [r for r in rows if len(r) >= 5 and len(r[0].strip()) == 8 and r[0].strip().isdigit()]
    t = pd.DataFrame([[float(v) for v in r[1:5]] for r in rows], pd.to_datetime([r[0].strip() for r in rows]), ["m", "s", "h", "rf"]) / 100
    return t[~t.index.duplicated()].query("m > -0.9")


def markets():
    out = {k: french(f) for k, f in {"美国全市场": "F-F_Research_Data_Factors_daily", "欧洲": "Europe_3_Factors_Daily", "日本": "Japan_3_Factors_Daily", "亚太除日本": "Asia_Pacific_ex_Japan_3_Factors_Daily"}.items()}
    c = series("NASDAQ100"); cash = series("DGS3MO").reindex(c.index, method="ffill").fillna(5) / 100 / 252
    out["纳指 100"] = pd.DataFrame({"m": c.pct_change() - cash, "rf": cash}).dropna()
    return out


def own(t, w, bp=1e-4, cut=None):
    """超额收益里扣掉跟大盘涨跌的部分。贝塔按每个日历年各算一次，免得几十年只用一个数。"""
    y = w.shift() * t.m - w.diff().abs().shift().fillna(0) * bp
    y, m = y.dropna(), t.m.reindex(y.dropna().index)
    g = y.index.year
    beta = pd.DataFrame({"y": y, "m": m}).groupby(g).apply(lambda d: d.y.cov(d.m) / d.m.var() if len(d) > 30 else np.nan)
    a = y - m * beta.reindex(g).to_numpy()
    return y, a.dropna()


if __name__ == "__main__":
    rows, eras = [], []
    for name, t in markets().items():
        c = (1 + t.m + t.rf).cumprod()  # 含息价
        s = chart.signals(c)
        W = {k: s[k] for k in chart.CHOSEN} | {"四条平均": sum(s[k] for k in chart.CHOSEN) / 4, "只留两条超跌": (s[chart.CHOSEN[0]] + s[chart.CHOSEN[1]]) / 2, "只留两条顺势": (s[chart.CHOSEN[2]] + s[chart.CHOSEN[3]]) / 2}
        for k, w in W.items():
            for bp in (1e-4, 5e-4):
                y, a = own(t, w, bp)
                for lab, z in (("1990–2026", slice("1990", "2026")), ("2011–2026", slice("2011", "2026"))):
                    q = a[z]; yy = q.groupby(q.index.year).sum()
                    rows.append({"市场": name, "规则": k, "每边bp": bp * 1e4, "段": lab, "自己多赚每年": q.mean() * 252, "夏普": sh(q), "t": sh(q) * (len(q) / 252) ** .5, "为正的年份": (yy > 0).mean(), "原样夏普": sh(y[z])})
            y, a = own(t, w)
            for a0 in range(1930, 2030, 10):
                q = a[str(a0):str(a0 + 9)]
                if len(q) > 500:
                    eras.append({"市场": name, "规则": k, "年代": f"{a0}s", "自己多赚每年": q.mean() * 252, "t": sh(q) * (len(q) / 252) ** .5})
            if name == "美国全市场":
                for a0, a1 in ((1950, 1969), (1970, 1989), (1990, 2009), (2010, 2026)):
                    q = a[str(a0):str(a1)]; eras.append({"市场": name, "规则": k, "年代": f"{a0}–{a1}", "自己多赚每年": q.mean() * 252, "t": sh(q) * (len(q) / 252) ** .5})
    t, e = pd.DataFrame(rows), pd.DataFrame(eras)
    t.to_csv(RES / "亥.csv", index=False, encoding="utf-8-sig"); e.to_csv(RES / "亥_年代.csv", index=False, encoding="utf-8-sig")
    for lab in ("1990–2026", "2011–2026"):
        z = t[(t.每边bp == 1) & (t.段 == lab)]
        print(lab, "自己多赚每年（%）"); print((z.pivot(index="规则", columns="市场", values="自己多赚每年") * 100).round(1).to_string())
        print("t"); print(z.pivot(index="规则", columns="市场", values="t").round(1).to_string())
        print("为正的年份"); print(z.pivot(index="规则", columns="市场", values="为正的年份").round(2).to_string())
    print("美国按年代（%/年）"); u = e[e.市场 == "美国全市场"]; print((u.pivot(index="规则", columns="年代", values="自己多赚每年") * 100).round(1).to_string())
    u = e[e.市场 == "纳指 100"]; print("纳指按年代"); print((u.pivot(index="规则", columns="年代", values="自己多赚每年") * 100).round(1).to_string())
