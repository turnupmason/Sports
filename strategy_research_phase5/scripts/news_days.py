"""十丙：物价、就业、联储决议公布那天拿多头。日期来自圣路易斯联储历史数据站（cache/alfred）。python3 news_days.py → results/十丙.csv
物价每年二月多一个“季节因子重算”的日期，正式数据在后，取当月最后一个；就业偶尔有年度修订的日期，正式数据在前，取当月第一个。
联储只有每年四次带经济预测的会议有官方日期（2011-04 起）；另外四次拿不到，不用记忆里的日期。"""
import re

from acct import *
from last_swing import markets

D = ROOT / "cache/alfred"
read = lambda f: pd.Series(pd.to_datetime(re.findall(r"^\d{4}-\d\d-\d\d", (D / f"{f}.txt").read_text(), re.M)))


def dates():
    c, j, s = read("cpi"), read("jobs"), read("sep")
    return {"物价": c.groupby(c.dt.to_period("M")).last(), "就业": j.groupby(j.dt.to_period("M")).first(), "联储": s[s >= "2011-04-01"]}


def diff(x, on):
    """公布日平均 − 其他日子平均（基点），和不假定波动相同的 t。"""
    a, b = x[on], x[~on]
    d = a.mean() - b.mean()
    return d * 1e4, d / (a.var() / len(a) + b.var() / len(b)) ** .5, len(a)


if __name__ == "__main__":
    K_, mk, rows = dates(), markets(), []
    allday = pd.DatetimeIndex(pd.concat(K_.values()).unique())
    for name in ("美国全市场", "纳指 100"):
        m = mk[name].m
        for kind, dd in {**K_, "合起来": pd.Series(allday)}.items():
            on = pd.Series(m.index.isin(pd.DatetimeIndex(dd)), m.index)
            for a, b in (("2010", "2026"), ("2010", "2017"), ("2018", "2026"), ("1987", "2009")):
                if kind == "联储" and a == "1987": continue
                z = m[a:b]; d, t, n = diff(z, on[a:b]); rows.append({"市场": name, "哪种": kind, "段": f"{a}–{b}", "天数": n, "公布日比平日多bp": d, "t": t, "公布日平均bp": z[on[a:b]].mean() * 1e4, "平日平均bp": z[~on[a:b]].mean() * 1e4})
    x = pd.DataFrame(rows); x.to_csv(RES / "十丙.csv", index=False, encoding="utf-8-sig"); print(x.round(2).to_string())
