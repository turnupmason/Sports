"""第 1、2 项：原版 34 次“最后一分钟没成交、按估值价补”的单，逐笔查清：哪天、哪只、哪条腿、多少钱，当时全市场有没有成交、有没有报价、够不够量。
只读历史报价和成交记录；原文存 cache/us/phase3_review_fallback.json（不进仓库）。"""
import json

import pandas as pd

import boot
from boot import E, M
from quotes_r import ask, iso, two

FILE = M.US / "phase3_review_fallback.json"
RUN = {"B+": dict(thr=0.0), "A2": dict(thr=.4)}


def fetch(days_):
    old = json.loads(FILE.read_text()) if FILE.exists() else {}
    for d, s in days_:
        k = f"{s}-{d}"
        if k in old:
            continue
        day = pd.Timestamp(d).tz_localize("America/New_York")
        a, b, _ = two([s], d, 389)[s]
        t = ask(f"https://data.alpaca.markets/v2/stocks/trades?feed=sip&limit=10000&symbols={s}&start={iso(day + pd.Timedelta(minutes=570 + 380))}&end={iso(day + pd.Timedelta(hours=16))}")["trades"].get(s, [])
        old[k] = {"看得到": a, "到达后": b, "成交": [{i: x.get(i) for i in ("t", "p", "s", "c", "x")} for x in t]}
        FILE.write_text(json.dumps(old))
    return old


if __name__ == "__main__":
    rows = []
    for v, o in RUN.items():
        T, _, L = E.bplus(bp=E.measured(), log=True, fix=False, **o)
        n0 = T.nav.shift().fillna(1e4)
        x = L[L.状态 == 2]
        assert len(x) == T.没成交的单.sum() == 34
        Q = fetch([(str(r.日期.date()), r.代码) for r in x.itertuples()])
        for r in x.itertuples():
            d = str(r.日期.date())
            q = Q[f"{r.代码}-{d}"]
            day = pd.Timestamp(d).tz_localize("America/New_York")
            late = [t for t in q["成交"] if pd.Timestamp(t["t"]) >= day + pd.Timedelta(minutes=570 + 389)]
            wait = [t for t in q["成交"] if pd.Timestamp(t["t"]) < day + pd.Timedelta(minutes=570 + 389)]
            a, b = q["看得到"], q["到达后"]
            u, side = b or a, ("ask" if r.股数 > 0 else "bid")
            px, sz = (u and u[{"ask": "ap", "bid": "bp"}[side]]), (u and u[{"ask": "as", "bid": "bs"}[side]] * 100)
            f = lambda z: pd.Timestamp(z["t"]).tz_convert("America/New_York").strftime("%H:%M:%S") if z else ""
            rows.append({"版本": v, "日期": d, "代码": r.代码, "是哪条腿": {0: "日内", 1: "波段", 2: "闲钱短债"}[int(r.腿)], "买卖": "买" if r.股数 > 0 else "卖", "股数": abs(r.股数), "判断时刻": "15:51 单" if r.判断分钟 == 380 else "15:59 单", "原版按估值价": r.价, "金额": abs(r.股数) * r.价, "占前一日净值": abs(r.股数) * r.价 / n0[r.日期],
                         "15:51–15:58成交笔数": len(wait), "15:51–15:58成交股数": sum(t["s"] for t in wait), "15:59成交笔数": len(late), "15:59成交股数": sum(t["s"] for t in late), "看得到的报价时刻": f(a), "报价已过秒": round((day + pd.Timedelta(minutes=959, seconds=5) - pd.Timestamp(a["t"])).total_seconds(), 1) if a else None, "到达后首个报价时刻": f(b), "买一": u and u["bp"], "卖一": u and u["ap"], "对手价": px, "对手量（股）": sz, "够不够量": None if not u else "够" if sz >= abs(r.股数) else "只够一部分", "对手价比原版差bp": None if not u else (1 if r.股数 > 0 else -1) * (px / r.价 - 1) * 1e4,
                         "数据缺还是真没成交": "那一分钟有零散成交（不进分钟线）" if late else "有报价，全市场零成交" if u else "报价也没有，待验证", "归类": "有报价" if u else "没有报价"})
    t = boot.save(pd.DataFrame(rows), "fallback_34")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60)
    print(t.drop(columns=["版本", "是哪条腿"]).head(34).to_string())
    print(t.groupby(["版本", "代码", "是哪条腿", "数据缺还是真没成交", "够不够量"], dropna=False).agg(单数=("股数", "size"), 金额=("金额", "sum")), t.对手价比原版差bp.describe())
