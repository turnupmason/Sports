"""丁：平时的日内单先挂自己这边最优价 10 秒，没成交再吃。
python3 passive.py fetch   随机抽 1,000 单，取到达时和 10 秒后的报价、中间全部成交（只读历史行情，原始数据只留 cache，不进仓库；可中断续跑）
python3 passive.py judge   按预注册判分"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from acct import BP, E, MONEY, RES, ROOT, run

sys.path.insert(0, str(ROOT / "phase3_review"))
import quotes_r as Q  # noqa
from base import play  # noqa

BOX, N, WAIT = ROOT / "cache/us/exec/passive.jsonl", 1000, 10
FINE = set("@FIEOKX56 ")  # 正常的即时成交；晚报、均价、衍生定价一类的不算数


def orders():
    T, _, L = play("A2", log=True)
    L = L[(L.腿 == 0) & (L.状态 != 3) & (L.股数 != 0) & ~L.成交分钟.isin((381, 389))]
    L = L.assign(权=(L.股数.abs() * L.价 / T.nav.shift().fillna(MONEY).reindex(L.日期).to_numpy()), 边=np.sign(L.股数), 分=L.成交分钟.astype(int))
    return L[["日期", "分", "边", "权"]].reset_index(drop=True), L


def fetch():
    J, _ = orders()
    J = J.sample(N, random_state=20261225)
    done = {(x["d"], x["m"]) for x in map(json.loads, open(BOX))} if BOX.exists() else set()
    f = open(BOX, "a")

    def one(j):
        d, m = str(j.日期.date()), j.分
        if (d, m) in done:
            return
        day = pd.Timestamp(d).tz_localize("America/New_York")
        t = day + pd.Timedelta(minutes=570 + m, seconds=Q.DELAY)
        e = t + pd.Timedelta(seconds=WAIT)
        a, b = Q.edge("TQQQ", t, day, True), Q.edge("TQQQ", e, day, True)
        x = Q.ask(f"https://data.alpaca.markets/v2/stocks/trades?feed=sip&symbols=TQQQ&limit=10000&start={Q.iso(t)}&end={Q.iso(e)}")
        p = [z["p"] for z in (x["trades"] or {}).get("TQQQ", []) if set("".join(z["c"])) <= FINE]
        f.write(json.dumps({"d": d, "m": m, "side": int(j.边), "w": j.权, "b0": a["bp"], "a0": a["ap"], "b1": b["bp"], "a1": b["ap"], "lo": min(p, default=None), "hi": max(p, default=None), "n": len(p), "more": bool(x.get("next_page_token"))}) + "\n")
        f.flush()
    with ThreadPoolExecutor(3) as p:
        for k, _ in enumerate(p.map(one, J.itertuples())):
            if k % 100 == 0:
                print("挂单", k, time.strftime("%H:%M:%S"), flush=True)
    print("挂单 取完", flush=True)


def saved(x):
    """每单省多少（bp）：市价单的成本减挂单的成本，都对到达时的买卖中间价。"""
    mid = (x.b0 + x.a0) / 2
    buy = x.side > 0
    hit = np.where(buy, x.lo < x.b0, x.hi > x.a0)
    late = np.where(buy, x.a1 - mid, mid - x.b1)
    half = (x.a0 - x.b0) / 2
    return pd.DataFrame({"挂到了": hit, "市价": half / mid * 1e4, "挂单": np.where(hit, -half, late) / mid * 1e4}, x.index).assign(省=lambda z: z.市价 - z.挂单)


def judge(n=20_000):
    x = pd.DataFrame(map(json.loads, open(BOX))).sort_values(["d", "m"]).reset_index(drop=True)
    assert not x.more.any()
    z = saved(x).assign(w=x.w, y=x.d.str[:4].astype(int), d=x.d)
    avg = lambda s: np.average(s.省, weights=s.w)
    g = (z.省 * z.w).groupby(z.d).sum(), z.w.groupby(z.d).sum()
    i = np.random.default_rng(20261225).integers(0, len(g[0]), (n, len(g[0])))
    b = g[0].to_numpy()[i].sum(1) / g[1].to_numpy()[i].sum(1)
    h = [avg(z[z.y <= 2020]), avg(z[z.y > 2020])]
    o = {"类": "丁", "单": len(z), "挂到了的比例": z.挂到了.mean(), "市价每边 bp": np.average(z.市价, weights=z.w), "挂单每边 bp": np.average(z.挂单, weights=z.w), "没挂到的那些多付": np.average(z[~z.挂到了].挂单, weights=z[~z.挂到了].w),
         "省": avg(z), "95%低": np.quantile(b, .025), "95%高": np.quantile(b, .975), "p": (b <= 0).mean(), "2016–2020 省": h[0], "2021–2026 省": h[1]}
    o["过"] = bool(o["95%低"] > 0 and min(h) > 0)
    c = list(BP["TQQQ"])
    c[0] -= o["省"]
    from acct import line
    u, v = line(run()), line(run(bp=BP | {"TQQQ": tuple(c)}))
    o |= {"装回去每年多赚": v["年化"] - u["年化"], "装回去回撤多几个点": (v["盘中回撤"] - u["盘中回撤"]) * 100}
    o["过"] &= bool(v["年化"] > u["年化"] and v["盘中回撤"] <= u["盘中回撤"])
    pd.DataFrame([o]).to_csv(RES / "丁.csv", index=False, encoding="utf-8-sig")
    print(pd.Series(o).to_string())


if __name__ == "__main__":
    {"fetch": fetch, "judge": judge}[sys.argv[1]]()
