"""第 9 项（一）：2026-12-23 实时和重放差 3 次判断、2 次股数，差在哪。只读历史行情（全市场 sip、单个交易所 iex），不碰交易接口。
重建办法：机器人那时 15 分钟以前用全市场分钟线、最近 15 分钟只有 IEX 的。把两种线都取回来，照这个规则拼出每个判断时刻“当时看得到的”行情，再用冻结机器人自己的判断函数算一遍。"""
import importlib.util
import sys
from datetime import datetime, timedelta

import pandas as pd

import boot
from boot import ROOT, save

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("v1", ROOT / "strategy_validation/frozen_strategy/daybot_v1.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
B.KEYS = ROOT / "cache/alpaca.curl"
raw = B.call


def readonly(method, url, body=None):
    assert method == "GET" and url.startswith("https://data.alpaca.markets/v2/stocks/bars"), "复核只许读历史行情"
    return raw(method, url, body)


B.call = readonly
DAY = datetime(2026, 12, 23, 9, 30, tzinfo=B.NY)

if __name__ == "__main__":
    end = DAY + timedelta(minutes=390)
    sip, iex = (B.bars(DAY, end, f)[DAY.date()] for f in ("sip", "iex"))
    hist = B.bars(DAY - timedelta(days=40), DAY - timedelta(hours=9), "sip")
    past = [hist[k] for k in sorted(hist) if len(hist[k]) > 380]
    old = pd.read_csv(boot.P3 / "Forward_Testing/records/signals_diff.csv").query("类别=='日内判断'").set_index("分钟")
    rows = []
    for m in range(29, 385, 5):
        full = sip.keys() & set(range(m + 1))
        seen = {i: iex[i] for i in iex if i <= m} | {i: sip[i] for i in sip if i <= m + 1 - 16}  # 第 m 分钟走完后 3 秒：全市场线只到 16 分钟前
        a = {k: B.decide(seen, past, k) for k in range(m, m - 30, -5) if k >= 29}
        b = {k: B.decide({i: sip[i] for i in full}, past, k) for k in range(m, m - 30, -5) if k >= 29}
        clock = lambda k: f"{(570 + k + 1) // 60}:{(570 + k + 1) % 60:02d}"
        rows.append({"时刻": clock(m), "重建_当时看得到": sum(a.values()) / 6, "机器人日志": old.实时_目标.get(m), "重放_事后全市场": sum(b.values()) / 6, "原对账重放": old.重放_目标.get(m), "当时价": B.close_at(seen, m), "日志价": old.实时_价.get(m), "全市场价": B.close_at(sip, m), "不一样的是哪一份": "、".join(f"{clock(k)} 那份：当时 {a[k]}，事后 {b[k]}" for k in a if a[k] != b[k])})
    t = save(pd.DataFrame(rows), "forward_1223_rebuild")
    print("重建和日志判断不同的次数", int(((t.重建_当时看得到 - t.机器人日志).abs() > .011).sum()), "｜重放复现不同", int(((t.重放_事后全市场 - t.原对账重放).abs() > 1e-6).sum()), "｜日志价对不上", int(((t.当时价 - t.日志价).abs() > 1e-6).sum()))
    print(t[t.不一样的是哪一份 != ""].to_string())
    m = 44
    first, before = sip[0][0], B.close_at(past[-1], 389)
    noise = sum(abs(B.close_at(d, m) / d[0][0] - 1) for d in past[-14:]) / 14
    vw = lambda day: sum((x[1] + x[2] + x[3]) / 3 * x[4] for i, x in day.items() if i <= m) / sum(x[4] for i, x in day.items() if i <= m)
    seen = {i: iex[i] for i in iex if i <= m} | {i: sip[i] for i in sip if i <= m - 15}
    up = max(first, before) * (1 + noise)
    print({"10:15 上沿": round(up, 4), "当时看到的收盘": B.close_at(seen, m), "全市场收盘": B.close_at(sip, m), "当时均价线": round(vw(seen), 4), "全市场均价线": round(vw(sip), 4), "过线差bp": round((B.close_at(sip, m) / up - 1) * 1e4, 2), "当时差bp": round((B.close_at(seen, m) / up - 1) * 1e4, 2)})
