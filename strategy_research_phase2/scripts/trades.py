"""修正版 B+ 的逐笔明细：日内每份从进到出算一笔（TQQQ 真实价），波段每条规则从买到卖算一笔（QQQM 真实价），另有合并持仓版。
每笔带上下单那一刻就知道的特征；持仓时长、全天量这类事后才知道的列名都以“事后_”开头，只用来归因。"""
import numpy as np
import pandas as pd

import ev
from ev import DEC
from sig2 import Feat


def intraday(desk, T, s=None):
    """T：desk.run() 的每日账。s：天×71 每次判断的方向（默认原版）。"""
    F, mk = Feat(desk.s), desk.s.mk
    s = desk.s.tranche() if s is None else s
    k = (desk.days >= T.index[0]) & (desk.days <= T.index[-1])
    t, nav0 = desk.D["TQQQ"], T.nav.shift().fillna(1e4).reindex(desk.days).to_numpy()
    full = T.日内满仓等效倍.reindex(desk.days).to_numpy() * nav0 / 3 / t["o"][:, 0]  # 满仓股数（近似用昨日净值）
    vix = pd.to_numeric(pd.read_csv(ev.ROOT / "cache/long/VIXCLS.csv", index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
    vix = vix.reindex(desk.days, method="ffill").shift().to_numpy()
    px = desk.s.sw.c
    ma50 = ((px > px.rolling(50).mean()) * 1.0).shift().reindex(desk.days).to_numpy()  # 昨天收盘的，今天开盘前就知道
    c = ev.CFG["costs"]
    bp, fee = c["bp"]["TQQQ"] * 1e-4, c["sell_fee"]
    rows = []
    for a in range(6):
        js = np.arange(a, len(DEC), 6)
        x = np.where(k[:, None], s[:, js], 0)
        ch = np.diff(np.c_[np.zeros(len(x)), x], axis=1) != 0
        for i in np.flatnonzero(ch.any(1)):
            p0, prevpnl, cnt, turns = 0, np.nan, 0, 0
            js2 = np.flatnonzero(ch[i])
            for u, j in enumerate(js2):
                d = x[i, j]
                if d == 0:
                    continue
                m, e = DEC[js[j]], DEC[js[js2[u + 1]]] if u + 1 < len(js2) else 388
                pin, pout = t["o"][i, m + 1], t["o"][i, e + 1]
                q = full[i] / 6
                turns += p0 == -d
                g = q * d * (pout - pin)
                cost = q * ((pin + pout) * bp + (pout if d > 0 else pin) * fee)
                z = F.noise[i, m]
                line = max(F.hi[i, 0] * (1 + z), mk.vwap[i, m]) if d > 0 else min(F.lo[i, 0] * (1 - z), mk.vwap[i, m])
                px = mk.c[i, m]
                rows.append((desk.days[i], a, d, m, e, pin, pout, q, g, cost, nav0[i], d * (px / line - 1) * 1e4, d * (px / line - 1) / F.vol[i, 0], d * (px / mk.vwap[i, m] - 1) * 1e4, F.cross[i, m], turns, F.vol[i, 0], F.rvol[i, m], F.er[i, m], F.rv[i, m] / F.vol[i, 0], vix[i], 1 if d * (2 * ma50[i] - 1) > 0 else 0, prevpnl, cnt, "反手" if p0 == -d else "空仓开", t["v"][i, m + 1], mk.v[i, m], F.rv[i, 388] / F.vol[i, 0], F.cross[i, 388]))
                prevpnl, cnt, p0 = g - cost, cnt + 1, d
    out = pd.DataFrame(rows, columns=["日期", "份", "方向", "判断分钟", "离场判断", "进价", "出价", "股数", "毛利", "成本", "净值", "突破幅度bp", "突破幅度÷日波动", "离均价线bp", "已穿越均价线", "已反手", "过去14天日波动", "相对成交量", "趋势效率", "当天已实现波动÷日波动", "昨天VIX", "顺50日线", "这份上一笔净利", "这份当天第几笔", "开法", "TQQQ那一分钟成交股数", "QQQ那一分钟成交股数", "事后_全天波动÷日波动", "事后_全天穿越次数"])
    out["净利"] = out.毛利 - out.成本
    out["金额"] = out.股数 * out.进价
    out["持有分钟"] = out.离场判断 - out.判断分钟
    for f in ("毛利", "净利", "成本"):
        out[f + "占净值"] = out[f] / out.净值
    return out


def swing(desk, T):
    """波段四条规则各自从买到卖（每条 0.375 倍净值，按进场那天净值），以及 QQQM 合并持仓从零到零。"""
    s, D = desk.s, desk.D["QQQM"]
    rules = {"RSI2 超跌": s.sw.cut(s.sw.oversold()), "连跌三天": s.sw.cut(s.sw.drops()), "MACD 零轴": s.sw.cut(s.sw.macd()), "站上 50 日线": s.sw.cut(s.sw.above())}
    k = np.flatnonzero((desk.days >= T.index[0]) & (desk.days <= T.index[-1]) & s.full)
    nav = T.nav.reindex(desk.days).to_numpy()
    rows = []
    for n, w in rules.items():
        v, i = w[k], 0
        while i < len(v):
            if not v[i]:
                i += 1
                continue
            j = i
            while j < len(v) and v[j]:
                j += 1
            a, e = k[i], k[j] if j < len(v) else k[-1]
            pin, pout = D["o"][a, 381], D["o"][e, 381] if j < len(v) else D["close"][e]
            div = D["div"][a + 1:e + 1].sum()
            q = nav[a] * .375 / pin
            cost = q * ((pin + pout) * 1e-4 + pout * 3e-5)
            gapdn = min([0.0] + [D["o"][x, 0] / D["close"][x - 1] - 1 for x in range(a + 1, e + 1)])
            rows.append((n, desk.days[a], desk.days[e], pin, pout, q, q * (pout - pin + div), cost, nav[a], e - a, gapdn, "平" if j < len(v) else "未平"))
            i = j
    t = pd.DataFrame(rows, columns=["规则", "进场日", "出场日", "进价", "出价", "股数", "毛利", "成本", "净值", "持有交易日", "期间最差跳空", "状态"])
    t["净利"] = t.毛利 - t.成本
    t["净利占净值"] = t.净利 / t.净值
    return t


def episodes(T, L):
    """合并持仓：日内按“TQQQ 净仓从零开、同方向、到零或反手”算一笔；波段按 QQQM 从零到零。直接从订单流水出。"""
    nav0 = T.nav.shift().fillna(1e4)
    out = []
    x = L[L.代码 == "TQQQ"].sort_values(["日期", "分钟"])
    for day, g in x.groupby("日期"):
        pos, cash, c, start, n = 0.0, 0.0, 0.0, None, 0
        for r in g.itertuples():
            q, left = r.股数, 0.0
            if pos * q < 0 and abs(q) > abs(pos):
                left, q = q + pos, -pos
            f = q / r.股数
            if pos == 0:
                start = r.分钟
            pos += q; cash -= q * r.价; c += (r.滑点 + r.规费) * f; n += 1
            if abs(pos) < 1e-9:
                out.append((day, "日内", start, r.分钟, cash, c, nav0[day], n))
                pos, cash, c, n = 0.0, 0.0, 0.0, 0
                if left:
                    pos, cash, c, start, n = left, -left * r.价, (r.滑点 + r.规费) * (1 - f), r.分钟, 1
    e = pd.DataFrame(out, columns=["日期", "类别", "开始分钟", "结束分钟", "毛利", "成本", "净值", "订单数"])
    e["净利占净值"] = (e.毛利 - e.成本) / e.净值
    return e
