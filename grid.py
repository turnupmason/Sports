"""市面上最常见的网格马丁 EA 的真实结局：逆势开仓，每亏一格就加仓，回到均价止盈。只用来说明风险，不是我们的策略。"""
import numpy as np

import hourly


def simulate(name, factor, gap=0.003, target=0.001, base=0.02, leverage=100):
    """base 是首单占本金的倍数。返回 (爆仓日期或 None, 爆仓前最高收益, 盈利月份比例, 最终净值, 最大浮亏)。"""
    d = hourly.load(name)
    o, h, l, half = (d[x].to_numpy() for x in ("open", "high", "low", "half"))
    slow = d.close.rolling(20).mean().shift().to_numpy()
    cash, peak, way, legs, month, worst = 1.0, 1.0, 0, [], {}, 0.0
    night = (d.day.ne(d.day.shift()) * d.day.diff().dt.days.clip(1, 3).fillna(0)).to_numpy()
    for i in range(20, len(d)):
        s = half[i] * o[i]
        if not way:
            way = -1 if o[i] > slow[i] else 1
            legs = [(o[i] + way * s, base * cash)]
        units = sum(q / p for p, q in legs)
        mean = sum(q for _, q in legs) / units
        bad, good = (l[i] - s, h[i] - s) if way > 0 else (h[i] + s, l[i] + s)
        before = len(legs)
        while way * (legs[-1][0] - bad) / legs[-1][0] >= gap and len(legs) < 30:  # 一路加仓
            p = legs[-1][0] * (1 - way * gap)
            legs.append((p, legs[-1][1] * factor))
            units = sum(q / p for p, q in legs)
            mean = sum(q for _, q in legs) / units
        lots = sum(q for _, q in legs)
        cash -= lots * hourly.SWAP * night[i]
        worst = min(worst, (cash + way * units * (bad - mean)) / peak - 1)
        if cash + way * units * (bad - mean) - lots * hourly.SLIP <= lots / leverage * 0.5:  # 保证金不够，强平
            return d.index[i].date(), peak - 1, np.mean(np.diff([1.0, *month.values()]) > 0), 0.0, -1.0
        if len(legs) == before and way * (good - mean) / mean >= target:  # 同一根里刚加过仓就不算止盈
            cash += lots * (target - 2 * hourly.SLIP)
            way = 0
            peak = max(peak, cash)
        month[d.index[i].strftime("%Y%m")] = cash
    return None, peak - 1, np.mean(np.diff([1.0, *month.values()]) > 0), cash, worst


if __name__ == "__main__":
    for name in ("AUDCAD", "AUDNZD", "NZDCAD", "EURUSD", "GBPUSD", "XAUUSD"):
        for factor in (1.0, 1.5, 2.0):
            wide = dict(gap=0.006, target=0.002) if name == "XAUUSD" else {}
            dead, best, wins, end, worst = simulate(name, factor, **wide)
            print(f"{name} 加仓倍数 {factor}：爆仓前最多赚 {best:+.0%}，赚钱月份 {wins:.0%}，{'爆仓于 ' + str(dead) if dead else f'没爆仓，最终 {end - 1:+.0%}，中途最大浮亏 {worst:.0%}'}")
