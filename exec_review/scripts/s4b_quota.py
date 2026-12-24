"""旁证（登记以外，2026-12-24 加算）：TQQQ 版比 QQQ 版多赚的那一点，是成交便宜，还是额度占得少。约 5 秒。
让 QQQ 版占的额度和 TQQQ 一样多（每 1 倍占三分之二份），别的不动，固定成本表。"""
from base import *  # noqa
from base import save

if __name__ == "__main__":
    y, rows = lambda r: (1 + r).prod() ** (252 / len(r)) - 1, []
    for n, l in {"A2（日内用 TQQQ）": E.FIRST, "A2（日内用 QQQ，照登记）": Q, "A2（日内用 QQQ，额度占得和 TQQQ 一样）": {"QQQ": ("QQQ", "QQQM", 1.0, 2 / 3)}}.items():
        T = E.run(["QQQ"], bp=BP, legs=l, thr=.4)[0]
        rows.append({"版本": n, "每年": y(T.r), "短债利息一年占净值": (T.短债分红 / T.nav.shift().fillna(MONEY)).mean() * 252})
    print(save(pd.DataFrame(rows), "s4_额度旁证").round(4).to_string())
