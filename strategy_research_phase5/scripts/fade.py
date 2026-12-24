"""褪色警报：规则要是真的不灵了，多久能看出来；好好的时候误报多不多。只报告，不改仓位。
python3 fade.py        定线（results/褪色_定线.csv、褪色_线.json）并报到今天的读数
python3 fade.py now    只报读数"""
import json
import sys

from acct import *
from keep2 import legs, split

F = RES / "褪色_线.json"
N, YEARS, BLOCK, SEED = 4000, 3, 21, 20261225


def history():
    T, L = run(bond="IEF", late=True, log=True); b, f = T.nav.shift().fillna(MONEY), rf.reindex(T.index)
    x = legs(T, L); w = x.attrs["波段倍数"]; x = x.div(b, axis=0)
    q = pd.Series(E.px("QQQ")["close"], days); q = ((q + E.px("QQQ")["div"]) / q.shift() - 1).reindex(T.index)
    s = x.波段 + T.利息 / b; beta, own = split(s, w, q, f)
    cost = (L[L.格子 < 2].groupby("天").成本.sum().reindex(range(len(T))).fillna(0).to_numpy() / b).mean()
    c = L[L.格子 == 2].groupby("天").成本.sum().reindex(range(len(T))).fillna(0).to_numpy() / b
    return {"日内": (x.日内, cost), "波段自己的本事": (s - w * f - beta * (q - f), c.mean())}, {"beta": float(beta)}


def draw(x, seed=SEED):
    g = np.random.default_rng(seed); n = 252 * YEARS; k = int(np.ceil(n / BLOCK))
    s = g.integers(0, len(x) - BLOCK + 1, (N, k)); return x[(s[..., None] + np.arange(BLOCK)).reshape(N, -1)[:, :n]]


def cusum(P, mid, sd):
    """越赚越低、越亏越高的累计分，见底归零。返回每条路径每天的分。"""
    z, s, out = (mid - P) / sd, np.zeros(len(P)), np.empty(P.shape, np.float32)
    for i in range(P.shape[1]):
        s = np.maximum(0, s + z[:, i]); out[:, i] = s
    return out


def main():
    H, meta = history(); rows, line = [], {}
    for n, (x, cost) in H.items():
        v, mu, sd = x.to_numpy(), x.mean(), x.std()
        gross = mu + cost; dead = -cost
        P = draw(v); mid = (.65 * gross - cost + dead) / 2  # 好坏之间的中点；“好”按打过折的 65% 算
        S = {k: cusum(P - mu + m, mid, sd) for k, m in {"照历史": mu, "只剩 65%": .65 * gross - cost, "只剩一半": .5 * gross - cost, "全没了": dead}.items()}
        top = {k: z.max(1) for k, z in S.items()}
        h = float(np.quantile(top["只剩 65%"], .90))
        hit = lambda k, d: float((S[k][:, :d].max(1) > h).mean())
        for k in S:
            first = np.where((S[k] > h).any(1), (S[k] > h).argmax(1), 10 ** 6); rows.append({"看哪条": n, "实情": k, "一年内响": hit(k, 252), "两年内响": hit(k, 504), "三年内响": hit(k, 756), "一半情况多少天内响": float(np.median(first)) if np.median(first) < 10 ** 6 else np.nan})
        line[n] = {"线": h, "中点": float(mid), "日波动": float(sd)}
        z = cusum(v[None], mid, sd)[0]; print(n, "历史上最高读数", round(float(z.max()), 1), "在", x.index[int(z.argmax())].date(), "线", round(h, 1), "历史上响过", bool(z.max() > h), "末日读数", round(float(z[-1]), 1))
        line[n]["历史末读数"] = float(z[-1])
    t = pd.DataFrame(rows); t.to_csv(RES / "褪色_定线.csv", index=False, encoding="utf-8-sig"); print(t.round(3).to_string())
    json.dump(line | meta, open(F, "w"), ensure_ascii=False, indent=1)


def now():
    """前向：模拟盘每天的日内毛利÷前一天净值，从 0 重新累计。"""
    d = pd.read_csv(ROOT / "strategy_research_phase2/Forward_Testing/records/daily_A.csv", encoding="utf-8-sig", parse_dates=["日期"]).set_index("日期")["2026-12-28":]
    p = json.load(open(F))["日内"]
    if d.empty:
        return print(f"褪色警报·日内：前向还没有正式的一天，读数 0（线 {p['线']:.1f}）")
    x = pd.to_numeric(d.日内毛利) / pd.to_numeric(d.净值).shift().fillna(pd.to_numeric(d.净值).iloc[0])
    s = float(cusum(x.to_numpy()[None], p["中点"], p["日波动"])[0][-1])
    print(f"褪色警报·日内：{len(d)} 天，读数 {s:.1f}，线 {p['线']:.1f}，{'！！响了，停下来查' if s > p['线'] else '没响'}")


if __name__ == "__main__":
    now() if sys.argv[1:] == ["now"] else (main(), now())
