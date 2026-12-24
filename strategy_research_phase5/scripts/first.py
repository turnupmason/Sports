"""甲、乙、丙按预注册判分。python3 first.py → results/甲.csv、乙.csv、丙.csv、判分.csv"""
from acct import *
from acct import line as L_
sys.path.insert(0, str(ROOT / "exec_review/scripts"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
x2 = lambda *s: {k: (tuple(np.array(v) * 2) if k in s else v) for k, v in BP.items()}
cagr = lambda r: (1 + r).prod() ** (252 / len(r)) - 1


def boot(d, n=20_000, block=21, seed=20261225, q=.9):
    """日差按整块重抽 → 年化均值的区间、单边 p。"""
    g, x = np.random.default_rng(seed), d.to_numpy()
    k = int(np.ceil(len(x) / block))
    c = np.r_[0, np.cumsum(x)]
    s = g.integers(0, len(x) - block + 1, (n, k))
    m = (c[s + block] - c[s]).sum(1) / (k * block) * 252
    return x.mean() * 252, *np.quantile(m, [(1 - q) / 2, (1 + q) / 2]), (m <= 0).mean()


def jia():
    no = np.zeros(len(days), int)  # 整天不许新开空
    rows, ok = [], []
    for v, kw in {"A2": {}, "B+": {"thr": 0}, "七成A2": {"f": .7}}.items():
        T = {"照原规则（想空就能空）": run(**kw), "借不到、也不顶替": None, "借不到、改买 SQQQ": run(**kw, inv=True), "改买 SQQQ，SQQQ 成本加倍": run(**kw, inv=True, bp=x2("SQQQ"))}
        from base import line as B_, play
        a = play(v, ban=no)[0]
        for k, t in T.items():
            rows.append({"版本": v, "情形": k, **(({c: B_(a)[c] for c in ("年化", "波动", "夏普", "盘中回撤", "最差一天", "2018", "2022")}) if t is None else L_(t))})
        z = pd.DataFrame(rows).query("版本==@v").set_index("情形")
        n, b, s = z.iloc[0], z.iloc[1], z.iloc[2]
        g = [(s[c] - b[c]) / (n[c] - b[c]) for c in ("年化", "2022")]
        ok.append({"类": "甲", "版本": v, "补回几成·每年": g[0], "补回几成·2022": g[1], "回撤多几个点": (s.盘中回撤 - n.盘中回撤) * 100, "过": g[0] >= .5 and g[1] >= .5 and s.盘中回撤 - n.盘中回撤 <= .01})
    return pd.DataFrame(rows), pd.DataFrame(ok)


def yi():
    rows, ok = [], []
    for v, kw in {"A2": {}, "七成A2": {"f": .7}, "B+": {"thr": 0}}.items():
        a = run(**kw)
        rows.append({"版本": v, "情形": "短债一直拿着", **L_(a)})
        for s in ("IEF", "TLT"):
            t = run(**kw, bond=s)
            d = np.log1p(t.r) - np.log1p(a.r)
            m, lo, hi, p = boot(d)
            h = [cagr(t.r[c]) - cagr(a.r[c]) for c in (slice("2016", "2020"), slice("2021", "2026"))]
            x, y = L_(t), L_(a)
            rows.append({"版本": v, "情形": f"月末 5 天换成 {s}", **x, "多赚": m, "90%低": lo, "90%高": hi, "p": p, "2016–2020 多": h[0], "2021–2026 多": h[1]})
            if s == "IEF":
                ok.append({"类": "乙", "版本": v, "多赚": m, "90%低": lo, "p": p, "夏普": x["夏普"] - y["夏普"], "回撤多几个点": (x["盘中回撤"] - y["盘中回撤"]) * 100, "过": lo > 0 and x["夏普"] > y["夏普"] and x["盘中回撤"] <= y["盘中回撤"] and min(h) > 0})
    return pd.DataFrame(rows), pd.DataFrame(ok)


def bing():
    from tax_fix import Person, after, ledger
    from base import play
    X, _, G = play("A2", log=True)
    bk = ledger(X, G)
    t = pd.Series({(fd, nt): after(bk, Person(fed=fd, niit=nt), len(X))[1] for fd in (0, .12, .22, .24, .32, .35, .37) for nt in (False, True) if fd > .2 or not nt})  # 和罗斯账户同一张成本表
    n = L_(run())
    rows = [{"情形": "普通账户，税前", **n}]
    T = {"罗斯账户": run(roth=True), "罗斯账户，TQQQ、SQQQ 成本加倍": run(roth=True, bp=x2("TQQQ", "SQQQ")), "罗斯账户，月末换国债": run(roth=True, bond="IEF"), "罗斯账户，七成": run(roth=True, f=.7), "罗斯账户，七成，月末换国债": run(roth=True, f=.7, bond="IEF")}
    rows += [{"情形": k, **L_(t)} for k, t in T.items()]
    z = pd.DataFrame(rows).set_index("情形")
    b = t[(.24, False)]
    a, c = z.loc["罗斯账户"], z.loc["罗斯账户，TQQQ、SQQQ 成本加倍"]
    print("A2 普通账户税后（同一张成本表；联邦税率、加不加 3.8%）\n", t.round(4).to_string())
    return z.reset_index(), pd.DataFrame([{"类": "丙", "版本": "A2", "罗斯": a.年化, "普通账户税后 24%": b, "回撤多几个点": (a.盘中回撤 - n["盘中回撤"]) * 100, "成本加倍还高": c.年化 > b, "过": a.年化 > b and a.盘中回撤 - n["盘中回撤"] <= .01 and c.年化 > b}])


def hebing():
    """过线的各合成一次：普通账户 ＝A2＋月末国债（借不到券才改 SQQQ）；罗斯账户＝甲＋乙＋丙。"""
    q = pd.Series(E.px("QQQ")["close"], days); q = (q + E.px("QQQ")["div"]) / q.shift() - 1
    T = {"普通：A2 原样": run(), "普通：A2＋月末国债": run(bond="IEF"), "普通：同上，整段借不到券": run(bond="IEF", inv=True), "普通：七成＋月末国债": run(f=.7, bond="IEF"), "罗斯：A2＋月末国债": run(roth=True, bond="IEF"), "罗斯：七成＋月末国债": run(roth=True, f=.7, bond="IEF")}
    y = pd.DataFrame({k: (1 + t.r).groupby(t.index.year).prod() - 1 for k, t in T.items()} | {"一直拿 QQQ": (1 + q[FULL:END]).groupby(q[FULL:END].index.year).prod() - 1})
    y.round(4).to_csv(RES / "合并_逐年.csv", encoding="utf-8-sig")
    print(y.mul(100).round(1).to_string())
    return pd.DataFrame([{"组合": k, **L_(t)} for k, t in T.items()]), pd.DataFrame()


if __name__ == "__main__":
    ok = []
    for n, f in (("甲", jia), ("乙", yi), ("丙", bing), ("合并", hebing)):
        t, o = f()
        t.to_csv(RES / f"{n}.csv", index=False, encoding="utf-8-sig"); ok.append(o)
        print("\n", n, "\n", t.round(4).to_string(index=False), "\n", o.round(4).to_string(index=False), flush=True)
    z = pd.concat(ok, ignore_index=True)
    m = z[(z.类 == "乙") & (z.版本 != "B+")]
    print("乙做两次校正后最大 p", min(m.p.max() * 2, 1))
    z.to_csv(RES / "判分.csv", index=False, encoding="utf-8-sig")
