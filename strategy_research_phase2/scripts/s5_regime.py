"""阶段五：能不能在下单前认出日内会亏的行情。特征全部取自判断那一分钟收盘以前；标签是这份从进到出扣成本后的收益（当天结束，跨年不重叠，天然隔离）。
逐年往前滚：训练只用当年 1 月 1 日以前的全部成交（至少两年），规则和模型参数都在训练段里定，第二年照用；2016–2017 不改。
W1/W2：训练段里按中位数分两半，挑“按天 t 值”差得最大的一个特征，差的那半减半／停掉。
L1–L3：模型预测低于训练段预测中位数的，减半。参数用训练段最后一年做验证挑（逻辑回归 C 三选一；树模型叶子最少样本三选一）。"""
import sys
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import ev
import trades
from ev import DEC, RAW, US, V1
from exp import F, at_entry, desk, s, vix
from judge import fill, row, verdict

warnings.filterwarnings("ignore")
mk, n, days = s.mk, s.n, desk.days
base = s.tranche()
vol = F.vol
tile = lambda x: np.repeat(np.asarray(x, float).reshape(-1, 1), len(DEC), 1)
px = s.sw.c
ret = px.pct_change()
back = lambda x: x.shift().reindex(days).to_numpy()


def adx_atr():
    d = pd.read_pickle(US / "rawday_QQQ.pkl").reindex(days)
    h, l, c = d.h, d.l, d.c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    e = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
    a = e(tr)
    p, m = 100 * e(up.where((up > dn) & (up > 0), 0)) / a, 100 * e(dn.where((dn > up) & (dn > 0), 0)) / a
    return e(100 * (p - m).abs() / (p + m)).shift().to_numpy(), (a / c).shift().to_numpy()


adx, atr = adx_atr()
rv = lambda m: np.sqrt((F.r[:, 1:m] ** 2).sum(1) * 390 / m) / vol[:, 0]
c5 = mk.c[:, 4::5]
flip = np.c_[np.zeros((n, 2)), np.cumsum(np.diff(np.sign(np.diff(c5, axis=1)), axis=1) != 0, 1)]
sp = V1.market("SPY")
sg = np.cumsum(np.sign(np.diff(np.c_[mk.o0, mk.c], axis=1)) * mk.v, 1) / np.maximum(np.cumsum(mk.v, 1), 1)
v30 = pd.DataFrame(mk.v).T.rolling(30).mean().T.to_numpy()
q20 = back(px.pct_change(20)) - pd.Series(sp.close, days).pct_change(20).shift().to_numpy()
FX = {
    "1 昨天涨跌": tile(back(ret)), "2 隔夜跳空幅度": tile(np.abs(mk.o0 / F.b[:, 0] - 1) / vol[:, 0]), "3 开盘15分钟波动": tile(rv(15)), "4 开盘30分钟波动": tile(rv(30)),
    "5 开盘30分钟区间宽": tile((mk.h[:, :30].max(1) - mk.l[:, :30].min(1)) / mk.o0 / vol[:, 0]), "6 已穿越均价线次数": F.cross[:, DEC], "7 5分钟方向已反转次数": flip[:, (DEC + 1) // 5 - 1], "8 离均价线距离": np.abs(mk.c / mk.vwap - 1)[:, DEC] / vol,
    "9 当天已实现波动": F.rv[:, DEC] / vol, "10a 过去5日波动÷20日": tile(back(ret.rolling(5).std() / ret.rolling(20).std())), "10b 过去10日波动": tile(back(ret.rolling(10).std())), "10c 过去20日波动": tile(back(ret.rolling(20).std())),
    "11 相对成交量": F.rvol[:, DEC], "12 趋势效率": F.er[:, DEC], "13 ADX": tile(adx), "14 ATR÷价": tile(atr), "15 QQQ比SPY强（20日）": tile(q20), "16 昨天VIX": tile(vix.reindex(days, method="ffill").shift()),
    "17 量价方向一致": np.abs(sg[:, DEC]), "18 近30分钟成交额": (v30 * mk.c)[:, DEC]}
names = list(FX)
T0 = desk.run()
t = trades.intraday(desk, T0)
i = np.searchsorted(days, t.日期)
j = (t.判断分钟.to_numpy() - 29) // 5
X = np.column_stack([FX[k][i, j] for k in names]).astype(float)
y = t.净利占净值.to_numpy() * 1e4
yr = t.日期.dt.year.to_numpy()
d_ = t.日期.to_numpy()
good = np.isfinite(X).all(1)
print("成交", len(t), "特征齐全", good.sum())


def day_t(v, day):
    g = pd.Series(v).groupby(day).sum()
    return g.mean() / g.std() * len(g) ** .5


def split_t(a, v, day):
    """按中位数分两半，每天两半净利之差的 t。"""
    m = np.median(a)
    return m, day_t(np.where(a > m, v, -v) - 0, day)


if __name__ == "__main__":
    # 单变量：五档、单调性、两段、多重检验
    rows, bins = {}, {}
    for k, nm in enumerate(names):
        a, v = X[good, k], y[good]
        b = pd.qcut(pd.Series(a).rank(method="first"), 5, labels=False).to_numpy()
        bins[nm] = [v[b == z].mean() for z in range(5)]
        f = yr[good] < 2021
        _, tt = split_t(a, v, d_[good])
        rho = pd.Series(a).corr(pd.Series(v), method="spearman")
        g = pd.DataFrame({"d": d_[good], "x": np.where(a > np.median(a), v, -v)}).groupby("d").x.sum().to_numpy()
        sgn = np.random.default_rng(ev.SEED).choice([-1, 1], (5000, len(g)))
        p = (np.abs((sgn * g).sum(1)) >= abs(g.sum())).mean()
        rows[nm] = {f"第{z + 1}档每笔净bp": bins[nm][z] for z in range(5)} | {"高半−低半（按天t）": tt, "2016-20 t": split_t(a[f], v[f], d_[good][f])[1], "2021-26 t": split_t(a[~f], v[~f], d_[good][~f])[1], "秩相关": rho, "p": p}
    u = pd.DataFrame(rows).T
    o = u.p.sort_values()
    u["Holm p"] = pd.Series(np.maximum.accumulate(np.minimum(o.to_numpy() * np.arange(len(o), 0, -1), 1)), o.index)
    u["两段同号"] = u["2016-20 t"] * u["2021-26 t"] > 0
    u.to_csv(RAW / "s5_univariate.csv", encoding="utf-8-sig")
    print(u.round(2).to_string())

    # 六种行情：判断那一刻就能定的简单定义，按顺序归类
    med = lambda k: pd.DataFrame(FX[k]).expanding(60).median().shift().to_numpy()[i, j]
    A = {k: FX[k][i, j] for k in names}
    hv, ef = A["9 当天已实现波动"] > med("9 当天已实现波动"), A["12 趋势效率"] > med("12 趋势效率")
    lab = np.select([(A["16 昨天VIX"] > 30) | (A["9 当天已实现波动"] > 2.0), A["6 已穿越均价线次数"] >= 12, ef & hv, ef & ~hv, ~ef & hv], ["极端风险", "快速反转（已穿越12次以上）", "趋势延续（效率高、波动大）", "弱趋势（效率高、波动小）", "高波动震荡"], "低波动震荡")
    h = yr < 2021
    reg = pd.DataFrame({k: {"笔数": (m := lab == k).sum(), "每笔净bp": y[m].mean(), "毛bp（占成交额）": t.毛利占净值[m].sum() / (t.金额 / t.净值)[m].sum() * 1e4, "算术年净%": y[m].sum() / len(T0) * 2.52, "胜率": (y[m] > 0).mean(), "按天t": day_t(y[m], d_[m]), "2016-20每笔": y[m & h].mean(), "2021-26每笔": y[m & ~h].mean()} for k in np.unique(lab)}).T
    reg.to_csv(RAW / "s5_regimes.csv", encoding="utf-8-sig")
    print(reg.round(2).to_string())

    # 往前滚
    mult = {k: np.ones(base.shape) for k in ("W1", "W2", "L1", "L2", "L3")}
    picks, auc = [], []
    from sklearn.metrics import roc_auc_score
    allX = np.stack([FX[k] for k in names], -1).astype(float)
    dyr = days.year.to_numpy()
    z = (y > 0).astype(int)
    rd = ret.reindex(days).fillna(0).to_numpy()
    for Y in range(2018, 2027):
        tr, te = good & (yr < Y), good & (yr == Y)
        rowsY = np.flatnonzero(dyr == Y)
        # W：挑一个特征
        st = [split_t(X[tr, k], y[tr], d_[tr]) for k in range(len(names))]
        k = int(np.argmax([abs(a[1]) for a in st]))
        m0, tv = st[k]
        fx = FX[names[k]][rowsY]
        bad = (fx <= m0) if tv > 0 else (fx > m0)
        mult["W1"][rowsY] = np.where(bad, .5, 1)
        mult["W2"][rowsY] = np.where(bad, 0., 1)
        side = np.where(X[te, k] > m0, 1, -1) * np.sign(tv)
        picks.append({"年": Y, "挑中": names[k], "训练段t": tv, "好的一边": "高" if tv > 0 else "低", "第二年 好半−坏半 每笔bp": y[te][side > 0].mean() - y[te][side < 0].mean()})
        # L1、L3
        inner, val = tr & (yr < Y - 1), tr & (yr == Y - 1)
        sc = StandardScaler().fit(X[tr])
        clip = lambda a: np.clip(np.nan_to_num(a), -4, 4)
        full = allX[rowsY].reshape(-1, len(names))
        fin = np.isfinite(full).all(1)
        def use(model, S):
            tp = model.predict_proba(S(X[tr]))[:, 1]
            p = np.full(len(full), np.nan)
            p[fin] = model.predict_proba(S(full[fin]))[:, 1]
            return np.where(p < np.median(tp), .5, 1.0).reshape(len(rowsY), -1), roc_auc_score(z[te], model.predict_proba(S(X[te]))[:, 1]), roc_auc_score(z[tr], tp)
        S = lambda a: clip(sc.transform(a))
        best = max((.001, .01, .1), key=lambda C: roc_auc_score(z[val], LogisticRegression(C=C).fit(S(X[inner]), z[inner]).predict_proba(S(X[val]))[:, 1]))
        mult["L1"][rowsY], a1, b1 = use(LogisticRegression(C=best).fit(S(X[tr]), z[tr]), S)
        mk_ = lambda q: LGBMClassifier(max_depth=2, num_leaves=4, n_estimators=100, learning_rate=.03, min_child_samples=q, subsample=.7, subsample_freq=1, colsample_bytree=.5, reg_lambda=10, random_state=ev.SEED, n_jobs=2, verbose=-1)
        I = lambda a: a
        leaf = max((100, 300, 600), key=lambda q: roc_auc_score(z[val], mk_(q).fit(X[inner], z[inner]).predict_proba(X[val])[:, 1]))
        mult["L3"][rowsY], a3, b3 = use(mk_(leaf).fit(X[tr], z[tr]), I)
        # L2：两状态 HMM，训练段日收益；第二年逐日用“截至昨天”的滤波状态
        past = np.flatnonzero(dyr < Y)
        hm = GaussianHMM(2, covariance_type="diag", n_iter=200, random_state=ev.SEED).fit(rd[past, None] * 100)
        lo_, st_ = hm.means_[:, 0], np.sqrt(hm.covars_.reshape(2, -1)[:, 0])
        P = np.zeros((len(days), 2)); q = hm.startprob_
        for a in range(rowsY[-1] + 1):
            q = q @ hm.transmat_ if a else q
            P[a] = q  # 开盘前的概率（只含到昨天）
            q = q * np.exp(-.5 * ((rd[a] * 100 - lo_) / st_) ** 2) / st_
            q = q / q.sum()
        high = P[:, int(np.argmax(st_))] > .5
        ti = high[i]
        worse = y[tr & ti].mean() < y[tr & ~ti].mean()
        mult["L2"][rowsY] = np.where(high[rowsY] == worse, .5, 1.0)[:, None]
        auc.append({"年": Y, "逻辑回归C": best, "逻辑回归 训练AUC": b1, "逻辑回归 第二年AUC": a1, "树模型 叶最少样本": leaf, "树模型 训练AUC": b3, "树模型 第二年AUC": a3, "HMM 判为差的状态": "高波动" if worse else "低波动", "HMM 高波动天占比": high[rowsY].mean()})
    pd.DataFrame(picks).to_csv(RAW / "s5_walkforward_picks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(auc).to_csv(RAW / "s5_models_auc.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(picks).round(2).to_string(), "\n", pd.DataFrame(auc).round(3).to_string())
    T02 = desk.run(bp=2.0, fee=6e-5)
    b = row(desk, T0.r, T0, twice=T02.r)
    regt = pd.read_csv(ev.HERE / "Experiment_Registry.csv").set_index("编号")
    res, keep = {}, {"对照": T0.r}
    for k, m in mult.items():
        way = s.way(at_entry(base, m))
        T, T2 = desk.run(way=way), desk.run(way=way, bp=2.0, fee=6e-5)
        keep[k] = T.r
        res[k] = row(desk, T.r, T, T0.r, T2.r) | {"方向": regt.方向[k], "设置": regt.设置[k]}
    r = pd.DataFrame(res).T
    num = [c for c in r if c not in ("方向", "设置")]
    r[num] = r[num].astype(float)
    r = verdict(r, b)
    fill(r)
    r.to_csv(RAW / "exp_5b.csv", encoding="utf-8-sig")
    pd.DataFrame(keep).to_parquet(RAW / "exp_5b_daily.parquet")
    print(r[["设置", "年化", "回撤", "夏普", "换手", "2022年", "夏普差", "p", "Holm p", "夏普差16-20", "夏普差21-26", "结论"]].round(3).to_string())
