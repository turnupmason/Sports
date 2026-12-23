"""第 1、2 项：成交和挂单。五种极端情况，原版（engine3）和修正版（engine_fix）各跑一遍。
名字带“原版复现”的，通过＝缺陷真的存在。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boot  # noqa
import engine_fix as F  # noqa

OLD = boot.original()
LOG = {k: i for i, k in enumerate(F.LOG)}
OUT = {k: i for i, k in enumerate(F.OUT)}


def play(way, V=None, O=None, days=2, part=0.0, fix=True, delay=0, cxl=0, thr=0.0, old=False, div=0.0, ratio=1.0, half=None, borrow=0.0):
    """一只日内品种（0 号）、一只波段（1 号，不用）、一只短债（2 号，不用）。1 万美元，每股 100，满仓 100 股。way：{(天, 第几次判断): 方向}，没写的沿用上一个。"""
    n, K = days, 72
    o = np.full((3, n, 390), 100.0) if O is None else O
    c = pd.DataFrame(o.reshape(3, -1)).ffill(axis=1).to_numpy().reshape(o.shape).copy()  # 估值价往前填
    v = np.where(np.isnan(o), 0.0, 1e6) if V is None else V
    w = np.zeros((1, n, K))
    for d in range(n):
        last = 0.0
        for k in range(K):
            last = way.get((d, k), last)
            w[0, d, k] = last
    dv, rt = np.zeros((3, n)), np.ones((3, n))
    dv[0, 1:], rt[0, 1:] = div, ratio
    act = np.ones(n, bool) if half is None else ~np.isin(np.arange(n), half)
    a = (10_000.0, act, w, boot.M.DEC, np.ones((1, n)), np.zeros((1, n)), np.zeros((1, n)), np.ones((1, n)), o, c, v, c[:, :, 389].copy(), dv, rt, np.r_[0.0, np.ones(n - 1)],
         np.array([0]), np.array([1]), 2, np.array([1.0]), np.array([1.0]), False, 0.0, 1.9, 1e9, 0.0675, np.zeros((3, 3)), 0.0, .1, True, part, thr, False, False, 0, delay)
    r, _, L, _ = OLD.walk(*a, 1000) if old else F.walk(*a, fix, borrow, cxl, 1000)
    return r, L


def flat(x=np.nan, at=(389,), days=2, d=0):
    """第 d 天这些分钟没有成交（或换成别的价）。"""
    o = np.full((3, days, 390), 100.0)
    o[0, d, list(at)] = x
    return o


LONG = {(0, 0): 1.0}  # 第一天 10:00 起一直做多 100 股，15:59 要平
held = lambda L: L[L[:, LOG["状态"]] != 3][:, LOG["股数"]].sum() if L.shape[1] > 13 else L[:, LOG["股数"]].sum()


# ---------- 原版复现 ----------
def test_原版复现_最后一分钟零成交仍按估值价清仓():
    r, L = play(LONG, O=flat(), old=True)
    assert L[-1, LOG["股数"]] == -100 and L[-1, LOG["价"]] == 100 and L[-1, LOG["成交分钟"]] == 389
    assert r[0, OUT["没成交的单"]] == 1 and abs(r[0, 0] - 10_000) < 1e-9  # 只记了数，现金和持仓照样更新


def test_原版复现_参与率5pct总量1股仍卖出100股():
    v = np.full((3, 2, 390), 1e6)
    v[0, 0, 389] = 1
    r, L = play(LONG, V=v, part=.05, old=True)
    assert L[-1, LOG["股数"]] == -100 and r[0, OUT["没成交的单"]] == 0  # 连异常都不记


def test_原版复现_最后一分钟不受延迟约束():
    _, L = play(LONG, delay=1, old=True)
    assert L[-1, LOG["成交分钟"]] == 389 and L[-1, LOG["判断分钟"]] == 388


# ---------- 情况一：最后一分钟无成交 ----------
def test_零成交不许平_剩仓过夜_次日开盘先平():
    o = flat()
    o[0, 1, :] = 95.0  # 第二天跳空低开 5%
    o[0, 1, 0] = np.nan  # 第一分钟还没有成交，估值仍是昨天的 100
    r, L = play({**LONG, (1, 0): 1.0}, O=o)
    end = L[(L[:, 0] == 0)]
    assert end[-1, LOG["状态"]] == 3 and end[-1, LOG["股数"]] == -100 and end[-1, LOG["持股"] if "持股" in LOG else LOG["原仓"]] == 100
    assert r[0, OUT["作废的单"]] == 1 and abs(r[0, OUT["收盘残留日内倍"]] - 1) < 1e-9
    nxt = L[L[:, 0] == 1]
    assert nxt[0, LOG["状态"]] == 4 and nxt[0, LOG["成交分钟"]] == 1 and nxt[0, LOG["价"]] == 95 and nxt[0, LOG["股数"]] == -100  # 在第一个真有成交的分钟，按跳空后的价
    assert nxt[1, LOG["股数"]] > 0 and nxt[1, LOG["成交分钟"]] == 30  # 平干净以后，10:00 的新仓照常
    assert abs(r[1, OUT["隔夜盈亏"]]) < 1e-9 and r[1, 0] < 9_600  # 亏损记在第二天


def test_净值照估值价算但现金持仓不动():
    r, L = play(LONG, O=flat())
    assert abs(r[0, 0] - 10_000) < 1e-9 and L[L[:, 0] == 0][-1, LOG["现金后"]] == 0  # 100 股还在，现金没回来


# ---------- 情况二：只有 1 股 ----------
@pytest.mark.parametrize("part,filled", [(.05, 0), (1.0, 1)])
def test_总量1股(part, filled):
    v = np.full((3, 2, 390), 1e6)
    v[0, 0, 389] = 1
    _, L = play(LONG, V=v, part=part)
    d0 = L[(L[:, 0] == 0) & (L[:, LOG["状态"]] != 3)]
    assert d0[:, LOG["股数"]].sum() == 100 - filled


# ---------- 情况三：部分成交后停牌 ----------
def test_部分成交后停牌到收盘():
    o = flat(at=range(382, 390))
    v = np.where(np.isnan(o), 0.0, 1e6)
    v[0, 0, 380:382] = 400  # 5% 参与率：每分钟最多 20 股
    r, L = play({(0, 0): 1.0, (0, 70): 0.0}, O=o, V=v, part=.05)  # 15:50 那次判断要清仓
    d0 = L[L[:, 0] == 0]
    sells = d0[(d0[:, LOG["股数"]] < 0) & (d0[:, LOG["状态"]] != 3)]
    assert list(sells[:, LOG["股数"]]) == [-20, -20] and r[0, OUT["部分成交的单"]] == 2
    assert d0[-1, LOG["状态"]] == 3 and d0[-1, LOG["股数"]] == -60
    nxt = L[L[:, 0] == 1]
    assert nxt[0, LOG["状态"]] == 4 and nxt[0, LOG["股数"]] == -60 and nxt[0, LOG["成交分钟"]] == 0


# ---------- 情况四：撤单回报晚到 ----------
def test_撤单回报晚到_不发新单_记终态不明_次日先平():
    o = flat(at=range(386, 389))  # 15:56 起停牌，15:59 恢复一分钟
    way = {(0, 70): 1.0}  # 15:50 判断开 100 股
    v = np.where(np.isnan(o), 0.0, 1e6)
    v[0, 0, 380:386] = 1  # 几乎没量，开仓单一直挂着
    r, L = play(way, O=o, V=v, cxl=1, part=1.0)
    d0 = L[L[:, 0] == 0]
    done = d0[d0[:, LOG["状态"]] != 3]
    assert done[:, LOG["股数"]].sum() == 100  # 15:59 撤单还没生效，老单子照样成交了
    assert not (done[:, LOG["股数"]] < 0).any()  # 回报没到，不许发平仓单冒充已平
    assert r[0, OUT["终态不明"]] == 1 and r[0, OUT["收盘残留日内倍"]] > .99
    assert L[L[:, 0] == 1][0, LOG["状态"]] == 4  # 第二天第一件事是补平


def test_终态不明时不重复开仓():
    v = np.full((3, 2, 390), 1e6)
    v[0, 0, :389] = 1  # 每分钟只有 1 股，单子一直挂着
    way = {(0, 0): 1.0, (0, 1): .5, (0, 2): 1.0, (0, 3): 0.0}
    _, L = play(way, V=v, cxl=6, part=1.0)
    pos = np.cumsum(L[(L[:, 0] == 0) & (L[:, LOG["状态"]] != 3)][:, LOG["股数"]])
    assert pos.max() <= 100 and pos.min() >= 0


# ---------- 情况五：16:00 后重试 ----------
def test_收盘后不再成交():
    _, L = play(LONG, O=flat())
    done = L[L[:, LOG["状态"]] != 3]
    assert (done[:, LOG["成交分钟"]] <= 389).all()
    assert not ((done[:, 0] == 0) & (done[:, LOG["股数"]] < 0)).any()


# ---------- 次日记账 ----------
def test_空仓过夜付股息借券_拆股换股数():
    o = flat(days=2)
    r, L = play({(0, 0): -1.0}, O=o, div=1.0, borrow=.36)
    assert abs(r[1, OUT["分红"]] + 100) < 1e-9 and abs(r[1, OUT["借券费"]] - 10_000 * .36 / 360) < 1e-9
    o2 = flat(days=2)
    o2[0, 1] = 50.0
    r, L = play(LONG, O=o2, ratio=2.0)
    assert L[L[:, 0] == 1][0, LOG["股数"]] == -200 and abs(r[1, 0] - 10_000) < 1e-9


def test_半天市也先补平():
    r, L = play(LONG, O=flat(days=3), days=3, half=[1])
    assert L[L[:, 0] == 1][0, LOG["状态"]] == 4 and len(L[L[:, 0] == 1]) == 1


def test_开仓限制挡不住减仓():
    """A2 的 40% 门槛、总敞口上限都不许拦补平和收盘平仓。"""
    r, L = play({**LONG, (0, 5): 1.0}, O=flat(), thr=.99)
    assert L[L[:, 0] == 1][0, LOG["股数"]] == -100


def test_晚一分钟就平不掉():
    r, _ = play(LONG, delay=1)
    assert r[0, OUT["收盘残留日内倍"]] > .99


# ---------- 和原版的关系 ----------
@pytest.mark.parametrize("thr", [0.0, .4])
def test_关掉修正就和原版逐日逐单相同(thr):
    a, b = OLD.bplus(thr=thr, bp=OLD.measured(), log=True), F.bplus(thr=thr, bp=F.measured(), log=True, fix=False)
    assert (a[0].nav.to_numpy() == b[0].nav.to_numpy()).all() and len(a[2]) == len(b[2]) and (a[2].股数.to_numpy() == b[2].股数.to_numpy()).all()


@pytest.mark.parametrize("thr", [0.0, .4])
def test_真实历史里再也没有按估值价成交(thr):
    T, _, L = F.bplus(thr=thr, bp=F.measured(), log=True)
    d = L[L.状态 != 3]
    names = ("QQQM", "SGOV", "TQQQ")
    O, _, V, *_ = F.block(names)
    i, j, m = F.M.cal()[0].get_indexer(d.日期), d.代码.map({s: k for k, s in enumerate(names)}).to_numpy(), d.成交分钟.astype(int).to_numpy()
    assert not np.isnan(O[j, i, m]).any() and (np.abs(d.股数) <= V[j, i, m] + 1e-9).all() and T.没成交的单.sum() == 0
