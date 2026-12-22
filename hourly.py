"""小时线数据和成交模拟。外汇来自 FXCM 公开的买卖价（2012 年起，仅限个人使用，不进 git），黄金来自 MT4 导出的单边价（2004–2025）。"""
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

from fx import CACHE

GOLD_FILE = Path("/home/user/feziwemelvin/xauusd-gold-price/XAU_1h_data.csv")  # github.com/FeziweMelvin/XAUUSD-Gold-Price
MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
CROSSES = ["EURGBP", "EURCHF", "EURJPY", "GBPJPY", "AUDCAD", "AUDNZD", "NZDCAD", "GBPCHF", "EURAUD", "AUDJPY", "CADCHF", "NZDJPY", "AUDCHF", "NZDCHF"]
GROUPS = {"直盘": MAJORS, "交叉盘": CROSSES, "黄金": ["XAUUSD"]}
SLIP = 0.3e-4        # 每次成交的佣金加滑点
GOLD_SPREAD = 2e-4   # 黄金没有买卖价，按来回万分之二点差
SWAP = 0.01 / 365    # 过一夜的隔夜加价
SEALED = "2020-01-01"


def load(name):
    """列：open high low close（中间价）、half（开盘时的半个点差，占价格比例），索引为 UTC 的 K 线开始时间。"""
    saved = CACHE / f"{name}.pkl"
    if saved.exists():
        return pd.read_pickle(saved)
    if name == "XAUUSD":
        d = pd.read_csv(GOLD_FILE, sep=";")
        d.index = pd.to_datetime(d.Date, format="%Y.%m.%d %H:%M")
        out = d[["Open", "High", "Low", "Close"]].set_axis(["open", "high", "low", "close"], axis=1).astype(float)
        out["half"] = GOLD_SPREAD / 2
        # 平台时间的 0 点是纽约 17 点
        out.index = (out.index - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    else:
        texts = [gzip.decompress(f.read_bytes()) for f in sorted((CACHE / "h1").glob(f"{name}_*.csv.gz"))]
        d = pd.concat([pd.read_csv(io.BytesIO(t)) for t in texts if len(t) > 100])
        d.index = pd.to_datetime(d.DateTime, format="%m/%d/%Y %H:%M:%S.%f", utc=True)
        out = pd.DataFrame({k.lower(): (d[f"Bid{k}"] + d[f"Ask{k}"]) / 2 for k in ("Open", "High", "Low", "Close")})
        out["half"] = ((d.AskOpen - d.BidOpen) / 2 / out.open).clip(lower=0)
    out = out[~out.index.duplicated()].sort_index()
    ny, ldn = out.index.tz_convert("America/New_York"), out.index.tz_convert("Europe/London")
    out["ny"], out["ldn"], out["dow"] = ny.hour, ldn.hour, ny.dayofweek
    out["day"] = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)  # 交易日从纽约 17 点开始
    out.to_pickle(saved)
    return out


def trade(d, pos):
    """pos 是每根 K 线收盘时想要的仓位（-1 到 1），下一根开盘按买卖价成交。返回按波动率配仓后的 (毛收益, 净收益, 仓位)。"""
    step = d.open.shift(-1) / d.open - 1
    # 数据断层超过 4 天的不算盈亏
    step = step.where(pd.Series(d.index, d.index).diff().shift(-1) < pd.Timedelta(days=4), 0)
    vol = step.shift(2).ewm(halflife=24 * 20, min_periods=24 * 20).std() * (24 * 252) ** 0.5
    held = pos.shift(1).fillna(0)
    # 换方向时按当时波动定手数，长期持仓每周一重新定一次
    week = d.day.dt.dayofweek.eq(0) & d.day.ne(d.day.shift(1))
    size = (0.10 / vol).where(held.ne(held.shift(1)) | week).ffill().fillna(0).clip(upper=5)
    held = held * size
    gross = (held * step).fillna(0)
    night = d.day.ne(d.day.shift(1)) * d.day.diff().dt.days.clip(1, 3).fillna(0)
    cost = held.diff().abs().fillna(0) * (d.half + SLIP) + held.shift(1).abs().fillna(0) * night * SWAP
    return gross, gross - cost, held


def daily(d, x):
    return x.groupby(d.day).sum()
