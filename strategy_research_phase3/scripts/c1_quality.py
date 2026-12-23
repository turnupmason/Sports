"""2.2 数据质量：在算任何收益之前定好哪些标的合格。每只一行。"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "Engine"))
import market as M  # noqa

INFO = {  # 上市日、跟踪什么、结构上要小心什么（公开资料，写的是常识性事实；细节见报告附录 A）
    "QQQ": ("1999-03-10", "纳指 100", ""), "SPY": ("1993-01-22", "标普 500", ""), "DIA": ("1998-01-14", "道指", ""), "IWM": ("2000-05-22", "罗素 2000", ""), "VTI": ("2001-05-24", "美国全市场", ""), "MDY": ("1995-05-04", "标普中盘 400", ""),
    "XLK": ("1998-12-16", "标普科技", "2018-09 行业重分类，谷歌、脸书移出"), "XLF": ("1998-12-16", "标普金融", "2016-09 房地产分出成 XLRE"), "XLE": ("1998-12-16", "标普能源", ""), "XLV": ("1998-12-16", "标普医疗", ""), "XLI": ("1998-12-16", "标普工业", ""), "XLY": ("1998-12-16", "标普可选消费", "亚马逊、特斯拉占比很高"), "XLP": ("1998-12-16", "标普必需消费", ""), "XLU": ("1998-12-16", "标普公用事业", ""), "XLB": ("1998-12-16", "标普原材料", ""), "XLRE": ("2015-10-07", "标普房地产", "2016 年成交很少"), "XLC": ("2018-06-18", "标普通信", "上市晚"),
    "SMH": ("2011-12-20", "半导体 25 只", ""), "SOXX": ("2001-07-10", "半导体", "2021-06 换过指数"), "IGV": ("2001-07-10", "软件", ""), "IBB": ("2001-02-05", "生物科技", "2021-06 换过指数"), "XBI": ("2006-01-31", "生物科技等权", ""),
    "EFA": ("2001-08-14", "欧澳远东", "本地市场休市，盘中价跟着期货走"), "EEM": ("2003-04-07", "新兴市场", "同上"), "VEA": ("2007-07-20", "发达市场除美国", "同上"), "VWO": ("2005-03-04", "新兴市场", "同上"), "EWJ": ("1996-03-12", "日本", "同上"), "FXI": ("2004-10-05", "中国大盘", "同上"), "KWEB": ("2013-07-31", "中国互联网", "同上"),
    "TLT": ("2002-07-22", "20 年以上美债", ""), "IEF": ("2002-07-22", "7–10 年美债", ""), "SHY": ("2002-07-22", "1–3 年美债", "一天波动常小于一个价位"), "HYG": ("2007-04-04", "高收益债", "债券本身不连续成交"), "LQD": ("2002-07-22", "投资级公司债", "同上"), "TIP": ("2003-12-04", "通胀保值债", ""),
    "GLD": ("2004-11-18", "黄金现货", ""), "SLV": ("2006-04-21", "白银现货", ""), "DBC": ("2006-02-03", "一篮子商品期货", "期货展期"), "USO": ("2006-04-10", "原油期货", "2020-04 改过持仓办法，展期损耗大"), "UNG": ("2007-04-18", "天然气期货", "展期损耗极大，多次并股"),
    "VNQ": ("2004-09-23", "房地产", "2018 年换过指数"), "GDX": ("2006-05-16", "金矿股", "2025-09 换过指数"), "IYR": ("2000-06-12", "房地产", ""), "UUP": ("2007-02-20", "美元指数期货", "")}


def one(s):
    days, half, qb = M.cal()
    t = M.table(s)
    a = t["first"]
    live = ~half[a:]
    o, f = t["o"][a:][live], t["f"][a:][live]
    c = pd.DataFrame(t["c"][a:][live])
    traded = ~np.isnan(o)
    v = t["v"][a:][live]
    usd = np.nansum(v * t["c"][a:][live], 1)
    mv = np.nan_to_num(v * t["c"][a:][live])
    ret = np.abs(np.diff(t["c"][a:][live], axis=1) / t["c"][a:][live][:, :-1])
    spike = (ret[:, :-1] > .02) & (np.abs(t["c"][a:][live][:, 2:] / t["c"][a:][live][:, :-2] - 1) < .3 * ret[:, :-1])
    share = traded.mean(1)
    close = pd.read_pickle(M.US / f"rawday_{s}.pkl")["c"].reindex(days[a:])
    off = np.abs(close.to_numpy() / (t["c"][a:, -1] * t["f"][a:]) - 1)
    ac = [(k, x["ex_date"], f"{x['old_rate']}→{x['new_rate']}") for k in ("forward_split", "reverse_split") for x in M.acts()[k] if x["symbol"] == s]
    dv = sum(x["symbol"] == s for x in M.acts()["cash_dividend"])
    i = INFO[s]
    med = np.median(usd)
    ok = med >= 2e7 and np.median(share) >= .8
    return {"代码": s, "类别": M.GROUP[s], "跟踪": i[1], "上市日": i[0], "分钟线起": str(days[a].date()), "分钟线止": str(days[-1].date()), "交易日": len(days) - a, "其中半天市（不做）": int((~live).sum()), "能比较的起点": max(M.CFG["cross_start"], str(days[a + 60].date())) if s != "QQQ" else M.START,
            "日成交额中位（百万美元）": med / 1e6, "日成交额P10（百万）": np.quantile(usd, .1) / 1e6, "每分钟成交额中位（万美元）": np.median(mv) / 1e4, "每分钟成交额P5（万）": np.quantile(mv, .05) / 1e4, "有成交的分钟占比中位": np.median(share), "占比最低的一天": share.min(), "整天没成交的天数": int((share == 0).sum()), "开盘10分钟没成交天数": int((~traded[:, :10].any(1)).sum()), "尾盘15:59没成交天数": int((~traded[:, 389]).sum()), "2017年占比中位": np.median(share[days[a:][live].year == 2017]) if (days[a:][live].year == 2017).any() else np.nan, "2025年占比中位": np.median(share[days[a:][live].year == 2025]),
            "疑似错价分钟（跳2%又跳回）": int(spike.sum()), "官方收盘和分钟收盘差>0.5%天数": int((off > .005).sum()), "拆并股": "；".join(f"{d} {r}" for _, d, r in ac), "分红笔数": dv, "结构提醒": i[2], "结论": "合格" if ok else "流动性不足，只作参考", "2016年以前分钟线": "没有（INSUFFICIENT DATA）"}


if __name__ == "__main__":
    ok = [s for s in M.SYMS if (M.US / f"{s}.pkl").exists() and str(pd.read_pickle(M.US / f"{s}.pkl").index[-1].date()) == "2026-12-22"] if "part" in sys.argv else M.SYMS
    with ThreadPoolExecutor(2) as p:
        t = pd.DataFrame(p.map(one, ok))
    t.to_csv(HERE / "Asset_Data_Quality.csv", index=False, encoding="utf-8-sig")
    print(t[["代码", "分钟线起", "日成交额中位（百万美元）", "有成交的分钟占比中位", "尾盘15:59没成交天数", "疑似错价分钟（跳2%又跳回）", "官方收盘和分钟收盘差>0.5%天数", "结论"]].round(3).to_string())
