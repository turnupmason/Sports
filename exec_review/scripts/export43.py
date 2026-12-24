"""第 7 节要的 43 只 ETF（T13–T16）逐日收益、四种成本口径、无风险利率、每天费用，导出成 csv 放进 export/43只ETF逐日.zip。约 40 秒。
收益是扣完成本以后的日收益；费用是当天滑点、规费、融资利息各占前一日净值多少。来源：phase3_review/results/c2_daily.parquet 和 cross_costs.parquet（修正版引擎，已核对可复现）。"""
import zipfile

from base import *  # noqa
from base import HERE, M, OUT, ROOT, rf, save

R = ROOT / "phase3_review/results"
D, C = pd.read_parquet(R / "c2_daily.parquet"), pd.read_parquet(R / "cross_costs.parquet")
X = [s for s in M.SYMS if s != "QQQ"]
VER = {"T13": "六份＋波段", "T14": "A2＋波段", "T15": "六份＋波段＋短债", "T16": "A2＋波段＋短债"}
COST = ("报价＋规费", "只有滑点", "零滑点＋规费", "零滑点＋零规费")

if __name__ == "__main__":
    assert len(X) == 43
    f = HERE / "export/43只ETF逐日.zip"
    rows = []
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        put = lambda n, d: z.writestr(n, d.to_csv(encoding="utf-8", float_format="%.8f"))
        for c in COST:
            d = D[[f"{s}|{t}" + ("" if c == COST[0] else f"|{c}") for t in VER for s in X]].astype(float)
            d.columns = [f"{s}_{t}" for t in VER for s in X]
            put(f"日收益_{c}.csv", d.rename_axis("日期").dropna(how="all"))
            for t in VER:
                e = d[[f"{s}_{t}" for s in X]].sub(rf.reindex(d.index), axis=0)
                rows.append({"成本": c, "版本": t, "说明": VER[t], "中位夏普": (e.mean() / e.std() * 252 ** .5).median(), "亏钱的只数": int(((1 + d[[f"{s}_{t}" for s in X]]).prod() < 1).sum())})
        k = C[[f"{s}|{t}|{a}" for t in VER for s in X for a in ("滑点", "规费", "利息")]].astype(float)
        k.columns = [x.replace("|", "_") for x in k.columns]
        put("每天费用_占前一日净值.csv", k.rename_axis("日期"))
        put("无风险日利率.csv", rf[D.index].rename("前一日3个月国债利率÷252").rename_axis("日期").to_frame())
        z.writestr("说明.txt", "列名＝代码_版本。T13 六份＋波段，T14 A2＋波段，T15、T16 各加短债。每只从自己能公平比较的那天起，之前是空的。\n夏普＝（日收益－无风险日利率）的均值÷样本标准差×√252。全部是历史模型，不是真实成交。\n")
    save(pd.DataFrame(rows), "s7_43只汇总")
    print(pd.DataFrame(rows).round(3).to_string(), f.stat().st_size // 1024, "KB")
