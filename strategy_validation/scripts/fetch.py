"""补审计要用的数据：QQQ 的分红记录、不复权官方收盘价。只读行情接口。"""
import json
import subprocess
from pathlib import Path

import pandas as pd

US = Path(__file__).resolve().parents[2] / "cache/us"


def get(url):
    return json.loads(subprocess.run(["curl", "-s", "--max-time", "30", "-K", str(US.parent / "alpaca.curl"), url], capture_output=True, text=True, check=True).stdout)


if __name__ == "__main__":
    rows, tok = [], ""
    while True:
        d = get("https://data.alpaca.markets/v1/corporate-actions?symbols=QQQ&types=cash_dividend&start=2016-01-01&end=2026-12-23&limit=1000" + (f"&page_token={tok}" if tok else ""))
        rows += d["corporate_actions"].get("cash_dividends", [])
        tok = d.get("next_page_token")
        if not tok:
            break
    x = pd.DataFrame(rows)[["ex_date", "rate", "special"]].sort_values("ex_date")
    x.to_csv(US / "div_QQQ.csv", index=False)
    b = get("https://data.alpaca.markets/v2/stocks/QQQ/bars?timeframe=1Day&start=2016-01-01&end=2026-12-22T23:59:00Z&limit=10000&adjustment=raw&feed=sip")["bars"]
    y = pd.DataFrame(b)
    y["t"] = pd.to_datetime(y.t).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    y.set_index("t")[list("ohlcv")].to_csv(US / "raw_QQQ.csv")
    print(len(x), "次分红", x.rate.sum().round(2), x.ex_date.str[:4].value_counts().sort_index().to_dict(), "日线", len(y))
