"""取数（只读行情）。python3 get4.py etf | div | all"""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT, KEYS, DATA = ROOT / "cache/us/p4", ROOT / "cache/alpaca.curl", "https://data.alpaca.markets"
ETF = """SPY IVV QQQ IWM EFA EEM EWJ EWG EWU EWZ EWY EWT EWA EWC EWH EWW EWP EWI EWQ EWL EZA INDA FXI VGK VWO
TLT IEF SHY IEI TLH GOVT EDV ZROZ TMF TBT TMV TYD UBT PST BIL SGOV LQD HYG JNK EMB MUB HYD TIP AGG BND VCIT VCLT VNQ IYR
GLD SLV IAU PPLT PALL CPER USO USL BNO UNG UNL UGA DBA DBC DBB DBE DBO CORN WEAT SOYB CANE URA GSG PDBC BOIL KOLD UCO SCO
FXE FXY FXB FXA FXC FXF UUP UDN CEW DBV
DBMF KMLM CTA WTMF FMF MNA ARB BTAL USMV SPLV MTUM VLUE QUAL SPHB IWD IWF IVE IVW RSP""".split()


def get(path, **q):
    for k in range(6):
        p = subprocess.run(["curl", "-sS", "-m", "60", "-w", "\n%{http_code}", "-K", str(KEYS), f"{DATA}{path}?{urlencode(q)}"], capture_output=True, text=True)
        body, _, code = p.stdout.rpartition("\n")
        if code == "200":
            return json.loads(body)
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{path} {code} {body[:200]}")


def pages(path, key, **q):
    tok = None
    while True:
        d = get(path, **q | ({"page_token": tok} if tok else {}))
        yield d[key] or {}
        tok = d.get("next_page_token")
        if not tok:
            return


def bars(symbols, start, end, frame="1Day", adj="all"):
    rows = []
    for i in range(0, len(symbols), 40):
        for p in pages("/v2/stocks/bars", "bars", symbols=",".join(symbols[i:i + 40]), timeframe=frame, start=start, end=end, adjustment=adj, feed="sip", limit=10000):
            rows += [(s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for s, x in p.items() for b in x]
    t = pd.DataFrame(rows, columns=["s", "t", *"ohlcv"])
    t["t"] = pd.to_datetime(t.t).dt.tz_convert("America/New_York")
    return t


def dividends():
    """全部个股的现金分红，按年取。"""
    rows = []
    for y in range(2016, 2027):
        for q in ("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-22" if y == 2026 else "12-31"):
            for p in pages("/v1/corporate-actions", "corporate_actions", types="cash_dividend", start=f"{y}-{q[0]}", end=f"{y}-{q[1]}", limit=1000):
                rows += [(x["symbol"], x["ex_date"], x["rate"], x.get("special", False), x.get("process_date"), x.get("record_date"), x.get("payable_date")) for x in p.get("cash_dividends", [])]
        print(y, len(rows), flush=True)
    pd.DataFrame(rows, columns=["s", "ex", "rate", "special", "process", "record", "pay"]).to_parquet(OUT / "div.parquet")


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("etf", "all"):
        for adj in ("all", "raw"):
            t = bars(ETF, "2016-01-01", "2026-12-22T23:59:00Z", adj=adj)
            t.to_parquet(OUT / f"etf_{adj}.parquet")
            print(adj, len(t), t.s.nunique(), [s for s in ETF if s not in set(t.s)], flush=True)
    if what in ("div", "all"):
        dividends()
