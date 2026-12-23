"""第二阶段补下载：QQQM、SGOV、BIL 的不复权分钟线，各基金不复权日线、拆股、分红。只读行情接口，存 cache/us（不进仓库）。"""
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

US = Path(__file__).resolve().parents[2] / "cache/us"
D = "https://data.alpaca.markets"


def get(url, tries=6):
    for i in range(tries):
        p = subprocess.run(["curl", "-s", "--max-time", "60", "-K", str(US.parent / "alpaca.curl"), url], capture_output=True, text=True)
        try:
            d = json.loads(p.stdout)
            if "message" not in d:
                return d
        except ValueError:
            pass
        time.sleep(3 * (i + 1))
    raise RuntimeError(url.split("?")[0] + p.stdout[:200])


def bars(sym, tf, start, end, adj="raw", nap=1.0):
    rows, tok = [], None
    while True:
        q = {"timeframe": tf, "start": start, "end": end, "limit": 10000, "adjustment": adj, "feed": "sip"} | ({"page_token": tok} if tok else {})
        d = get(f"{D}/v2/stocks/{sym}/bars?{urlencode(q)}")
        rows += [(b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in d["bars"] or []]
        tok = d.get("next_page_token")
        if not tok:
            break
        time.sleep(nap)
    x = pd.DataFrame(rows, columns=list("tohlcv"))
    x["t"] = pd.to_datetime(x.t).dt.tz_convert("America/New_York")
    return x.set_index("t")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["QQQM", "SGOV", "BIL"]:
        f = US / f"rawmin_{s}.pkl"
        if not f.exists():
            x = bars(s, "1Min", "2016-01-01", "2026-12-22T23:59:00Z")
            m = x.index.hour * 60 + x.index.minute
            x[(m >= 570) & (m < 960)].to_pickle(f)
            print(s, len(x), x.index[0], flush=True)
    for s in ("QQQ", "SPY", "TQQQ", "QQQM", "SGOV", "BIL", "GLD", "TLT", "IEF"):
        f = US / f"rawday_{s}.pkl"
        if not f.exists():
            x = bars(s, "1Day", "2016-01-01", "2026-12-22T23:59:00Z")
            x.index = x.index.normalize().tz_localize(None)
            x.to_pickle(f)
            print(s, "日线", len(x), x.index[0].date(), flush=True)
    acts = {}
    for kind in ("cash_dividend", "forward_split", "reverse_split"):
        tok, rows = None, []
        while True:
            d = get(f"{D}/v1/corporate-actions?{urlencode({'symbols': 'QQQ,SPY,TQQQ,QQQM,SGOV,BIL,GLD,TLT,IEF', 'types': kind, 'start': '2016-01-01', 'end': '2026-12-23', 'limit': 1000} | ({'page_token': tok} if tok else {}))}")
            rows += d["corporate_actions"].get(kind + "s", [])
            tok = d.get("next_page_token")
            if not tok:
                break
        acts[kind] = rows
    (US / "phase2_actions.json").write_text(json.dumps(acts))
    print({k: len(v) for k, v in acts.items()}, [(a["symbol"], a["ex_date"], a["old_rate"], a["new_rate"]) for k in ("forward_split", "reverse_split") for a in acts[k]])
