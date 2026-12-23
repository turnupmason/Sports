"""第三阶段下载：全部 ETF 的分钟线（拆股复权）、不复权日线、拆股分红。只读行情接口，存 cache/us，不进仓库；可中断续跑。
python3 fetch3.py min 0 3   第 0 份（共 3 份）分钟线        python3 fetch3.py day   日线和拆股分红"""
import json
import sys
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategy_research_phase2/scripts"))
from fetch import D, US, bars, get  # noqa

U = json.loads((Path(__file__).resolve().parents[1] / "configs/universe.json").read_text())
SYMS = [s for g in U["groups"].values() for s in g] + [s for g in U["leveraged"].values() for s in g]
FIRST = ["TQQQ", "UPRO", "TNA", "SOXL"]
LAST = "2026-12-22T23:59:00Z"


def minutes(s):
    f = US / f"{s}.pkl"
    if f.exists():
        d = pd.read_pickle(f)
        if str(d.index[-1].date()) >= "2026-12-22":
            return
        x = bars(s, "1Min", str(d.index[-1].date() + pd.Timedelta(days=1)), LAST, "split", .5)
        x = pd.concat([d[list("ohlcv")], x])
    else:
        x = bars(s, "1Min", "2016-01-01", LAST, "split", .5)
    m = x.index.hour * 60 + x.index.minute
    x = x[(m >= 570) & (m < 960)]
    assert x.index.is_unique and x.index.is_monotonic_increasing
    tmp = f.with_suffix(".part")
    x.to_pickle(tmp)
    tmp.rename(f)
    print(s, len(x), x.index[0], x.index[-1], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "min":
        k, n = map(int, sys.argv[2:4])
        for s in SYMS[k::n]:
            minutes(s)
    else:
        for s in SYMS + ["SGOV", "BIL", "QQQM"]:
            f = US / f"rawday_{s}.pkl"
            if not f.exists():
                x = bars(s, "1Day", "2016-01-01", LAST, nap=.5)
                x.index = x.index.normalize().tz_localize(None)
                x.to_pickle(f)
        acts = {}
        for kind in ("cash_dividend", "forward_split", "reverse_split"):
            rows = []
            for i in range(0, len(SYMS) + 3, 15):
                tok = None
                while True:
                    q = {"symbols": ",".join((SYMS + ["SGOV", "BIL", "QQQM"])[i:i + 15]), "types": kind, "start": "2016-01-01", "end": "2026-12-23", "limit": 1000}
                    d = get(f"{D}/v1/corporate-actions?{urlencode(q | ({'page_token': tok} if tok else {}))}")
                    rows += d["corporate_actions"].get(kind + "s", [])
                    tok = d.get("next_page_token")
                    if not tok:
                        break
            acts[kind] = rows
        (US / "phase3_actions.json").write_text(json.dumps(acts))
        print({k: len(v) for k, v in acts.items()}, [(a["symbol"], a["ex_date"], a["old_rate"], a["new_rate"]) for k in ("forward_split", "reverse_split") for a in acts[k]])
