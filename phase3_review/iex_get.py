"""取 QQQ 的 IEX 分钟线（免费只读）。原文存 cache/us/phase3_review_iex_QQQ.pkl，不进仓库。约 1 分钟，可续跑。"""
import pickle

import pandas as pd

import boot
from boot import M
from quotes_r import ask

FILE = M.US / "phase3_review_iex_QQQ.pkl"
if __name__ == "__main__":
    got = pickle.loads(FILE.read_bytes()) if FILE.exists() else {}
    for q in pd.period_range("2020-07", "2026-12", freq="Q"):
        k = str(q)
        if k in got:
            continue
        rows, tok, end = [], None, min(q.end_time.normalize() + pd.Timedelta(days=1), pd.Timestamp("2026-12-23"))  # 样本截止 2026-12-22
        while True:
            d = ask(f"https://data.alpaca.markets/v2/stocks/bars?symbols=QQQ&timeframe=1Min&feed=iex&adjustment=split&limit=10000&start={q.start_time.date()}T00:00:00Z&end={end.date()}T00:00:00Z" + (f"&page_token={tok}" if tok else ""))
            rows += [(b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in (d["bars"] or {}).get("QQQ", [])]
            tok = d.get("next_page_token")
            if not tok:
                break
        got[k] = rows
        FILE.write_bytes(pickle.dumps(got))
        print(k, len(rows), flush=True)
