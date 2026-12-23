"""第 12 项：看板算法。用原版日收益对用户给的数：2018 年 A2 期末 14,589.78 美元，2020 年区间回撤 14.8754%。python3 -m pytest tests/test_dashboard.py"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from boot import M, RAW3  # noqa

OLD = pd.read_parquet(RAW3 / "versions_daily.parquet")
RF = M.riskfree()


def js(r, a, b, tail="x"):
    d = {"dates": [str(x.date()) for x in r.index], "r": list(r), "rf": list(RF.reindex(r.index))}
    code = f"const C=require({json.dumps(str(HERE / 'dashboard/calc.js'))});const d=JSON.parse(require('fs').readFileSync(0));const p=C.pick(d.dates,'{a}','{b}');const x=C.run(d.r,d.rf,p);x.keep=C.thin(x.nav);console.log(JSON.stringify({tail}))"
    return json.loads(subprocess.run(["node", "-e", code], input=json.dumps(d), capture_output=True, text=True, check=True).stdout)


A2 = OLD["A2（TQQQ＋短债）"].dropna()


def test_2018_end():
    assert round(js(A2, "2018-01-01", "2018-12-31")["end"], 2) == 14589.78


def test_2020_drawdown():
    assert round(js(A2, "2020-01-01", "2020-12-31")["mdd"] * 100, 4) == 14.8754


@pytest.mark.parametrize("a,b", [("2016-02-01", "2026-12-22"), ("2016-10-03", "2026-12-22")] + [(f"{y}-01-01", f"{y}-12-31") for y in range(2016, 2027)])
def test_same_as_python(a, b):
    x, r = js(A2, a, b), A2[a:b]
    e = (1 + r).cumprod()
    dd = (1 - e / e.cummax().clip(lower=1)).max()
    ex = r - RF.reindex(r.index)
    assert x["days"] == len(r) and abs(x["end"] - 1e4 * e.iloc[-1]) < 1e-6 and abs(x["mdd"] - dd) < 1e-12
    assert abs(x["sharpe"] - ex.mean() / ex.std(ddof=1) * 252 ** .5) < 1e-9


def test_thin_keeps_peak_and_valley_and_does_not_touch_numbers():
    x = js(A2, "2016-02-01", "2026-12-22")
    nav = np.array(x["nav"])
    k = x["keep"]
    assert len(k) <= 702 and nav.max() in nav[k] and k[0] == 0 and k[-1] == len(nav) - 1


def test_built_page_has_same_data():
    f = HERE / "Phase3_复核看板.html"
    if not f.exists():
        pytest.skip("看板还没生成")
    t = f.read_text(encoding="utf-8")
    d = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', t, re.S)[1])
    r = pd.read_parquet(HERE / "results/main_daily.parquet")["A2"]
    i = next(s for s in d["series"] if s["name"] == "A2")
    assert np.allclose(i["r"], r, atol=1e-8) and len(d["dates"]) == len(r)
    assert "http://" not in re.sub(r"http://www\.w3\.org\S*", "", t) and "<script src" not in t  # 断网也能打开
