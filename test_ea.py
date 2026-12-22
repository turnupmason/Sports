"""把 EA 源码用 g++ 编进假的 MT5，核对算出的仓位和 ea.py 一致。需要 g++ 和 FRED 数据。"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import ea
import fx

HERE = Path(__file__).parent


def main():
    price, carry = ea.panel()
    is_fx = np.array([c in carry for c in price])
    lend = carry.reindex(price.index).reindex(columns=price.columns).fillna(0)
    code = (HERE / "MultiStrategy.mq5").read_text().replace("#include <Trade/Trade.mqh>", "").replace("const double &w[]", "const double* w")
    symbol = {c: f"USD{c}" if fx.PAIRS.get(c, [0, 0])[1] else f"{c}USD" for c in price} | {"纳指": "US100", "日经": "JP225"}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "ea_under_test.h").write_text(code)
        subprocess.run(["g++", "-std=c++17", "-w", "-I", str(d), str(HERE / "test_ea.cpp"), "-o", str(d / "ea")], check=True)
        for end in (3000, 5000, len(price)):
            close = price.to_numpy()[end - ea.BARS:end]
            want = ea.targets(close, lend.to_numpy()[end - 1], is_fx)
            lines = []
            for i, c in enumerate(price):
                flip = is_fx[i] and fx.PAIRS[c][1]
                want[i] *= -1 if flip else 1
                base, quote = ("USD", c) if flip else (c, "USD") if is_fx[i] else ("USD", "USD")
                shown = 1 / close[:, i] if flip else close[:, i]
                lines.append(" ".join([symbol[c], base, quote, repr(float(lend.iloc[end - 1, i] * (-1 if flip else 1))), str(len(shown)), *map(repr, map(float, shown))]))
            (d / "market.txt").write_text("\n".join(lines))
            out = subprocess.run([str(d / "ea"), str(d / "market.txt")], capture_output=True, text=True).stdout.split("\n")
            assert out[-2] == "ok", out
            got = {x.split()[0]: list(map(float, x.split()[1:])) for x in out[:-2]}
            for i, c in enumerate(price):
                assert abs(got[symbol[c]][0] - want[i]) < 1e-6, (c, got[symbol[c]], want[i])
            print(price.index[end - 1].date(), "EA 和 Python 仓位一致，最大差", f"{max(abs(got[symbol[c]][0] - want[i]) for i, c in enumerate(price)):.1e}")
    print("换仓、反手、止损、回撤停机检查通过")


if __name__ == "__main__":
    main()
