import unittest

import numpy as np
import pandas as pd

import factors
import fx


def fake(days=1600, drift=0.0):
    rng, index = np.random.default_rng(0), pd.bdate_range("2000-01-03", periods=days)
    price = pd.DataFrame(np.exp(np.cumsum(rng.normal(drift, 0.006, (days, len(fx.PAIRS))), axis=0)), index, list(fx.PAIRS))
    carry = pd.DataFrame(rng.normal(0, 0.02, len(fx.PAIRS)) + np.zeros((days, 1)), index, list(fx.PAIRS))
    macro = pd.DataFrame({k: np.exp(np.cumsum(rng.normal(0, 0.01, days))) * 20 for k in fx.MACRO}, index)
    return price, carry, pd.concat([macro, carry.add_prefix("长端 ")], axis=1)


class Test(unittest.TestCase):
    def test_no_lookahead(self):
        """打乱未来价格，过去的信号和仓位都不能变。"""
        price, carry, macro = fake()
        cut = 1400
        other, unrest = price.copy(), macro.copy()
        for x in (other, unrest):
            x.iloc[cut:] = x.iloc[cut:].sample(frac=1, random_state=1).to_numpy() * 1.3
        a, b = factors.library(price, carry, macro), factors.library(other, carry, unrest)
        for name, (_, signal, hold) in a.items():
            pd.testing.assert_frame_equal(signal.iloc[:cut], b[name][1].iloc[:cut], obj=name)
            pd.testing.assert_frame_equal(fx.backtest(signal, price, carry, hold)[1].iloc[:cut],
                                          fx.backtest(b[name][1], other, carry, hold)[1].iloc[:cut], obj=name)

    def test_accounting(self):
        """手算一笔：做多 1 倍欧元，涨 1%，过夜 1 天，利差 3.65%。"""
        index = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        price = pd.DataFrame({"EUR": [1.0, 1.01, 1.01]}, index)
        carry = pd.DataFrame({"EUR": [0.0365] * 3}, index)
        x = fx.net(pd.DataFrame({"EUR": [1.0, 0.0, 0.0]}, index), price.pct_change(), carry)
        fee = fx.PAIRS["EUR"][3] / 2e4
        self.assertAlmostEqual(x.iloc[1], 0.01 + 0.0365 / 365 - fx.SWAP_MARKUP / 365 - fee)
        self.assertAlmostEqual(x.iloc[2], -fee)

    def test_perfect_foresight_wins_and_flips(self):
        price, carry, _ = fake()
        future = np.sign(price.shift(-1) - price)
        self.assertGreater(fx.stats(fx.backtest(future, price, carry, costs=0)[0])["夏普"], 10)
        self.assertLess(fx.stats(fx.backtest(-future, price, carry, costs=0)[0])["夏普"], -10)


if __name__ == "__main__":
    unittest.main()
