import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("src"))
from market_simulator import generate_market_data
from risk_screener import compute_max_drawdown, run_risk_screener


class TestRiskScreener(unittest.TestCase):
    def tearDown(self):
        generate_market_data(num_days=252, seed=42)
        run_risk_screener()

    def test_max_drawdown_exact_math(self):
        # +10%, -20%, +5% -> peak 1.10, trough 0.88 -> drawdown = (0.88 - 1.10) / 1.10 = -0.20
        sample_returns = pd.Series([0.10, -0.20, 0.05])
        mdd = compute_max_drawdown(sample_returns)
        self.assertAlmostEqual(mdd, -0.20, places=6)

    def test_screener_output_and_beta_invariant(self):
        generate_market_data(num_days=252, seed=99)
        run_risk_screener()

        scorecard = pd.read_csv(os.path.join("output", "equity_risk_scorecard.csv"))
        portfolio = pd.read_csv(os.path.join("output", "portfolio_summary.csv"))

        # Benchmark SPY must always have Beta == 1.00 relative to itself
        spy_beta = scorecard.loc[scorecard["ticker"] == "SPY", "beta_vs_spy"].iloc[0]
        self.assertEqual(spy_beta, 1.00)

        # Inverse-volatility portfolio must have lower or equal volatility vs. equal-weight
        eq_vol = portfolio.loc[portfolio["strategy"] == "Equal-Weight Portfolio", "ann_volatility_pct"].iloc[0]
        iv_vol = portfolio.loc[portfolio["strategy"] == "Inverse-Volatility Portfolio", "ann_volatility_pct"].iloc[0]
        self.assertLessEqual(iv_vol, eq_vol)


if __name__ == "__main__":
    unittest.main()
