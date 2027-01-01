# Quantitative Portfolio & Equity Risk Screener

A Python quantitative risk-analytics engine that simulates correlated multi-asset price paths via Geometric Brownian Motion (GBM), evaluates asset-level risk-adjusted performance, and compares equal-weight against inverse-volatility portfolio allocations.

## Key Capabilities
- **Correlated Multi-Asset Simulation (`NumPy`):** Generates daily equity and bond price series using Cholesky-decomposed correlation matrices and Geometric Brownian Motion (`src/market_simulator.py`).
- **Risk-Adjusted Return Metrics (`Pandas` & `NumPy`):** Computes Annualized Return, Annualized Volatility, Sharpe Ratio, Sortino Ratio (downside deviation), Maximum Drawdown, Historical 95% Daily Value at Risk (VaR), and CAPM Beta relative to `SPY`.
- **Automated Risk Tiering:** Classifies holdings into `HIGH_RISK`, `MODERATE_RISK`, or `DEFENSIVE` tiers based on annualized volatility and peak-to-trough drawdown thresholds.
- **Portfolio Weighting Comparison:** Contrasts a naive Equal-Weight allocation against a risk-parity style Inverse-Volatility allocation across return, volatility, Sharpe ratio, and drawdown.

## Project Structure
- `data/equity_prices_2026.csv` — Simulated 252-trading-day adjusted close dataset across 7 tickers
- `output/equity_risk_scorecard.csv` — Asset-level risk metrics ranked by Sharpe Ratio
- `output/portfolio_summary.csv` — Equal-Weight vs. Inverse-Volatility portfolio comparison
- `src/market_simulator.py` — Correlated Geometric Brownian Motion price generator
- `src/risk_screener.py` — Core risk calculation, tiering, and portfolio comparison pipeline
- `tests/test_risk_screener.py` — Unit tests validating risk math and edge cases

## Quickstart
1. Install dependencies: `pip install -r requirements.txt`
2. Generate simulated market prices: `python src/market_simulator.py`
3. Run the risk screener: `python src/risk_screener.py`
