import os
import numpy as np
import pandas as pd

def generate_market_data(num_days: int = 252, seed: int = 42) -> pd.DataFrame:
    """
    Simulates 1 trading year (252 days) of correlated daily equity prices
    using Geometric Brownian Motion (GBM) alongside a benchmark index (SPY).
    """
    rng = np.random.default_rng(seed)

    assets = {
        "SPY":  {"S0": 510.0, "mu": 0.10, "sigma": 0.14},  # Market Benchmark
        "NVDA": {"S0": 135.0, "mu": 0.28, "sigma": 0.42},  # High-Beta Growth
        "JPM":  {"S0": 215.0, "mu": 0.14, "sigma": 0.21},  # Large-Cap Financial
        "AAPL": {"S0": 225.0, "mu": 0.15, "sigma": 0.22},  # Mega-Cap Tech
        "XOM":  {"S0": 115.0, "mu": 0.09, "sigma": 0.24},  # Energy / Cyclical
        "PG":   {"S0": 168.0, "mu": 0.08, "sigma": 0.13},  # Defensive Consumer Staple
        "TLT":  {"S0": 92.0,  "mu": 0.04, "sigma": 0.15},  # Long-Duration Treasury ETF
    }

    tickers = list(assets.keys())
    n_assets = len(tickers)
    dt = 1.0 / 252.0

    # Realistic cross-asset correlation matrix (negative bond-equity correlation for TLT)
    corr_matrix = np.array([
        [1.00,  0.72,  0.78,  0.80,  0.55,  0.48, -0.25],  # SPY
        [0.72,  1.00,  0.45,  0.68,  0.30,  0.20, -0.20],  # NVDA
        [0.78,  0.45,  1.00,  0.52,  0.62,  0.40, -0.18],  # JPM
        [0.80,  0.68,  0.52,  1.00,  0.38,  0.45, -0.22],  # AAPL
        [0.55,  0.30,  0.62,  0.38,  1.00,  0.32, -0.10],  # XOM
        [0.48,  0.20,  0.40,  0.45,  0.32,  1.00, -0.05],  # PG
        [-0.25, -0.20, -0.18, -0.22, -0.10, -0.05, 1.00],  # TLT
    ])

    cholesky_L = np.linalg.cholesky(corr_matrix)
    uncorrelated_z = rng.standard_normal((num_days, n_assets))
    correlated_z = uncorrelated_z @ cholesky_L.T

    dates = pd.bdate_range(start="2026-01-02", periods=num_days)
    price_data = {"date": dates}

    for idx, ticker in enumerate(tickers):
        s0 = assets[ticker]["S0"]
        mu = assets[ticker]["mu"]
        sigma = assets[ticker]["sigma"]

        daily_log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * correlated_z[:, idx]
        price_path = s0 * np.exp(np.cumsum(daily_log_returns))
        price_path[0] = s0
        price_data[ticker] = np.round(price_path, 2)

    df = pd.DataFrame(price_data)
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "equity_prices_2026.csv")
    df.to_csv(output_path, index=False)
    print(f"[OK] Generated {len(df)} trading days across {n_assets} tickers -> {output_path}")
    return df

if __name__ == "__main__":
    generate_market_data()
