import os
import numpy as np
import pandas as pd

TRADING_DAYS = 252

def compute_max_drawdown(returns: pd.Series) -> float:
    cumulative = (1.0 + returns).cumprod()
    running_peak = cumulative.cummax()
    drawdown = (cumulative - running_peak) / running_peak
    return float(drawdown.min())

def run_risk_screener(
    csv_path: str = "data/equity_prices_2026.csv",
    risk_free_rate: float = 0.0425,
    benchmark_ticker: str = "SPY",
) -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Price file not found at {csv_path}. Run market_simulator.py first.")

    prices = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")
    returns = prices.pct_change().dropna()

    if benchmark_ticker not in returns.columns:
        raise ValueError(f"Benchmark '{benchmark_ticker}' not found in price columns.")

    bench_returns = returns[benchmark_ticker]
    bench_var = bench_returns.var()

    scorecard_rows = []
    for ticker in returns.columns:
        r = returns[ticker]
        ann_return = float((1.0 + r.mean()) ** TRADING_DAYS - 1.0)
        ann_vol = float(r.std() * np.sqrt(TRADING_DAYS))

        # Sharpe Ratio
        sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

        # Sortino Ratio (downside deviation only)
        downside_returns = r[r < 0]
        downside_vol = float(downside_returns.std() * np.sqrt(TRADING_DAYS)) if len(downside_returns) > 1 else 0.0
        sortino = (ann_return - risk_free_rate) / downside_vol if downside_vol > 0 else 0.0

        # Maximum Drawdown & Historical 95% Daily VaR
        max_dd = compute_max_drawdown(r)
        var_95 = float(np.percentile(r, 5))

        # CAPM Beta relative to benchmark
        beta = float(r.cov(bench_returns) / bench_var) if bench_var > 0 else 1.0

        # Risk Tier Classification
        if ann_vol >= 0.30 or max_dd <= -0.25:
            risk_tier = "HIGH_RISK"
        elif ann_vol >= 0.18:
            risk_tier = "MODERATE_RISK"
        else:
            risk_tier = "DEFENSIVE"

        scorecard_rows.append({
            "ticker": ticker,
            "ann_return_pct": round(ann_return * 100, 2),
            "ann_volatility_pct": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "daily_var_95_pct": round(var_95 * 100, 2),
            "beta_vs_spy": round(beta, 2),
            "risk_tier": risk_tier,
        })

    scorecard_df = pd.DataFrame(scorecard_rows).sort_values(
        by="sharpe_ratio", ascending=False
    ).reset_index(drop=True)

    # Portfolio Construction Comparison: Equal-Weight vs. Inverse-Volatility Weighting (excl. benchmark)
    investable = returns.drop(columns=[benchmark_ticker])
    n_inv = investable.shape[1]

    eq_weights = np.repeat(1.0 / n_inv, n_inv)
    inv_vols = 1.0 / (investable.std() * np.sqrt(TRADING_DAYS))
    iv_weights = (inv_vols / inv_vols.sum()).values

    portfolio_summaries = []
    for label, weights in [("Equal-Weight Portfolio", eq_weights), ("Inverse-Volatility Portfolio", iv_weights)]:
        port_r = investable.dot(weights)
        p_ret = float((1.0 + port_r.mean()) ** TRADING_DAYS - 1.0)
        p_vol = float(port_r.std() * np.sqrt(TRADING_DAYS))
        p_sharpe = (p_ret - risk_free_rate) / p_vol if p_vol > 0 else 0.0
        p_mdd = compute_max_drawdown(port_r)
        p_var = float(np.percentile(port_r, 5))

        portfolio_summaries.append({
            "strategy": label,
            "ann_return_pct": round(p_ret * 100, 2),
            "ann_volatility_pct": round(p_vol * 100, 2),
            "sharpe_ratio": round(p_sharpe, 2),
            "max_drawdown_pct": round(p_mdd * 100, 2),
            "daily_var_95_pct": round(p_var * 100, 2),
        })

    portfolio_df = pd.DataFrame(portfolio_summaries)

    os.makedirs("output", exist_ok=True)
    scorecard_path = os.path.join("output", "equity_risk_scorecard.csv")
    portfolio_path = os.path.join("output", "portfolio_summary.csv")

    scorecard_df.to_csv(scorecard_path, index=False)
    portfolio_df.to_csv(portfolio_path, index=False)

    print("\n=== EQUITY RISK & RETURN SCORECARD (RANKED BY SHARPE RATIO) ===")
    print(scorecard_df.to_string(index=False))
    print("\n=== PORTFOLIO ALLOCATION COMPARISON ===")
    print(portfolio_df.to_string(index=False))
    print(f"\n[OK] Reports exported to '{scorecard_path}' and '{portfolio_path}'")

if __name__ == "__main__":
    run_risk_screener()
