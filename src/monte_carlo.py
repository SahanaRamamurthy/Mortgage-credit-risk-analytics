"""
Monte Carlo Portfolio Loss Simulation
Calculates VaR and CVaR under 10,000 correlated default scenarios.
Basel III Pillar 2 / APRA ICAAP framework.
"""

import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)
N_SIMULATIONS = 10_000

FEATURES = [
    "lvr_at_origination", "current_lvr", "debt_service_ratio",
    "credit_score", "gross_annual_income", "months_on_book",
    "dependants", "interest_rate_pct",
]

def run_monte_carlo(df: pd.DataFrame) -> dict:
    """
    Simulate portfolio losses under correlated default scenarios.
    Uses a single-factor Gaussian copula (industry standard for credit portfolios).
    Returns VaR at 95%, 99%, 99.9% and CVaR (Expected Shortfall).
    """
    n_loans = len(df)
    pd_arr  = df["pd_estimate"].values.clip(0.001, 0.999)
    lgd_arr = df["lgd_estimate"].values.clip(0.01, 0.99)
    ead_arr = df["ead"].values

    # Asset correlation ρ — Basel II formula for retail mortgages
    # ρ = 0.15 × (1 - e^(-35×PD)) / (1 - e^(-35)) + 0.03 × (1 - above)
    rho = (0.15 * (1 - np.exp(-35 * pd_arr)) / (1 - np.exp(-35)) +
           0.03 * (1 - (1 - np.exp(-35 * pd_arr)) / (1 - np.exp(-35))))
    rho = np.clip(rho, 0.03, 0.24)

    # Default thresholds from PD via inverse normal
    thresholds = stats.norm.ppf(pd_arr)

    # Simulate: Z = systematic factor, ε = idiosyncratic
    # Asset return = √ρ × Z + √(1-ρ) × ε
    # Default if asset return < threshold
    portfolio_losses = np.zeros(N_SIMULATIONS)

    for sim in range(N_SIMULATIONS):
        Z        = np.random.normal(0, 1)                    # systematic shock
        epsilon  = np.random.normal(0, 1, n_loans)           # idiosyncratic
        asset_rt = np.sqrt(rho) * Z + np.sqrt(1 - rho) * epsilon
        defaults = asset_rt < thresholds
        loss     = np.sum(defaults * lgd_arr * ead_arr)
        portfolio_losses[sim] = loss

    total_ead = ead_arr.sum()

    results = {
        "losses":          portfolio_losses,
        "mean_loss":       portfolio_losses.mean(),
        "std_loss":        portfolio_losses.std(),
        "var_95":          np.percentile(portfolio_losses, 95),
        "var_99":          np.percentile(portfolio_losses, 99),
        "var_999":         np.percentile(portfolio_losses, 99.9),
        "cvar_95":         portfolio_losses[portfolio_losses >= np.percentile(portfolio_losses, 95)].mean(),
        "cvar_99":         portfolio_losses[portfolio_losses >= np.percentile(portfolio_losses, 99)].mean(),
        "cvar_999":        portfolio_losses[portfolio_losses >= np.percentile(portfolio_losses, 99.9)].mean(),
        "total_ead":       total_ead,
        "el":              (pd_arr * lgd_arr * ead_arr).sum(),
        "unexpected_loss": np.percentile(portfolio_losses, 99.9) - (pd_arr * lgd_arr * ead_arr).sum(),
        "capital_req":     np.percentile(portfolio_losses, 99.9) * 0.08,  # 8% of UL
    }
    return results
