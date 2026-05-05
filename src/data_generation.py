"""
Synthetic Australian Mortgage Portfolio Data Generator
Generates realistic loan-level data reflecting Australian market conditions (2019–2024).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

N_LOANS = 10_000

# ── Australian states with realistic population weights ──────────────────────
STATES = ["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"]
STATE_WEIGHTS = [0.32, 0.26, 0.20, 0.10, 0.07, 0.02, 0.02, 0.01]

# ── Loan purpose ─────────────────────────────────────────────────────────────
LOAN_PURPOSE = ["Owner Occupied", "Investment"]
PURPOSE_WEIGHTS = [0.65, 0.35]

# ── Repayment type ────────────────────────────────────────────────────────────
REPAYMENT_TYPE = ["Principal & Interest", "Interest Only"]
REPAYMENT_WEIGHTS = [0.72, 0.28]

# ── Product type ─────────────────────────────────────────────────────────────
PRODUCT_TYPE = ["Variable", "Fixed", "Split"]
PRODUCT_WEIGHTS = [0.55, 0.35, 0.10]


def generate_origination_dates(n: int) -> pd.Series:
    start = datetime(2019, 1, 1)
    end = datetime(2024, 6, 30)
    delta_days = (end - start).days
    return pd.to_datetime(
        [start + timedelta(days=random.randint(0, delta_days)) for _ in range(n)]
    )


def generate_property_values(state: np.ndarray) -> np.ndarray:
    """State-specific median property values (AUD, 2023 approximations)."""
    medians = {
        "NSW": 1_050_000, "VIC": 780_000, "QLD": 650_000, "WA": 570_000,
        "SA": 580_000, "TAS": 520_000, "ACT": 820_000, "NT": 450_000,
    }
    values = np.array([np.random.lognormal(
        np.log(medians[s]), 0.35) for s in state])
    return np.clip(values, 150_000, 5_000_000)


def generate_portfolio() -> pd.DataFrame:
    states = np.random.choice(STATES, size=N_LOANS, p=STATE_WEIGHTS)
    purposes = np.random.choice(LOAN_PURPOSE, size=N_LOANS, p=PURPOSE_WEIGHTS)
    repayment = np.random.choice(REPAYMENT_TYPE, size=N_LOANS, p=REPAYMENT_WEIGHTS)
    product = np.random.choice(PRODUCT_TYPE, size=N_LOANS, p=PRODUCT_WEIGHTS)

    property_values = generate_property_values(states)

    # LVR at origination: APRA limits 90% (higher requires LMI)
    lvr_orig = np.random.beta(4, 2, N_LOANS) * 95          # skew toward 60-80%
    lvr_orig = np.clip(lvr_orig, 10, 95)
    loan_amount = property_values * (lvr_orig / 100)

    origination_dates = generate_origination_dates(N_LOANS)
    loan_terms = np.random.choice([25, 30], size=N_LOANS, p=[0.3, 0.7])  # years

    # Borrower income (AUD gross annual)
    income = np.random.lognormal(np.log(110_000), 0.45, N_LOANS)
    income = np.clip(income, 40_000, 800_000)

    # Debt service ratio (total repayments / gross income) — APRA serviceability floor 3%
    interest_rate = np.where(
        product == "Fixed",
        np.random.normal(5.2, 0.6, N_LOANS),
        np.random.normal(6.1, 0.7, N_LOANS)   # variable rates higher post-RBA hikes
    )
    interest_rate = np.clip(interest_rate, 2.5, 10.5)

    # Monthly repayment (P&I)
    monthly_rate = interest_rate / 100 / 12
    n_payments = loan_terms * 12
    monthly_repayment = np.where(
        repayment == "Principal & Interest",
        loan_amount * (monthly_rate * (1 + monthly_rate)**n_payments) /
        ((1 + monthly_rate)**n_payments - 1),
        loan_amount * monthly_rate   # IO: interest only
    )
    dsr = (monthly_repayment * 12) / income

    # Credit score (300–850 scale, Australian-style)
    credit_score = np.random.normal(680, 80, N_LOANS).astype(int)
    credit_score = np.clip(credit_score, 300, 850)

    # Employment type
    employment = np.random.choice(
        ["PAYG Full-Time", "PAYG Part-Time", "Self-Employed", "Contractor", "Retired"],
        size=N_LOANS, p=[0.60, 0.12, 0.16, 0.08, 0.04]
    )

    # Number of dependants
    dependants = np.random.choice([0, 1, 2, 3, 4], size=N_LOANS, p=[0.35, 0.25, 0.25, 0.10, 0.05])

    # LMI required if LVR > 80%
    lmi_required = lvr_orig > 80

    # ── Arrears simulation (DPD buckets) ────────────────────────────────────
    # Default probability increases with: high LVR, high DSR, low credit score, IO loans
    default_score = (
        0.3 * (lvr_orig / 95) +
        0.3 * np.clip(dsr / 0.5, 0, 1) +
        0.2 * (1 - (credit_score - 300) / 550) +
        0.1 * (repayment == "Interest Only").astype(float) +
        0.1 * (employment == "Self-Employed").astype(float)
    )
    default_prob = 1 / (1 + np.exp(-5 * (default_score - 0.55)))  # sigmoid

    arrears_status = np.select(
        [
            np.random.random(N_LOANS) < default_prob * 0.05,   # 90+ DPD
            np.random.random(N_LOANS) < default_prob * 0.10,   # 60-89 DPD
            np.random.random(N_LOANS) < default_prob * 0.18,   # 30-59 DPD
        ],
        ["90+ DPD", "60-89 DPD", "30-59 DPD"],
        default="Current"
    )

    # Default flag
    is_default = arrears_status == "90+ DPD"

    # Current LVR (property values moved since origination)
    # Post-2022 rate hikes: some markets fell 10-20%
    price_change = np.random.normal(0.05, 0.15, N_LOANS)   # avg +5%, std 15%
    current_property_value = property_values * (1 + price_change)
    # Loan balance reduces over time (principal paid)
    months_elapsed = ((pd.Timestamp("2024-12-31") - origination_dates).days / 30)
    months_elapsed = np.clip(months_elapsed, 1, n_payments)
    # Outstanding balance approximation
    outstanding_balance = np.where(
        repayment == "Principal & Interest",
        loan_amount * (
            ((1 + monthly_rate)**n_payments - (1 + monthly_rate)**months_elapsed) /
            ((1 + monthly_rate)**n_payments - 1)
        ),
        loan_amount  # IO: balance unchanged
    )
    current_lvr = (outstanding_balance / current_property_value) * 100
    current_lvr = np.clip(current_lvr, 0, 120)

    # ── Credit risk parameters ───────────────────────────────────────────────
    # PD: modelled probability (logistic)
    pd_estimate = default_prob * 0.08   # scale to realistic 0-8%
    pd_estimate = np.clip(pd_estimate, 0.001, 0.15)

    # LGD: higher when LVR > 80%, recovery costs ~10-15%
    lgd_estimate = np.clip(
        0.10 + 0.40 * np.maximum(0, current_lvr - 80) / 40, 0.05, 0.65
    )

    # EAD: outstanding balance + undrawn redraw (assume 5% extra for variable)
    ead = np.where(
        product == "Variable",
        outstanding_balance * 1.05,
        outstanding_balance
    )

    # Expected Loss
    expected_loss = pd_estimate * lgd_estimate * ead

    # NIM components
    cost_of_funds = 3.5  # RBA cash rate + spread
    net_interest_margin = interest_rate - cost_of_funds - 0.5  # minus ops cost

    # ── Build DataFrame ──────────────────────────────────────────────────────
    df = pd.DataFrame({
        "loan_id": [f"NAB-{str(i).zfill(7)}" for i in range(1, N_LOANS + 1)],
        "origination_date": origination_dates,
        "state": states,
        "loan_purpose": purposes,
        "repayment_type": repayment,
        "product_type": product,
        "loan_term_years": loan_terms,
        "employment_type": employment,
        "dependants": dependants,
        "property_value_at_origination": property_values.round(0),
        "loan_amount_at_origination": loan_amount.round(0),
        "lvr_at_origination": lvr_orig.round(2),
        "lmi_required": lmi_required,
        "gross_annual_income": income.round(0),
        "interest_rate_pct": interest_rate.round(3),
        "monthly_repayment": monthly_repayment.round(2),
        "debt_service_ratio": dsr.round(4),
        "credit_score": credit_score,
        "current_property_value": current_property_value.round(0),
        "outstanding_balance": outstanding_balance.round(0),
        "current_lvr": current_lvr.round(2),
        "months_on_book": months_elapsed.round(0).astype(int),
        "arrears_status": arrears_status,
        "is_default": is_default,
        "pd_estimate": pd_estimate.round(6),
        "lgd_estimate": lgd_estimate.round(4),
        "ead": ead.round(0),
        "expected_loss": expected_loss.round(2),
        "net_interest_margin_pct": net_interest_margin.round(3),
    })

    return df


if __name__ == "__main__":
    print("Generating mortgage portfolio data...")
    df = generate_portfolio()
    output_path = "data/raw/mortgage_portfolio.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} loans to {output_path}")
    print(f"\nPortfolio summary:")
    print(f"  Total EAD:          AUD {df['ead'].sum()/1e9:.2f}B")
    print(f"  Avg LVR (current):  {df['current_lvr'].mean():.1f}%")
    print(f"  Avg credit score:   {df['credit_score'].mean():.0f}")
    print(f"  Default rate:       {df['is_default'].mean()*100:.2f}%")
    print(f"  Total Exp. Loss:    AUD {df['expected_loss'].sum()/1e6:.1f}M")
    print(f"\nArrears breakdown:")
    print(df["arrears_status"].value_counts())
