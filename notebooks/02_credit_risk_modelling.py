"""
Notebook 02: Credit Risk Modelling — PD, LGD, EAD
NAB Mortgage Portfolio Risk Analytics

Models:
  - PD:  Logistic Regression scorecard (IRB approach)
  - LGD: Beta regression / OLS on historical recoveries
  - EAD: Exposure estimation for variable-rate products
  - Expected Loss aggregation and stress testing
"""

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                              confusion_matrix, brier_score_loss)
from sklearn.calibration import calibration_curve
import warnings; warnings.filterwarnings("ignore")

pd.set_option("display.float_format", "{:,.4f}".format)
OUTPUT_DIR = Path("outputs/figures")
COLORS = {"primary": "#003087", "accent": "#E31837"}
sns.set_theme(style="whitegrid")

# %% Load cleaned data
df = pd.read_csv("data/processed/mortgage_clean.csv", parse_dates=["origination_date"])
print(f"Loaded {len(df):,} loans | Default rate: {df['is_default'].mean()*100:.2f}%")

# %% ── FEATURE ENGINEERING ────────────────────────────────────────────────────

# Encode categoricals
df["loan_purpose_enc"]   = (df["loan_purpose"] == "Investment").astype(int)
df["repayment_io"]       = (df["repayment_type"] == "Interest Only").astype(int)
df["product_variable"]   = (df["product_type"] == "Variable").astype(int)
df["state_risk"]         = df["state"].map({
    "NSW": 3, "VIC": 3, "QLD": 2, "WA": 2, "SA": 1, "TAS": 1, "ACT": 2, "NT": 1
})  # ordinal risk proxy

FEATURES = [
    "lvr_at_origination",    # origination LVR
    "current_lvr",           # current LVR (key predictor)
    "debt_service_ratio",    # affordability
    "credit_score",          # creditworthiness
    "gross_annual_income",   # capacity
    "months_on_book",        # seasoning
    "dependants",            # household obligations
    "interest_rate_pct",     # rate exposure
    "loan_purpose_enc",
    "repayment_io",
    "product_variable",
    "state_risk",
]

TARGET = "is_default"

df_model = df[FEATURES + [TARGET]].dropna()
X = df_model[FEATURES]
y = df_model[TARGET]

print(f"\nModelling dataset: {len(X):,} loans | Defaults: {y.sum():,} ({y.mean()*100:.2f}%)")

# %% ── TRAIN / TEST SPLIT ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# %% ── MODEL 1: Logistic Regression Scorecard (IRB PD) ──────────────────────
print("\n── Logistic Regression Scorecard ──")
lr = LogisticRegression(C=0.5, max_iter=500, random_state=42)
lr.fit(X_train_sc, y_train)

lr_proba = lr.predict_proba(X_test_sc)[:, 1]
lr_auc   = roc_auc_score(y_test, lr_proba)
lr_brier = brier_score_loss(y_test, lr_proba)

print(f"  AUC:   {lr_auc:.4f}")
print(f"  Brier: {lr_brier:.4f}")

# Coefficients → scorecard
scorecard = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": lr.coef_[0],
    "Odds_Ratio": np.exp(lr.coef_[0])
}).sort_values("Coefficient", key=abs, ascending=False)
print("\nTop predictors (by |coefficient|):")
print(scorecard.head(8).to_string(index=False))

# %% ── MODEL 2: Gradient Boosting (challenger model) ────────────────────────
print("\n── Gradient Boosting (Challenger) ──")
gbc = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.8, random_state=42
)
gbc.fit(X_train, y_train)
gbc_proba = gbc.predict_proba(X_test)[:, 1]
gbc_auc   = roc_auc_score(y_test, gbc_proba)
gbc_brier = brier_score_loss(y_test, gbc_proba)
print(f"  AUC:   {gbc_auc:.4f}")
print(f"  Brier: {gbc_brier:.4f}")

# %% ── MODEL COMPARISON PLOT ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("PD Model Performance Comparison", fontsize=14, fontweight="bold",
             color=COLORS["primary"])

# ROC curves
for model_proba, label, color in [
    (lr_proba, f"Logistic Regression (AUC={lr_auc:.3f})", COLORS["primary"]),
    (gbc_proba, f"Gradient Boosting (AUC={gbc_auc:.3f})", COLORS["accent"]),
]:
    fpr, tpr, _ = roc_curve(y_test, model_proba)
    axes[0].plot(fpr, tpr, label=label, linewidth=2)
axes[0].plot([0,1],[0,1],"--", color="gray", label="Random")
axes[0].set_title("ROC Curve"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
axes[0].legend(fontsize=9)

# Feature importance (GBC)
feat_imp = pd.Series(gbc.feature_importances_, index=FEATURES).sort_values(ascending=True)
feat_imp.plot(kind="barh", ax=axes[1], color=COLORS["primary"], alpha=0.8)
axes[1].set_title("Feature Importance (GBC)")
axes[1].set_xlabel("Importance")

# Calibration plot
for model_proba, label, color in [
    (lr_proba, "Logistic Regression", COLORS["primary"]),
    (gbc_proba, "Gradient Boosting", COLORS["accent"]),
]:
    prob_true, prob_pred = calibration_curve(y_test, model_proba, n_bins=10)
    axes[2].plot(prob_pred, prob_true, "o-", label=label, color=color)
axes[2].plot([0,1],[0,1],"--", color="gray", label="Perfect calibration")
axes[2].set_title("Calibration Plot"); axes[2].set_xlabel("Predicted Prob"); axes[2].set_ylabel("Actual Prob")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_pd_model_performance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/04_pd_model_performance.png")

# %% ── APPLY PD TO FULL PORTFOLIO ────────────────────────────────────────────
X_full = df[FEATURES].fillna(df[FEATURES].median())
X_full_sc = scaler.transform(X_full)
df["pd_modelled"] = gbc.predict_proba(X_full)[:, 1]

# %% ── LGD MODEL ─────────────────────────────────────────────────────────────
# LGD = f(current LVR, property market, loan purpose)
# In practice: recovery = property sale proceeds - selling costs - legal fees
# LGD = 1 - Recovery Rate
print("\n── LGD Model ──")

# Simulate LGD for defaulted loans using haircut approach
defaulted = df[df["is_default"]].copy()
# Forced-sale haircut: 10-20% below market value
haircut = np.random.uniform(0.10, 0.22, len(defaulted))
recovery_value = defaulted["current_property_value"] * (1 - haircut)
selling_costs  = defaulted["outstanding_balance"] * 0.03  # legal/agent fees
net_recovery   = np.maximum(recovery_value - selling_costs, 0)
lgd_realised   = 1 - np.minimum(net_recovery / defaulted["outstanding_balance"], 1)

defaulted["lgd_realised"] = lgd_realised.values
print(f"  Defaulted loans: {len(defaulted):,}")
print(f"  Avg realised LGD: {lgd_realised.mean()*100:.1f}%")
print(f"  LGD range: {lgd_realised.min()*100:.1f}% – {lgd_realised.max()*100:.1f}%")

# %% ── EXPECTED LOSS AGGREGATION ──────────────────────────────────────────────
df["el_modelled"] = df["pd_modelled"] * df["lgd_estimate"] * df["ead"]

el_summary = df.groupby(["state", "loan_purpose"]).agg(
    loans=("loan_id", "count"),
    ead_m=("ead", lambda x: x.sum()/1e6),
    avg_pd_pct=("pd_modelled", lambda x: x.mean()*100),
    avg_lgd_pct=("lgd_estimate", lambda x: x.mean()*100),
    el_m=("el_modelled", lambda x: x.sum()/1e6),
    el_rate_pct=("el_modelled", lambda x: x.sum() / df.loc[x.index, "ead"].sum() * 100)
).round(3)
print("\nExpected Loss Summary by State/Purpose:")
print(el_summary.to_string())

# %% ── STRESS TESTING ─────────────────────────────────────────────────────────
print("\n── Stress Test Scenarios ──")

scenarios = {
    "Base":          {"property_shock": 0.00, "rate_shock": 0.00, "income_shock": 0.00},
    "Mild Stress":   {"property_shock": 0.10, "rate_shock": 0.01, "income_shock": 0.05},
    "Moderate":      {"property_shock": 0.20, "rate_shock": 0.02, "income_shock": 0.10},
    "Severe (GFC)":  {"property_shock": 0.35, "rate_shock": 0.03, "income_shock": 0.20},
}

results = []
for scenario, shocks in scenarios.items():
    df_stress = df.copy()
    df_stress["current_property_value"] *= (1 - shocks["property_shock"])
    df_stress["current_lvr"] = (df_stress["outstanding_balance"] /
                                df_stress["current_property_value"] * 100).clip(0, 150)
    df_stress["interest_rate_pct"] += shocks["rate_shock"] * 100
    df_stress["gross_annual_income"] *= (1 - shocks["income_shock"])
    df_stress["debt_service_ratio"] *= (1 + shocks["income_shock"])

    X_stress = df_stress[FEATURES].fillna(0)
    pd_stress = gbc.predict_proba(X_stress)[:, 1]
    lgd_stress = np.clip(
        0.10 + 0.40 * np.maximum(0, df_stress["current_lvr"] - 80) / 40, 0.05, 0.75
    )
    el_stress = (pd_stress * lgd_stress * df_stress["ead"]).sum() / 1e6

    results.append({
        "Scenario": scenario,
        "Avg PD (%)": pd_stress.mean() * 100,
        "Avg LGD (%)": lgd_stress.mean() * 100,
        "Total EL (AUD M)": el_stress,
        "EL Rate (bps)": el_stress / (df["ead"].sum() / 1e6) * 10000,
    })

stress_df = pd.DataFrame(results)
print(stress_df.to_string(index=False))

# ── Stress test chart ─────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Stress Test Results — Expected Loss Impact", fontsize=14,
             fontweight="bold", color=COLORS["primary"])

bar_colors = [COLORS["primary"], "#1D6FA4", "#E5A000", COLORS["accent"]]
ax1.bar(stress_df["Scenario"], stress_df["Total EL (AUD M)"],
        color=bar_colors, alpha=0.85, edgecolor="white")
ax1.set_title("Total Expected Loss by Scenario")
ax1.set_ylabel("AUD Million")
ax1.tick_params(axis="x", rotation=20)
for i, v in enumerate(stress_df["Total EL (AUD M)"]):
    ax1.text(i, v + 1, f"${v:.0f}M", ha="center", fontsize=9, fontweight="bold")

ax2.bar(stress_df["Scenario"], stress_df["EL Rate (bps)"],
        color=bar_colors, alpha=0.85, edgecolor="white")
ax2.set_title("Expected Loss Rate (basis points)")
ax2.set_ylabel("EL Rate (bps)")
ax2.tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_stress_test_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/05_stress_test_results.png")

# Save modelled outputs
df[["loan_id", "pd_modelled", "el_modelled"]].to_csv(
    "data/processed/model_outputs.csv", index=False
)
print("\n✓ Credit risk modelling complete. Proceed to 03_portfolio_monitoring.py")
