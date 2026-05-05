"""
Notebook 01: Exploratory Data Analysis & Data Cleaning
NAB Mortgage Portfolio Risk Analytics

Run: python notebooks/01_eda_and_cleaning.py
Or open as Jupyter: jupyter notebook (rename to .ipynb)
"""

# %% [markdown]
# # Mortgage Portfolio EDA & Data Cleaning
# **Objective:** Profile the raw mortgage dataset, identify data quality issues,
# apply cleaning rules, and produce a processed dataset ready for modelling.

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_columns", 40)

OUTPUT_DIR = Path("outputs/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Blues_d")
COLORS = {"primary": "#003087", "accent": "#E31837", "neutral": "#6B7280"}  # NAB palette

# %% Load data
print("Loading mortgage portfolio data...")
df = pd.read_csv("data/raw/mortgage_portfolio.csv", parse_dates=["origination_date"])
print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# %% ── DATA QUALITY AUDIT ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("DATA QUALITY AUDIT")
print("="*60)

quality_report = pd.DataFrame({
    "dtype": df.dtypes,
    "non_null": df.notnull().sum(),
    "null_pct": (df.isnull().mean() * 100).round(2),
    "unique": df.nunique(),
    "min": df.select_dtypes(include="number").min(),
    "max": df.select_dtypes(include="number").max(),
}).fillna("")
print(quality_report.to_string())

# %% Business rule validation
print("\n── Business Rule Violations ──")
violations = {
    "LVR > 100%":         (df["lvr_at_origination"] > 100).sum(),
    "DSR > 0.6 (extreme)": (df["debt_service_ratio"] > 0.60).sum(),
    "Credit score OOB":    ((df["credit_score"] < 300) | (df["credit_score"] > 850)).sum(),
    "Negative balance":    (df["outstanding_balance"] < 0).sum(),
    "PD > 1":              (df["pd_estimate"] > 1).sum(),
    "LGD > 1":             (df["lgd_estimate"] > 1).sum(),
}
for rule, count in violations.items():
    flag = "⚠ " if count > 0 else "✓ "
    print(f"  {flag}{rule}: {count}")

# %% ── DATA CLEANING ──────────────────────────────────────────────────────────
print("\n── Applying cleaning rules ──")
df_clean = df.copy()

# Cap extreme DSR (data entry errors)
before = (df_clean["debt_service_ratio"] > 0.60).sum()
df_clean["debt_service_ratio"] = df_clean["debt_service_ratio"].clip(upper=0.60)
print(f"  Capped DSR >60%: {before} records adjusted")

# Floor credit scores
df_clean["credit_score"] = df_clean["credit_score"].clip(lower=300, upper=850)

# Derive credit band
def assign_credit_band(score):
    if score >= 800: return "AAA"
    elif score >= 750: return "AA"
    elif score >= 700: return "A"
    elif score >= 650: return "BBB"
    elif score >= 600: return "BB"
    elif score >= 550: return "B"
    else: return "CCC"

df_clean["credit_band"] = df_clean["credit_score"].apply(assign_credit_band)

# Derive origination year/quarter for vintage analysis
df_clean["orig_year"] = df_clean["origination_date"].dt.year
df_clean["orig_quarter"] = df_clean["origination_date"].dt.to_period("Q").astype(str)
df_clean["orig_month"] = df_clean["origination_date"].dt.to_period("M").astype(str)

# LVR bucket (APRA standard buckets)
df_clean["lvr_bucket"] = pd.cut(
    df_clean["current_lvr"],
    bins=[0, 60, 70, 80, 90, 200],
    labels=["<60%", "60-70%", "70-80%", "80-90%", "90%+"],
    right=True
)

# Impairment flag: 90+ DPD = non-performing
df_clean["is_npl"] = df_clean["arrears_status"] == "90+ DPD"

print(f"\nCleaned dataset: {df_clean.shape[0]:,} rows, {df_clean.shape[1]} columns")
df_clean.to_csv("data/processed/mortgage_clean.csv", index=False)
print("Saved: data/processed/mortgage_clean.csv")

# %% ── VISUALISATIONS ─────────────────────────────────────────────────────────

# ── Fig 1: Portfolio composition ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("NAB Mortgage Portfolio — Composition Overview", fontsize=16, fontweight="bold", color=COLORS["primary"])

# 1a. State distribution
state_ead = df_clean.groupby("state")["ead"].sum().sort_values(ascending=False) / 1e6
axes[0,0].bar(state_ead.index, state_ead.values, color=COLORS["primary"], alpha=0.85)
axes[0,0].set_title("EAD by State (AUD M)")
axes[0,0].set_ylabel("AUD Million")

# 1b. Loan purpose
purpose_counts = df_clean["loan_purpose"].value_counts()
axes[0,1].pie(purpose_counts.values, labels=purpose_counts.index, autopct="%1.1f%%",
              colors=[COLORS["primary"], COLORS["accent"]])
axes[0,1].set_title("Loan Purpose")

# 1c. LVR distribution
axes[0,2].hist(df_clean["current_lvr"], bins=40, color=COLORS["primary"], alpha=0.8, edgecolor="white")
axes[0,2].axvline(80, color=COLORS["accent"], linestyle="--", linewidth=2, label="APRA 80% threshold")
axes[0,2].set_title("Current LVR Distribution")
axes[0,2].set_xlabel("LVR (%)")
axes[0,2].legend()

# 1d. Credit score distribution
axes[1,0].hist(df_clean["credit_score"], bins=40, color="#1D6FA4", alpha=0.85, edgecolor="white")
axes[1,0].set_title("Credit Score Distribution")
axes[1,0].set_xlabel("Credit Score")

# 1e. DSR distribution
axes[1,1].hist(df_clean["debt_service_ratio"] * 100, bins=40, color="#1D6FA4", alpha=0.85, edgecolor="white")
axes[1,1].axvline(35, color=COLORS["accent"], linestyle="--", linewidth=2, label="35% DSR flag")
axes[1,1].axvline(40, color="darkred", linestyle="--", linewidth=2, label="40% DSR threshold")
axes[1,1].set_title("Debt Service Ratio Distribution")
axes[1,1].set_xlabel("DSR (%)")
axes[1,1].legend()

# 1f. Arrears status
arrears_counts = df_clean["arrears_status"].value_counts()
colors_arr = [COLORS["primary"] if s == "Current" else COLORS["accent"] for s in arrears_counts.index]
axes[1,2].barh(arrears_counts.index, arrears_counts.values, color=colors_arr, alpha=0.85)
axes[1,2].set_title("Arrears Status")
axes[1,2].set_xlabel("Number of Loans")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_portfolio_composition.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/01_portfolio_composition.png")

# ── Fig 2: Risk heatmap — State × LVR bucket ─────────────────────────────────
pivot_npl = df_clean.pivot_table(
    values="is_npl", index="state", columns="lvr_bucket",
    aggfunc="mean"
) * 100

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(pivot_npl, annot=True, fmt=".2f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "NPL Rate (%)"})
ax.set_title("NPL Rate (%) by State and LVR Bucket", fontsize=14, fontweight="bold",
             color=COLORS["primary"])
ax.set_xlabel("LVR Bucket")
ax.set_ylabel("State")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_npl_heatmap_state_lvr.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/02_npl_heatmap_state_lvr.png")

# ── Fig 3: Vintage analysis ───────────────────────────────────────────────────
vintage = df_clean.groupby("orig_year").agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    avg_lvr=("lvr_at_origination", "mean"),
    volume_m=("loan_amount_at_origination", lambda x: x.sum() / 1e6)
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Vintage Analysis — Origination Year", fontsize=14, fontweight="bold",
             color=COLORS["primary"])

ax1.bar(vintage["orig_year"], vintage["volume_m"], color=COLORS["primary"], alpha=0.8, label="Volume (AUD M)")
ax1b = ax1.twinx()
ax1b.plot(vintage["orig_year"], vintage["default_rate"] * 100, color=COLORS["accent"],
          marker="o", linewidth=2, label="Default Rate %")
ax1.set_title("Origination Volume & Default Rate by Vintage")
ax1.set_xlabel("Origination Year")
ax1.set_ylabel("AUD Million", color=COLORS["primary"])
ax1b.set_ylabel("Default Rate (%)", color=COLORS["accent"])
ax1.legend(loc="upper left"); ax1b.legend(loc="upper right")

ax2.bar(vintage["orig_year"], vintage["avg_lvr"], color="#1D6FA4", alpha=0.8)
ax2.axhline(80, color=COLORS["accent"], linestyle="--", label="APRA 80% LVR")
ax2.set_title("Average LVR at Origination by Vintage")
ax2.set_xlabel("Origination Year")
ax2.set_ylabel("Average LVR (%)")
ax2.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_vintage_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: outputs/figures/03_vintage_analysis.png")

print("\n✓ EDA complete. Proceed to 02_credit_risk_modelling.py")
