"""
BigQuery Setup — creates dataset and loads mortgage portfolio data.
Run once: python src/setup_bigquery.py
"""

from google.cloud import bigquery
import pandas as pd

PROJECT_ID = "mortgage-risk-analytics"
DATASET_ID = "mortgage_portfolio"

client = bigquery.Client(project=PROJECT_ID)

# ── Create dataset ────────────────────────────────────────────────────────────
dataset_ref = bigquery.Dataset(f"{PROJECT_ID}.{DATASET_ID}")
dataset_ref.location = "US"
try:
    dataset = client.create_dataset(dataset_ref, exists_ok=True)
    print(f"✓ Dataset ready: {PROJECT_ID}.{DATASET_ID}")
except Exception as e:
    print(f"Dataset error: {e}")

# ── Load loans table ──────────────────────────────────────────────────────────
print("Loading mortgage_portfolio data into BigQuery...")
df = pd.read_csv("data/processed/mortgage_clean.csv", parse_dates=["origination_date"])

table_ref = f"{PROJECT_ID}.{DATASET_ID}.loans"
job_config = bigquery.LoadJobConfig(
    write_disposition="WRITE_TRUNCATE",
    autodetect=True,
)
job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
job.result()
print(f"✓ Loaded {len(df):,} rows → {table_ref}")

# ── Load KPI snapshots (monthly trend) ───────────────────────────────────────
import numpy as np
np.random.seed(42)
months     = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
rate_cycle = list(np.concatenate([np.linspace(5.0, 7.2, 12), np.linspace(7.2, 6.5, 12)]))
rows = []
for i, m in enumerate(months):
    sf = 1 + (rate_cycle[i] - 5.0) / 20
    rows.append({
        "month":            m.date().isoformat(),
        "avg_rate_pct":     round(rate_cycle[i], 3),
        "total_ead_b":      round(12.4 + np.random.normal(0, 0.1), 3),
        "npl_rate_pct":     round(0.018 * sf * 100 + np.random.normal(0, 0.05), 4),
        "arrears_30_pct":   round(0.032 * sf * 100 + np.random.normal(0, 0.08), 4),
        "avg_nim_pct":      round(2.1 - (rate_cycle[i]-5.0)*0.08 + np.random.normal(0, 0.05), 4),
        "expected_loss_m":  round(28 * sf + np.random.normal(0, 1.5), 2),
    })
kpi_df = pd.DataFrame(rows)
kpi_ref = f"{PROJECT_ID}.{DATASET_ID}.kpi_monthly"
job2 = client.load_table_from_dataframe(
    kpi_df, kpi_ref,
    job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE", autodetect=True)
)
job2.result()
print(f"✓ Loaded {len(kpi_df)} monthly KPI rows → {kpi_ref}")

print("\n✓ BigQuery setup complete.")
print(f"  View at: https://console.cloud.google.com/bigquery?project={PROJECT_ID}")
