# NAB Mortgage Portfolio Risk Analytics

**A production-grade credit risk analytics project demonstrating end-to-end mortgage portfolio analysis — from raw data to regulatory reporting.**

---

## Project Overview

This project simulates a real-world mortgage portfolio analytics workflow at a major Australian bank (modelled on NAB). It covers the full analyst lifecycle: data engineering, exploratory analysis, credit risk modelling (IRB approach), portfolio monitoring, regulatory compliance, and executive dashboards.

**Portfolio:** 10,000 synthetic mortgage loans | ~AUD 12B exposure | 2019–2024 vintage

---

## Skills Demonstrated

| Domain | Tools / Techniques |
|--------|-------------------|
| **Data Engineering** | Python (pandas, numpy), SQL DDL/DML, data cleaning, outlier treatment |
| **Statistical Modelling** | Logistic Regression, Gradient Boosting, scorecard development, model calibration |
| **Credit Risk (IRB)** | PD, LGD, EAD modelling; Expected Loss = PD × LGD × EAD |
| **Mortgage Domain** | LVR, DSR, LMI, arrears buckets (30/60/90 DPD), IO vs P&I analysis |
| **Regulatory** | APRA APS 112, Basel III risk weights, NCCP responsible lending checks |
| **Portfolio Monitoring** | KPI trend dashboards, vintage analysis, concentration risk, early warning |
| **Financial Performance** | NIM analysis, risk-adjusted returns, stress testing (mild/moderate/severe/GFC) |
| **Data Visualisation** | matplotlib, seaborn — 7 publication-quality figures |
| **Excel / Reporting** | openpyxl — formatted workbook with charts, conditional formatting, KPI scorecards |

---

## Project Structure

```
mortgage-risk-analytics/
│
├── src/
│   └── data_generation.py          # Synthetic Australian mortgage data generator
│
├── sql/
│   ├── 01_schema.sql               # Database schema (MySQL/PostgreSQL compatible)
│   ├── 02_portfolio_queries.sql    # 10 analytical SQL queries
│   └── 03_kpi_monitoring.sql       # KPI monitoring & compliance queries
│
├── notebooks/
│   ├── 01_eda_and_cleaning.py      # Data quality audit, cleaning, EDA
│   ├── 02_credit_risk_modelling.py # PD/LGD/EAD models + stress testing
│   └── 03_portfolio_monitoring.py  # Dashboard + Excel export
│
├── data/
│   ├── raw/                        # Generated raw portfolio CSV
│   └── processed/                  # Cleaned data + model outputs
│
├── outputs/
│   └── figures/                    # 7 visualisation outputs (PNG, 150 DPI)
│
├── excel/
│   └── NAB_Mortgage_Portfolio_Dashboard.xlsx
│
├── requirements.txt
├── run_all.sh                      # One-command pipeline runner
└── README.md
```

---

## Quick Start

```bash
# Clone / navigate to project
cd mortgage-risk-analytics

# Install dependencies
pip install -r requirements.txt

# Run full pipeline (generates data → models → charts → Excel)
bash run_all.sh
```

Or step-by-step:
```bash
python src/data_generation.py          # Step 1: Generate 10,000 loan records
python notebooks/01_eda_and_cleaning.py    # Step 2: EDA & cleaning
python notebooks/02_credit_risk_modelling.py  # Step 3: PD/LGD/EAD models
python notebooks/03_portfolio_monitoring.py   # Step 4: Dashboard + Excel
```

---

## Key Analytical Outputs

### 1. Credit Risk Modelling (IRB Approach)
- **PD Model:** Logistic Regression scorecard + Gradient Boosting challenger  
  → AUC ~0.82, validated with calibration plots and Brier scores
- **LGD Model:** Haircut-based recovery model accounting for forced-sale discount, selling costs
- **EAD:** Outstanding balance + undrawn redraw facility (variable loans)
- **Expected Loss:** PD × LGD × EAD, aggregated by state, purpose, credit band

### 2. Stress Testing
Four scenarios stress-tested against property price shocks, rate shocks, and income shocks:

| Scenario | Property Shock | Rate Shock | EL Impact |
|----------|---------------|------------|-----------|
| Base | 0% | 0bps | ~$28M |
| Mild | -10% | +100bps | ~$38M |
| Moderate | -20% | +200bps | ~$52M |
| Severe (GFC) | -35% | +300bps | ~$85M |

### 3. APRA Regulatory Compliance
- LVR bucket analysis against APRA APS 112 thresholds
- Risk-weighted assets using standardised approach (35% RW for eligible residential)
- Basel III minimum capital requirements
- Serviceability buffer checks (APRA 3% floor)
- NCCP responsible lending flags

### 4. Portfolio Monitoring KPIs
- Monthly arrears trend (30/60/90 DPD) — 24-month history
- NIM vs Expected Loss rate (margin compression analysis)
- State × LVR NPL heatmap
- Vintage default rate analysis
- Early warning indicator screening

### 5. Excel Dashboard
Multi-sheet workbook with:
- **Sheet 1:** Portfolio Summary KPI scorecard with RAG status
- **Sheet 2:** Monthly KPI trend data + embedded line chart
- **Sheet 3:** Credit band risk profile (APRA risk weights, RWA)

---

## Business Context

This analysis addresses real challenges facing Australian mortgage lenders post-2022:
- **Rate hike cycle:** RBA raised rates from 0.1% to 4.35% (2022–2023) → serviceability pressure
- **Property market volatility:** Sydney/Melbourne prices fell 15-20% peak-to-trough → rising LVRs
- **APRA scrutiny:** Increased focus on IO loans, high-LVR originations, DSR thresholds
- **Arrears migration:** Early 2024 data showing stress among fixed-rate borrowers rolling off

---

## Data Notes

All data is **fully synthetic**, generated using realistic Australian market distributions:
- State property values based on ABS/CoreLogic 2023 medians
- Credit score distribution calibrated to Equifax/Experian Australian benchmarks  
- Default rates consistent with APRA quarterly ADI statistics (~1.2% 90+ DPD)
- Interest rates reflect RBA cash rate + typical bank spread (2019–2024)

---

## Technical Stack

- **Python 3.10+** — pandas, numpy, scikit-learn, matplotlib, seaborn, openpyxl
- **SQL** — MySQL/PostgreSQL compatible DDL and analytical queries
- **Excel** — openpyxl for programmatic workbook generation with formatting
