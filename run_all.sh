#!/bin/bash
# ============================================================
# NAB Mortgage Portfolio Risk Analytics — Full Pipeline Runner
# ============================================================

set -e

echo "=================================================="
echo "  NAB Mortgage Portfolio Risk Analytics"
echo "=================================================="

# Install dependencies
echo ""
echo "[1/4] Installing dependencies..."
pip install -r requirements.txt -q

# Generate data
echo ""
echo "[2/4] Generating synthetic mortgage portfolio data..."
python src/data_generation.py

# EDA & Cleaning
echo ""
echo "[3/4] Running EDA & data cleaning..."
python notebooks/01_eda_and_cleaning.py

# Credit risk modelling
echo ""
echo "[4/4a] Running credit risk modelling..."
python notebooks/02_credit_risk_modelling.py

# Portfolio monitoring & Excel
echo ""
echo "[4/4b] Running portfolio monitoring & Excel export..."
python notebooks/03_portfolio_monitoring.py

echo ""
echo "=================================================="
echo "  COMPLETE — outputs saved to:"
echo "    Data:    data/processed/"
echo "    Figures: outputs/figures/"
echo "    Excel:   excel/"
echo "=================================================="
