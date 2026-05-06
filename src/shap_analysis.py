"""
SHAP Explainability for PD Model
Explains WHY each loan has its specific probability of default.
Required by APRA CPG 220 model governance standards.
"""

import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

FEATURES = [
    "lvr_at_origination", "current_lvr", "debt_service_ratio",
    "credit_score", "gross_annual_income", "months_on_book",
    "dependants", "interest_rate_pct", "loan_purpose_enc",
    "repayment_io", "product_variable", "state_risk",
]

FEATURE_LABELS = {
    "lvr_at_origination":  "LVR at Origination",
    "current_lvr":         "Current LVR",
    "debt_service_ratio":  "Debt Service Ratio",
    "credit_score":        "Credit Score",
    "gross_annual_income": "Gross Annual Income",
    "months_on_book":      "Months on Book",
    "dependants":          "Dependants",
    "interest_rate_pct":   "Interest Rate",
    "loan_purpose_enc":    "Investment Loan",
    "repayment_io":        "Interest Only",
    "product_variable":    "Variable Rate",
    "state_risk":          "State Risk",
}

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["loan_purpose_enc"] = (d["loan_purpose"] == "Investment").astype(int)
    d["repayment_io"]     = (d["repayment_type"] == "Interest Only").astype(int)
    d["product_variable"] = (d["product_type"] == "Variable").astype(int)
    d["state_risk"]       = d["state"].map({
        "NSW":3,"VIC":3,"QLD":2,"WA":2,"SA":1,"TAS":1,"ACT":2,"NT":1
    })
    return d

def train_model(df: pd.DataFrame):
    d  = prepare_features(df)
    X  = d[FEATURES].fillna(d[FEATURES].median())
    y  = d["is_default"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42)
    model.fit(X_train, y_train)
    return model, X

def get_shap_values(model, X: pd.DataFrame):
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values

def get_loan_shap(shap_values, X: pd.DataFrame, loan_idx: int) -> pd.DataFrame:
    """SHAP breakdown for one specific loan."""
    sv = shap_values[loan_idx]
    return pd.DataFrame({
        "feature":       [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "shap_value":    sv,
        "feature_value": X.iloc[loan_idx].values,
    }).sort_values("shap_value", key=abs, ascending=False)

def get_global_importance(shap_values, X: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP — global feature importance."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.DataFrame({
        "feature":    [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "importance": mean_abs,
    }).sort_values("importance", ascending=False)
