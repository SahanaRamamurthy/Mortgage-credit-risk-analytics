"""
AI Credit Assessment Memo Generator
Uses Claude to generate structured credit officer memos for flagged loans.
"""

import anthropic
import pandas as pd

client = anthropic.Anthropic()

def generate_credit_memo(loan: pd.Series, shap_df: pd.DataFrame) -> str:
    """Generate a structured credit assessment memo for a single loan."""

    top_risks = shap_df[shap_df["shap_value"] > 0].head(4)
    top_mitigants = shap_df[shap_df["shap_value"] < 0].head(3)

    risk_lines = "\n".join([
        f"  - {r['feature']}: {r['feature_value']:.2f} (risk contribution: +{r['shap_value']:.4f})"
        for _, r in top_risks.iterrows()
    ])
    mitigant_lines = "\n".join([
        f"  - {r['feature']}: {r['feature_value']:.2f} (mitigant contribution: {r['shap_value']:.4f})"
        for _, r in top_mitigants.iterrows()
    ]) if len(top_mitigants) else "  - No significant mitigants identified"

    prompt = f"""You are a senior credit risk analyst at an Australian bank.
Write a concise, professional credit assessment memo for the following mortgage loan.
Use formal banking language. Be specific. Maximum 350 words.

LOAN DETAILS:
- Loan ID: {loan.get('loan_id', 'N/A')}
- State: {loan.get('state', 'N/A')}
- Loan Purpose: {loan.get('loan_purpose', 'N/A')}
- Repayment Type: {loan.get('repayment_type', 'N/A')}
- Product: {loan.get('product_type', 'N/A')}
- Origination Date: {str(loan.get('origination_date', 'N/A'))[:10]}
- Loan Amount: AUD {loan.get('loan_amount_at_origination', 0):,.0f}
- Outstanding Balance: AUD {loan.get('outstanding_balance', 0):,.0f}
- Current LVR: {loan.get('current_lvr', 0):.1f}%
- LVR at Origination: {loan.get('lvr_at_origination', 0):.1f}%
- Debt Service Ratio: {loan.get('debt_service_ratio', 0)*100:.1f}%
- Gross Annual Income: AUD {loan.get('gross_annual_income', 0):,.0f}
- Interest Rate: {loan.get('interest_rate_pct', 0):.2f}%
- Credit Score: {loan.get('credit_score', 0):.0f}
- Employment: {loan.get('employment_type', 'N/A')}
- Arrears Status: {loan.get('arrears_status', 'N/A')}
- Months on Book: {loan.get('months_on_book', 0):.0f}
- LMI Required: {loan.get('lmi_required', False)}

MODEL RISK OUTPUTS:
- PD Estimate: {loan.get('pd_estimate', 0)*100:.3f}%
- LGD Estimate: {loan.get('lgd_estimate', 0)*100:.1f}%
- EAD: AUD {loan.get('ead', 0):,.0f}
- Expected Loss: AUD {loan.get('expected_loss', 0):,.0f}

TOP RISK DRIVERS (SHAP):
{risk_lines}

MITIGATING FACTORS (SHAP):
{mitigant_lines}

Write the memo in this exact structure:
**CREDIT ASSESSMENT MEMO**
**Loan ID:** [ID] | **Date:** [today] | **Analyst:** Credit Risk Team

**1. Executive Summary**
[2-3 sentences: overall risk profile and recommendation]

**2. Key Risk Factors**
[Bullet points referencing the SHAP drivers with context]

**3. Mitigating Factors**
[Bullet points]

**4. Regulatory Considerations**
[APRA/NCCP/Basel III flags if applicable — LVR thresholds, DSR, IO risk]

**5. Recommendation**
[APPROVE / DECLINE / REFER TO CREDIT COMMITTEE — with brief rationale]
"""

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text
