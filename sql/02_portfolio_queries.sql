-- ============================================================
-- Portfolio Analytics Queries
-- NAB Mortgage Risk Analytics Project
-- ============================================================

USE mortgage_risk;

-- ── 1. Portfolio overview ─────────────────────────────────────────────────────
SELECT
    COUNT(*)                                                AS total_loans,
    ROUND(SUM(ead) / 1e9, 2)                                AS total_ead_billion,
    ROUND(AVG(current_lvr), 1)                              AS avg_current_lvr,
    ROUND(AVG(credit_score), 0)                             AS avg_credit_score,
    ROUND(AVG(debt_service_ratio) * 100, 1)                 AS avg_dsr_pct,
    ROUND(SUM(CASE WHEN is_default THEN 1 END) / COUNT(*) * 100, 2)
                                                            AS default_rate_pct,
    ROUND(SUM(expected_loss) / 1e6, 1)                      AS total_expected_loss_m
FROM loans;


-- ── 2. Arrears waterfall by state ────────────────────────────────────────────
SELECT
    state,
    COUNT(*)                                                AS total_loans,
    SUM(CASE WHEN arrears_status = 'Current'  THEN 1 ELSE 0 END)    AS current_count,
    SUM(CASE WHEN arrears_status = '30-59 DPD' THEN 1 ELSE 0 END)   AS dpd_30_59,
    SUM(CASE WHEN arrears_status = '60-89 DPD' THEN 1 ELSE 0 END)   AS dpd_60_89,
    SUM(CASE WHEN arrears_status = '90+ DPD'  THEN 1 ELSE 0 END)    AS dpd_90_plus,
    ROUND(
        SUM(CASE WHEN arrears_status = '90+ DPD' THEN 1 ELSE 0 END) /
        COUNT(*) * 100, 2
    )                                                               AS npl_rate_pct
FROM loans
GROUP BY state
ORDER BY npl_rate_pct DESC;


-- ── 3. LVR distribution (APRA buckets) ──────────────────────────────────────
-- APRA mandates higher risk weights above 80% LVR
SELECT
    CASE
        WHEN current_lvr < 60              THEN 'Below 60%'
        WHEN current_lvr BETWEEN 60 AND 70 THEN '60-70%'
        WHEN current_lvr BETWEEN 70 AND 80 THEN '70-80%'
        WHEN current_lvr BETWEEN 80 AND 90 THEN '80-90%  (LMI zone)'
        ELSE                                    '90%+ (High risk)'
    END                                         AS lvr_bucket,
    COUNT(*)                                    AS loan_count,
    ROUND(COUNT(*) / SUM(COUNT(*)) OVER() * 100, 1) AS pct_of_portfolio,
    ROUND(AVG(pd_estimate) * 100, 3)            AS avg_pd_pct,
    ROUND(AVG(lgd_estimate) * 100, 1)           AS avg_lgd_pct,
    ROUND(SUM(expected_loss) / 1e6, 2)          AS expected_loss_m
FROM loans
GROUP BY lvr_bucket
ORDER BY MIN(current_lvr);


-- ── 4. Credit risk by risk band (IRB approach) ───────────────────────────────
SELECT
    rb.band_name                                AS credit_band,
    COUNT(l.loan_id)                            AS loan_count,
    ROUND(SUM(l.ead) / 1e6, 1)                  AS ead_million,
    ROUND(AVG(l.pd_estimate) * 100, 3)          AS avg_pd_pct,
    ROUND(AVG(l.lgd_estimate) * 100, 1)         AS avg_lgd_pct,
    ROUND(SUM(l.expected_loss) / SUM(l.ead) * 100, 3)
                                                AS el_rate_pct,
    rb.apra_rw_pct                              AS apra_risk_weight_pct,
    ROUND(SUM(l.ead) * rb.apra_rw_pct / 100 / 1e6, 1)
                                                AS risk_weighted_assets_m
FROM loans l
JOIN risk_bands rb
    ON l.credit_score BETWEEN rb.min_credit_score AND rb.max_credit_score
GROUP BY rb.band_name, rb.apra_rw_pct, rb.band_id
ORDER BY rb.band_id;


-- ── 5. Serviceability stress test ───────────────────────────────────────────
-- APRA serviceability buffer: assess at rate + 3%. Identify loans that breach DSR > 0.40
SELECT
    loan_purpose,
    repayment_type,
    COUNT(*)                                                        AS total_loans,
    ROUND(AVG(debt_service_ratio) * 100, 1)                         AS avg_dsr_pct,
    SUM(CASE WHEN debt_service_ratio > 0.40 THEN 1 ELSE 0 END)      AS breach_dsr_40,
    ROUND(SUM(CASE WHEN debt_service_ratio > 0.40 THEN 1 ELSE 0 END)
          / COUNT(*) * 100, 1)                                       AS breach_rate_pct,
    -- Stress: +200bps rate shock
    SUM(CASE WHEN (debt_service_ratio * (1 + (2.0/interest_rate_pct))) > 0.40
             THEN 1 ELSE 0 END)                                     AS stressed_breach_count
FROM loans
GROUP BY loan_purpose, repayment_type
ORDER BY breach_rate_pct DESC;


-- ── 6. Vintage analysis (origination year × default rate) ────────────────────
SELECT
    YEAR(origination_date)          AS vintage_year,
    QUARTER(origination_date)       AS vintage_quarter,
    COUNT(*)                        AS originations,
    ROUND(AVG(lvr_at_origination), 1) AS avg_orig_lvr,
    ROUND(AVG(credit_score), 0)     AS avg_credit_score,
    SUM(is_default)                 AS defaults,
    ROUND(SUM(is_default) / COUNT(*) * 100, 2) AS default_rate_pct,
    ROUND(SUM(loan_amount_at_origination) / 1e6, 1) AS orig_volume_m
FROM loans
GROUP BY YEAR(origination_date), QUARTER(origination_date)
ORDER BY vintage_year, vintage_quarter;


-- ── 7. Interest Only maturity risk ──────────────────────────────────────────
-- IO loans face repayment shock when IO period ends — key APRA concern
SELECT
    repayment_type,
    product_type,
    COUNT(*)                                    AS loan_count,
    ROUND(SUM(ead) / 1e6, 1)                    AS ead_m,
    ROUND(AVG(current_lvr), 1)                  AS avg_lvr,
    ROUND(AVG(pd_estimate) * 100, 3)            AS avg_pd_pct,
    ROUND(SUM(expected_loss) / 1e6, 2)          AS expected_loss_m,
    ROUND(AVG(net_interest_margin_pct), 2)      AS avg_nim_pct
FROM loans
GROUP BY repayment_type, product_type
ORDER BY repayment_type, product_type;


-- ── 8. Financial performance — NIM vs credit cost ────────────────────────────
SELECT
    state,
    loan_purpose,
    ROUND(SUM(ead) / 1e6, 1)                            AS ead_m,
    ROUND(AVG(net_interest_margin_pct), 3)               AS avg_nim_pct,
    ROUND(SUM(ead * net_interest_margin_pct / 100) / 1e6, 2)
                                                        AS nim_revenue_m,
    ROUND(SUM(expected_loss) / 1e6, 2)                  AS expected_loss_m,
    ROUND(
        (SUM(ead * net_interest_margin_pct / 100) - SUM(expected_loss))
        / SUM(ead) * 100, 3
    )                                                   AS risk_adj_return_pct
FROM loans
GROUP BY state, loan_purpose
ORDER BY risk_adj_return_pct DESC;


-- ── 9. High-risk concentration report ───────────────────────────────────────
-- Loans with multiple risk flags — candidate for enhanced monitoring
SELECT
    loan_id,
    state,
    loan_purpose,
    repayment_type,
    ROUND(current_lvr, 1)           AS lvr,
    ROUND(debt_service_ratio * 100, 1) AS dsr_pct,
    credit_score,
    arrears_status,
    ROUND(pd_estimate * 100, 2)     AS pd_pct,
    ROUND(expected_loss, 0)         AS expected_loss_aud,
    -- Risk flag count
    (
        (current_lvr > 80)::INT +
        (debt_service_ratio > 0.35)::INT +
        (credit_score < 600)::INT +
        (repayment_type = 'Interest Only')::INT +
        (arrears_status != 'Current')::INT
    )                               AS risk_flag_count
FROM loans
HAVING risk_flag_count >= 3
ORDER BY risk_flag_count DESC, expected_loss_aud DESC
LIMIT 100;


-- ── 10. Regulatory capital summary (Basel III / APRA APS 112) ────────────────
SELECT
    'Total Portfolio'               AS segment,
    COUNT(*)                        AS loans,
    ROUND(SUM(ead) / 1e9, 3)        AS ead_billion,
    ROUND(SUM(expected_loss) / 1e6, 1) AS expected_loss_m,
    -- Standardised risk weight: 35% for eligible residential (APRA APS 112.47)
    ROUND(SUM(ead) * 0.35 / 1e9, 3) AS rwa_standardised_billion,
    -- Minimum capital requirement: 8% of RWA (Basel III)
    ROUND(SUM(ead) * 0.35 * 0.08 / 1e6, 1) AS min_capital_req_m,
    -- Plus capital conservation buffer: 2.5%
    ROUND(SUM(ead) * 0.35 * (0.08 + 0.025) / 1e6, 1) AS total_capital_buffer_m
FROM loans;
