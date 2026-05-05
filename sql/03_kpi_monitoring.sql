-- ============================================================
-- KPI Monitoring Queries — Portfolio Health Dashboard
-- Tracks key risk metrics over time for management reporting
-- ============================================================

USE mortgage_risk;

-- ── 1. Portfolio health scorecard ────────────────────────────────────────────
SELECT
    'Portfolio KPI Scorecard'                       AS report_name,
    CURDATE()                                       AS report_date,

    -- Volume
    FORMAT(COUNT(*), 0)                             AS total_accounts,
    CONCAT('AUD ', FORMAT(SUM(ead)/1e9, 2), 'B')   AS total_exposure,

    -- Asset quality
    CONCAT(ROUND(SUM(is_default)/COUNT(*)*100, 2), '%')
                                                    AS npl_rate,
    CONCAT(ROUND(SUM(CASE WHEN arrears_status != 'Current' THEN 1 END)
                 / COUNT(*) * 100, 2), '%')         AS total_arrears_rate,

    -- Risk metrics
    CONCAT(ROUND(AVG(current_lvr), 1), '%')         AS avg_lvr,
    CONCAT(ROUND(AVG(pd_estimate)*100, 3), '%')     AS avg_pd,
    CONCAT(ROUND(AVG(lgd_estimate)*100, 1), '%')    AS avg_lgd,
    CONCAT('AUD ', FORMAT(SUM(expected_loss)/1e6, 1), 'M')
                                                    AS total_expected_loss,

    -- Profitability
    CONCAT(ROUND(AVG(net_interest_margin_pct), 2), '%')
                                                    AS avg_nim
FROM loans;


-- ── 2. Monthly trend — arrears rate by cohort ────────────────────────────────
-- This query would run against portfolio_snapshots after monthly ETL
SELECT
    snapshot_month,
    SUM(total_loans)                                AS portfolio_size,
    ROUND(SUM(total_ead_aud)/1e9, 3)                AS ead_b,
    ROUND(SUM(arrears_30_count)/SUM(total_loans)*100, 2) AS arrears_30_pct,
    ROUND(SUM(arrears_60_count)/SUM(total_loans)*100, 2) AS arrears_60_pct,
    ROUND(SUM(arrears_90_count)/SUM(total_loans)*100, 2) AS arrears_90_pct,
    ROUND(SUM(default_count)/SUM(total_loans)*100, 2)    AS npl_rate_pct,
    ROUND(SUM(total_expected_loss)/SUM(total_ead_aud)*100, 3)
                                                    AS el_rate_pct
FROM portfolio_snapshots
GROUP BY snapshot_month
ORDER BY snapshot_month;


-- ── 3. Early warning indicators ──────────────────────────────────────────────
-- Flag accounts showing early stress signals before they enter formal arrears
SELECT
    state,
    COUNT(*)                                        AS at_risk_loans,
    ROUND(SUM(ead)/1e6, 1)                          AS at_risk_ead_m,
    ROUND(AVG(current_lvr), 1)                      AS avg_lvr,
    ROUND(AVG(credit_score), 0)                     AS avg_credit_score,
    GROUP_CONCAT(DISTINCT employment_type ORDER BY employment_type) AS employment_mix
FROM loans
WHERE
    arrears_status = 'Current'      -- not yet in arrears
    AND (
        debt_service_ratio > 0.38   -- approaching 40% DSR threshold
        OR current_lvr > 85         -- high LVR — limited equity buffer
        OR credit_score < 620       -- deteriorating credit quality
        OR (repayment_type = 'Interest Only' AND months_on_book > 36) -- IO nearing reset
    )
GROUP BY state
ORDER BY at_risk_ead_m DESC;


-- ── 4. Concentration risk — top 10 exposure by postcode proxy (state) ────────
SELECT
    state,
    loan_purpose,
    COUNT(*)                                        AS loans,
    ROUND(SUM(ead)/1e6, 1)                          AS ead_m,
    ROUND(SUM(ead)/SUM(SUM(ead)) OVER() * 100, 1)   AS portfolio_share_pct,
    ROUND(AVG(current_lvr), 1)                      AS avg_lvr,
    ROUND(SUM(expected_loss)/1e6, 2)                AS el_m
FROM loans
GROUP BY state, loan_purpose
ORDER BY ead_m DESC;


-- ── 5. Responsible lending compliance check ─────────────────────────────────
-- NCCP Act: verify loans meet HEM/income verification standards
SELECT
    employment_type,
    COUNT(*)                                        AS loan_count,
    -- APRA: loans at DSR > 35% warrant additional scrutiny
    SUM(CASE WHEN debt_service_ratio > 0.35 THEN 1 ELSE 0 END)
                                                    AS high_dsr_count,
    ROUND(AVG(debt_service_ratio)*100, 1)           AS avg_dsr_pct,
    -- HEM benchmark: annual expenses ≥ max(declared, HEM)
    -- Proxy: flag where income seems inconsistent with property value
    SUM(CASE WHEN gross_annual_income < loan_amount_at_origination * 0.05
             THEN 1 ELSE 0 END)                     AS potential_income_flag,
    ROUND(AVG(credit_score), 0)                     AS avg_credit_score
FROM loans
GROUP BY employment_type
ORDER BY high_dsr_count DESC;
