-- ============================================================
-- NAB Mortgage Portfolio Risk Analytics
-- Schema: mortgage_risk database
-- ============================================================

CREATE DATABASE IF NOT EXISTS mortgage_risk;
USE mortgage_risk;

-- ── Core loan fact table ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS loans (
    loan_id                         VARCHAR(15)     PRIMARY KEY,
    origination_date                DATE            NOT NULL,
    state                           CHAR(3)         NOT NULL,
    loan_purpose                    VARCHAR(20)     NOT NULL,   -- Owner Occupied / Investment
    repayment_type                  VARCHAR(25)     NOT NULL,   -- P&I / Interest Only
    product_type                    VARCHAR(10)     NOT NULL,   -- Variable / Fixed / Split
    loan_term_years                 SMALLINT        NOT NULL,
    employment_type                 VARCHAR(25)     NOT NULL,
    dependants                      TINYINT         NOT NULL DEFAULT 0,

    -- Origination financials
    property_value_at_origination   DECIMAL(14,2)   NOT NULL,
    loan_amount_at_origination      DECIMAL(14,2)   NOT NULL,
    lvr_at_origination              DECIMAL(5,2)    NOT NULL,
    lmi_required                    BOOLEAN         NOT NULL DEFAULT FALSE,
    gross_annual_income             DECIMAL(12,2)   NOT NULL,
    interest_rate_pct               DECIMAL(6,3)    NOT NULL,
    monthly_repayment               DECIMAL(10,2)   NOT NULL,
    debt_service_ratio              DECIMAL(6,4)    NOT NULL,
    credit_score                    SMALLINT        NOT NULL,

    -- Current position
    current_property_value          DECIMAL(14,2),
    outstanding_balance             DECIMAL(14,2),
    current_lvr                     DECIMAL(5,2),
    months_on_book                  SMALLINT,

    -- Arrears & default
    arrears_status                  VARCHAR(15)     NOT NULL DEFAULT 'Current',
    is_default                      BOOLEAN         NOT NULL DEFAULT FALSE,

    -- Credit risk parameters (IRB approach)
    pd_estimate                     DECIMAL(8,6),   -- Probability of Default
    lgd_estimate                    DECIMAL(6,4),   -- Loss Given Default
    ead                             DECIMAL(14,2),  -- Exposure at Default
    expected_loss                   DECIMAL(14,2),  -- EL = PD × LGD × EAD

    -- Profitability
    net_interest_margin_pct         DECIMAL(6,3),

    created_at                      TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_state (state),
    INDEX idx_origination (origination_date),
    INDEX idx_arrears (arrears_status),
    INDEX idx_default (is_default),
    INDEX idx_lvr (current_lvr),
    INDEX idx_credit_score (credit_score)
);

-- ── Monthly portfolio snapshot (for time-series monitoring) ──────────────────
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    snapshot_id             INT             AUTO_INCREMENT PRIMARY KEY,
    snapshot_month          DATE            NOT NULL,   -- first of month
    state                   CHAR(3),
    loan_purpose            VARCHAR(20),
    total_loans             INT             NOT NULL,
    total_ead_aud           DECIMAL(18,2)   NOT NULL,
    avg_lvr                 DECIMAL(5,2),
    avg_credit_score        DECIMAL(6,1),
    default_count           INT             NOT NULL DEFAULT 0,
    default_rate_pct        DECIMAL(6,4),
    arrears_30_count        INT             NOT NULL DEFAULT 0,
    arrears_60_count        INT             NOT NULL DEFAULT 0,
    arrears_90_count        INT             NOT NULL DEFAULT 0,
    total_expected_loss     DECIMAL(18,2),
    avg_nim_pct             DECIMAL(6,3),

    UNIQUE KEY uq_snapshot (snapshot_month, state, loan_purpose)
);

-- ── Credit risk bands lookup ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS risk_bands (
    band_id         TINYINT     PRIMARY KEY,
    band_name       VARCHAR(15) NOT NULL,   -- e.g. 'AAA', 'AA', 'A', 'BBB'
    min_credit_score SMALLINT   NOT NULL,
    max_credit_score SMALLINT   NOT NULL,
    apra_rw_pct     DECIMAL(5,2) NOT NULL,  -- APRA risk weight %
    pd_floor        DECIMAL(8,6) NOT NULL,
    pd_ceiling      DECIMAL(8,6) NOT NULL
);

INSERT INTO risk_bands VALUES
    (1, 'AAA',  800, 850, 20.00, 0.0003, 0.0050),
    (2, 'AA',   750, 799, 25.00, 0.0050, 0.0100),
    (3, 'A',    700, 749, 35.00, 0.0100, 0.0200),
    (4, 'BBB',  650, 699, 50.00, 0.0200, 0.0400),
    (5, 'BB',   600, 649, 75.00, 0.0400, 0.0800),
    (6, 'B',    550, 599, 100.00,0.0800, 0.1500),
    (7, 'CCC',  300, 549, 150.00,0.1500, 1.0000);
