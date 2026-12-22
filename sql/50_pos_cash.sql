-- Applicant-level POS/cash loan delinquency and contract completion features.
-- Grain: 1 row per SK_ID_CURR present in pos_cash_balance.

CREATE OR REPLACE TEMP TABLE feat_pos_cash AS
WITH pos_windowed AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        MONTHS_BALANCE,
        NAME_CONTRACT_STATUS,
        COALESCE(SK_DPD, 0) AS sk_dpd_clean,
        COALESCE(SK_DPD_DEF, 0) AS sk_dpd_def_clean,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_PREV
            ORDER BY MONTHS_BALANCE DESC
        ) AS contract_latest_rn
    FROM pos_cash_balance
),
pos_contract_status AS (
    SELECT
        SK_ID_CURR,
        COUNT(DISTINCT SK_ID_PREV) AS pos_loan_count,
        SUM(
            CASE
                WHEN contract_latest_rn = 1 AND NAME_CONTRACT_STATUS = 'Completed' THEN 1
                ELSE 0
            END
        ) AS pos_completed_count,
        SUM(
            CASE
                WHEN contract_latest_rn = 1 AND NAME_CONTRACT_STATUS = 'Active' THEN 1
                ELSE 0
            END
        ) AS pos_active_count
    FROM pos_windowed
    GROUP BY SK_ID_CURR
),
pos_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*) AS pos_month_count,
        SUM(CASE WHEN sk_dpd_clean > 0 THEN 1 ELSE 0 END) AS pos_dpd_months,
        AVG(CASE WHEN sk_dpd_clean > 0 THEN 1.0 ELSE 0.0 END) AS pos_dpd_month_share,
        SUM(CASE WHEN sk_dpd_def_clean > 0 THEN 1 ELSE 0 END) AS pos_dpd_def_months,
        MAX(sk_dpd_clean) AS pos_max_dpd,
        AVG(sk_dpd_clean * 1.0) AS pos_mean_dpd,
        SUM(
            CASE WHEN MONTHS_BALANCE >= -12 AND sk_dpd_clean > 0 THEN 1 ELSE 0 END
        ) AS pos_recent12_dpd_months,
        AVG(
            CASE
                WHEN MONTHS_BALANCE >= -12 THEN
                    CASE WHEN sk_dpd_clean > 0 THEN 1.0 ELSE 0.0 END
            END
        ) AS pos_recent12_dpd_share
    FROM pos_windowed
    GROUP BY SK_ID_CURR
)
SELECT
    a.SK_ID_CURR,
    a.pos_month_count,
    c.pos_loan_count,
    a.pos_dpd_months,
    a.pos_dpd_month_share,
    a.pos_dpd_def_months,
    a.pos_max_dpd,
    a.pos_mean_dpd,
    c.pos_completed_count,
    c.pos_completed_count * 1.0 / NULLIF(c.pos_loan_count, 0) AS pos_completed_share,
    c.pos_active_count,
    a.pos_recent12_dpd_months,
    a.pos_recent12_dpd_share
FROM pos_agg a
INNER JOIN pos_contract_status c
    ON a.SK_ID_CURR = c.SK_ID_CURR;
