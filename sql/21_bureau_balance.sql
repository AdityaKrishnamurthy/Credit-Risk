-- Monthly bureau_balance delinquency aggregations using window functions, rolled up to applicant grain.
-- Grain: 1 row per SK_ID_CURR with bureau_balance history.

CREATE OR REPLACE TEMP TABLE feat_bureau_balance AS
WITH bb_ranked AS (
    SELECT
        SK_ID_BUREAU,
        MONTHS_BALANCE,
        CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN 1.0 ELSE 0.0 END AS is_dpd,
        CASE
            WHEN STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER)
            ELSE 0
        END AS dpd_level,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_BUREAU
            ORDER BY MONTHS_BALANCE DESC
        ) AS recency_rn
    FROM bureau_balance
),
bb_per_loan AS (
    SELECT
        SK_ID_BUREAU,
        COUNT(*) AS months_observed,
        AVG(is_dpd) AS dpd_share_all,
        AVG(CASE WHEN recency_rn <= 12 THEN is_dpd END) AS dpd_share_12m,
        MAX(dpd_level) AS max_dpd_level,
        MAX(CASE WHEN recency_rn = 1 THEN is_dpd ELSE 0.0 END) AS latest_is_dpd
    FROM bb_ranked
    GROUP BY SK_ID_BUREAU
)
SELECT
    b.SK_ID_CURR,
    COUNT(*) AS bb_loan_count,
    SUM(p.months_observed) AS bb_total_months,
    AVG(p.dpd_share_all) AS bb_dpd_share_mean,
    MAX(p.dpd_share_all) AS bb_dpd_share_max,
    AVG(p.dpd_share_12m) AS bb_dpd_share_12m_mean,
    MAX(p.dpd_share_12m) AS bb_dpd_share_12m_max,
    MAX(p.max_dpd_level) AS bb_max_status_ever,
    SUM(p.latest_is_dpd) AS bb_latest_dpd_loan_count
FROM bureau b
INNER JOIN bb_per_loan p
    ON b.SK_ID_BUREAU = p.SK_ID_BUREAU
GROUP BY b.SK_ID_CURR;
