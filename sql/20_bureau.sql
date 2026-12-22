-- Applicant-level external credit bureau aggregations and window features.
-- Grain: 1 row per SK_ID_CURR present in bureau.

CREATE OR REPLACE TEMP TABLE feat_bureau AS
WITH bureau_windowed AS (
    SELECT
        SK_ID_CURR,
        SK_ID_BUREAU,
        CREDIT_ACTIVE,
        CREDIT_TYPE,
        DAYS_CREDIT,
        CREDIT_DAY_OVERDUE,
        DAYS_CREDIT_ENDDATE,
        CNT_CREDIT_PROLONG,
        AMT_CREDIT_SUM,
        GREATEST(COALESCE(AMT_CREDIT_SUM_DEBT, 0.0), 0.0) AS debt_clean,
        AMT_CREDIT_SUM_OVERDUE,
        AMT_CREDIT_MAX_OVERDUE,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY DAYS_CREDIT DESC, SK_ID_BUREAU DESC
        ) AS recency_rn,
        DAYS_CREDIT - LAG(DAYS_CREDIT) OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY DAYS_CREDIT ASC, SK_ID_BUREAU ASC
        ) AS days_since_prev_loan
    FROM bureau
)
SELECT
    SK_ID_CURR,
    COUNT(*) AS bur_loan_count,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS bur_active_count,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END) AS bur_closed_count,
    AVG(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1.0 ELSE 0.0 END) AS bur_active_share,
    AVG(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1.0 ELSE 0.0 END) AS bur_closed_share,
    COUNT(DISTINCT CREDIT_TYPE) AS bur_credit_type_count,
    SUM(COALESCE(AMT_CREDIT_SUM, 0.0)) AS bur_credit_sum_total,
    AVG(AMT_CREDIT_SUM) AS bur_credit_sum_mean,
    MAX(AMT_CREDIT_SUM) AS bur_credit_sum_max,
    SUM(debt_clean) AS bur_debt_total,
    AVG(debt_clean) AS bur_debt_mean,
    MAX(debt_clean) AS bur_debt_max,
    SUM(debt_clean) * 1.0 / NULLIF(SUM(COALESCE(AMT_CREDIT_SUM, 0.0)), 0.0) AS bur_debt_credit_ratio,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN debt_clean ELSE 0.0 END) AS bur_active_debt_sum,
    SUM(
        CASE WHEN CREDIT_ACTIVE = 'Active' THEN COALESCE(AMT_CREDIT_SUM, 0.0) ELSE 0.0 END
    ) AS bur_active_credit_sum,
    SUM(COALESCE(AMT_CREDIT_SUM_OVERDUE, 0.0)) AS bur_overdue_sum,
    MAX(AMT_CREDIT_MAX_OVERDUE) AS bur_max_overdue,
    MAX(COALESCE(CREDIT_DAY_OVERDUE, 0)) AS bur_max_days_overdue,
    SUM(
        CASE
            WHEN COALESCE(AMT_CREDIT_SUM_OVERDUE, 0.0) > 0
              OR COALESCE(CREDIT_DAY_OVERDUE, 0) > 0
            THEN 1 ELSE 0
        END
    ) AS bur_overdue_count,
    AVG(
        CASE
            WHEN COALESCE(AMT_CREDIT_SUM_OVERDUE, 0.0) > 0
              OR COALESCE(CREDIT_DAY_OVERDUE, 0) > 0
            THEN 1.0 ELSE 0.0
        END
    ) AS bur_overdue_share,
    SUM(COALESCE(CNT_CREDIT_PROLONG, 0)) AS bur_prolong_sum,
    MAX(DAYS_CREDIT) AS bur_days_credit_max,
    MIN(DAYS_CREDIT) AS bur_days_credit_min,
    -MAX(DAYS_CREDIT) / 30.4375 AS bur_months_since_recent,
    SUM(CASE WHEN DAYS_CREDIT >= -730 THEN 1 ELSE 0 END) AS bur_recent_2yr_count,
    MAX(CASE WHEN recency_rn = 1 THEN AMT_CREDIT_SUM END) AS bur_latest_credit_sum,
    MAX(
        CASE WHEN recency_rn = 1 THEN debt_clean * 1.0 / NULLIF(AMT_CREDIT_SUM, 0.0) END
    ) AS bur_latest_debt_ratio,
    AVG(days_since_prev_loan) AS bur_mean_days_between_loans
FROM bureau_windowed
GROUP BY SK_ID_CURR;
