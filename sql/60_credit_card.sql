-- Applicant-level credit card utilisation, regression trend, and DPD features.
-- Grain: 1 row per SK_ID_CURR present in credit_card_balance.

CREATE OR REPLACE TEMP TABLE feat_credit_card AS
WITH cc_windowed AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        MONTHS_BALANCE,
        AMT_BALANCE,
        AMT_CREDIT_LIMIT_ACTUAL,
        AMT_DRAWINGS_ATM_CURRENT,
        CNT_DRAWINGS_CURRENT,
        AMT_PAYMENT_TOTAL_CURRENT,
        AMT_INST_MIN_REGULARITY,
        COALESCE(SK_DPD, 0) AS sk_dpd_clean,
        AMT_BALANCE * 1.0 / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0.0) AS util_ratio,
        AMT_PAYMENT_TOTAL_CURRENT * 1.0 / NULLIF(AMT_INST_MIN_REGULARITY, 0.0) AS pay_to_min_ratio,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY MONTHS_BALANCE DESC, SK_ID_PREV DESC
        ) AS recency_rn
    FROM credit_card_balance
)
SELECT
    SK_ID_CURR,
    COUNT(*) AS cc_month_count,
    COUNT(DISTINCT SK_ID_PREV) AS cc_card_count,
    AVG(AMT_BALANCE) AS cc_balance_mean,
    MAX(AMT_BALANCE) AS cc_balance_max,
    AVG(AMT_CREDIT_LIMIT_ACTUAL) AS cc_limit_mean,
    MAX(AMT_CREDIT_LIMIT_ACTUAL) AS cc_limit_max,
    AVG(util_ratio) AS cc_util_mean,
    MAX(util_ratio) AS cc_util_max,
    MAX(CASE WHEN recency_rn = 1 THEN util_ratio END) AS cc_util_last,
    REGR_SLOPE(util_ratio, MONTHS_BALANCE) AS cc_util_trend,
    AVG(AMT_DRAWINGS_ATM_CURRENT) AS cc_drawings_atm_mean,
    AVG(CNT_DRAWINGS_CURRENT) AS cc_cnt_drawings_mean,
    SUM(CASE WHEN sk_dpd_clean > 0 THEN 1 ELSE 0 END) AS cc_dpd_months,
    AVG(CASE WHEN sk_dpd_clean > 0 THEN 1.0 ELSE 0.0 END) AS cc_dpd_share,
    MAX(sk_dpd_clean) AS cc_max_dpd,
    AVG(pay_to_min_ratio) AS cc_payment_to_min_mean
FROM cc_windowed
GROUP BY SK_ID_CURR;
