-- Applicant-level Home Credit previous application history and recency window features.
-- Grain: 1 row per SK_ID_CURR present in previous_application.

CREATE OR REPLACE TEMP TABLE feat_previous AS
WITH prev_ranked AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        NAME_CONTRACT_TYPE,
        NAME_CONTRACT_STATUS,
        AMT_APPLICATION,
        AMT_CREDIT,
        AMT_ANNUITY,
        CNT_PAYMENT,
        DAYS_DECISION,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY DAYS_DECISION DESC, SK_ID_PREV DESC
        ) AS recency_rn
    FROM previous_application
)
SELECT
    SK_ID_CURR,
    COUNT(*) AS prev_app_count,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) AS prev_approved_count,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS prev_refused_count,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Canceled' THEN 1 ELSE 0 END) AS prev_canceled_count,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0.0 END) AS prev_approval_rate,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0.0 END) AS prev_refusal_rate,
    AVG(AMT_APPLICATION * 1.0 / NULLIF(AMT_CREDIT, 0.0)) AS prev_app_to_credit_ratio_mean,
    MIN(AMT_APPLICATION * 1.0 / NULLIF(AMT_CREDIT, 0.0)) AS prev_app_to_credit_ratio_min,
    AVG(AMT_CREDIT - AMT_APPLICATION) AS prev_credit_diff_mean,
    AVG(AMT_ANNUITY) AS prev_annuity_mean,
    AVG(AMT_CREDIT) AS prev_credit_mean,
    MAX(AMT_CREDIT) AS prev_credit_max,
    AVG(CNT_PAYMENT) AS prev_cnt_payment_mean,
    AVG(CASE WHEN NAME_CONTRACT_TYPE = 'Cash loans' THEN 1.0 ELSE 0.0 END) AS prev_cash_share,
    AVG(CASE WHEN NAME_CONTRACT_TYPE = 'Consumer loans' THEN 1.0 ELSE 0.0 END) AS prev_consumer_share,
    -MAX(CASE WHEN recency_rn = 1 THEN DAYS_DECISION END) AS prev_days_since_last_app,
    MIN(DAYS_DECISION) AS prev_first_app_days,
    MAX(
        CASE WHEN recency_rn = 1 AND NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END
    ) AS prev_last_app_refused,
    MAX(
        CASE WHEN recency_rn = 1 AND NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END
    ) AS prev_last_app_approved,
    AVG(
        CASE
            WHEN recency_rn <= 3 THEN
                CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0.0 END
        END
    ) AS prev_last3_refusal_rate
FROM prev_ranked
GROUP BY SK_ID_CURR;
