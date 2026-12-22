-- Applicant-level installment repayment behaviour and last-12-installment window features.
-- Grain: 1 row per SK_ID_CURR present in installments_payments.

CREATE OR REPLACE TEMP TABLE feat_installments AS
WITH inst_ranked AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        NUM_INSTALMENT_NUMBER,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT,
        (DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT) AS days_late,
        GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0.0) AS dpd_days,
        GREATEST(DAYS_INSTALMENT - DAYS_ENTRY_PAYMENT, 0.0) AS dbd_days,
        (AMT_INSTALMENT - AMT_PAYMENT) AS underpay_amt,
        AMT_PAYMENT * 1.0 / NULLIF(AMT_INSTALMENT, 0.0) AS pay_ratio,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY DAYS_INSTALMENT DESC, SK_ID_PREV DESC, NUM_INSTALMENT_NUMBER DESC
        ) AS recency_rn
    FROM installments_payments
),
inst_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*) AS inst_count,
        COUNT(DISTINCT SK_ID_PREV) AS inst_prev_loan_count,
        SUM(CASE WHEN days_late > 0 THEN 1 ELSE 0 END) AS inst_late_count,
        AVG(CASE WHEN days_late > 0 THEN 1.0 ELSE 0.0 END) AS inst_late_ratio,
        AVG(days_late) AS inst_days_late_mean,
        MAX(dpd_days) AS inst_days_late_max,
        AVG(dbd_days) AS inst_days_early_mean,
        SUM(CASE WHEN underpay_amt > 1e-6 THEN 1 ELSE 0 END) AS inst_underpay_count,
        AVG(CASE WHEN underpay_amt > 1e-6 THEN 1.0 ELSE 0.0 END) AS inst_underpay_ratio,
        AVG(pay_ratio) AS inst_pay_ratio_mean,
        MIN(pay_ratio) AS inst_pay_ratio_min,
        SUM(COALESCE(AMT_PAYMENT, 0.0)) AS inst_total_paid,
        SUM(COALESCE(AMT_INSTALMENT, 0.0)) AS inst_total_instalment,
        SUM(COALESCE(AMT_INSTALMENT, 0.0) - COALESCE(AMT_PAYMENT, 0.0)) AS inst_total_pay_diff,
        AVG(CASE WHEN recency_rn <= 12 THEN CASE WHEN days_late > 0 THEN 1.0 ELSE 0.0 END END) AS inst_last12_late_ratio,
        AVG(CASE WHEN recency_rn <= 12 THEN days_late END) AS inst_last12_days_late_mean,
        AVG(CASE WHEN recency_rn <= 12 THEN CASE WHEN underpay_amt > 1e-6 THEN 1.0 ELSE 0.0 END END) AS inst_last12_underpay_ratio,
        AVG(CASE WHEN recency_rn <= 12 THEN pay_ratio END) AS inst_last12_pay_ratio_mean
    FROM inst_ranked
    GROUP BY SK_ID_CURR
)
SELECT
    *,
    (inst_last12_late_ratio - inst_late_ratio) AS inst_late_trend
FROM inst_agg;
