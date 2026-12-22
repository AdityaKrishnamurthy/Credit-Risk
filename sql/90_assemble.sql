-- Left-join all applicant-grain feature tables onto feat_application and derive cross-table ratios.
-- Grain: exactly 1 row per SK_ID_CURR in application_train.

CREATE OR REPLACE TEMP TABLE assembled_features AS
SELECT
    a.*,
    b.* EXCLUDE (SK_ID_CURR),
    bb.* EXCLUDE (SK_ID_CURR),
    p.* EXCLUDE (SK_ID_CURR),
    i.* EXCLUDE (SK_ID_CURR),
    pos.* EXCLUDE (SK_ID_CURR),
    cc.* EXCLUDE (SK_ID_CURR),
    CASE WHEN b.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_bureau_history,
    CASE WHEN bb.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_bureau_balance_history,
    CASE WHEN p.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_prev_history,
    CASE WHEN i.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_installments_history,
    CASE WHEN pos.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_pos_history,
    CASE WHEN cc.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_cc_history,
    (COALESCE(b.bur_debt_total, 0.0) + COALESCE(cc.cc_balance_mean, 0.0))
        * 1.0 / NULLIF(a.AMT_INCOME_TOTAL, 0.0) AS total_debt_to_income,
    b.bur_credit_sum_total * 1.0 / NULLIF(a.AMT_CREDIT, 0.0) AS bur_to_app_credit_ratio
FROM feat_application a
LEFT JOIN feat_bureau b ON a.SK_ID_CURR = b.SK_ID_CURR
LEFT JOIN feat_bureau_balance bb ON a.SK_ID_CURR = bb.SK_ID_CURR
LEFT JOIN feat_previous p ON a.SK_ID_CURR = p.SK_ID_CURR
LEFT JOIN feat_installments i ON a.SK_ID_CURR = i.SK_ID_CURR
LEFT JOIN feat_pos_cash pos ON a.SK_ID_CURR = pos.SK_ID_CURR
LEFT JOIN feat_credit_card cc ON a.SK_ID_CURR = cc.SK_ID_CURR
ORDER BY a.SK_ID_CURR;
