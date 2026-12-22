-- Applicant-level base cleaning, domain ratios, external score summaries, and sentinel flags.
-- Grain: 1 row per SK_ID_CURR from application_train.

CREATE OR REPLACE TEMP TABLE feat_application AS
WITH base AS (
    SELECT
        * EXCLUDE (DAYS_EMPLOYED),
        CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE DAYS_EMPLOYED END AS days_employed_clean,
        CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS flag_days_employed_sentinel,
        (
            CASE WHEN EXT_SOURCE_1 IS NOT NULL THEN 1 ELSE 0 END
            + CASE WHEN EXT_SOURCE_2 IS NOT NULL THEN 1 ELSE 0 END
            + CASE WHEN EXT_SOURCE_3 IS NOT NULL THEN 1 ELSE 0 END
        ) AS app_ext_source_count
    FROM application_train
)
SELECT
    *,
    -DAYS_BIRTH / 365.25 AS app_age_years,
    -days_employed_clean / 365.25 AS app_employed_years,
    days_employed_clean * 1.0 / NULLIF(DAYS_BIRTH, 0) AS app_employed_to_age_ratio,
    AMT_CREDIT * 1.0 / NULLIF(AMT_INCOME_TOTAL, 0) AS app_credit_income_ratio,
    AMT_ANNUITY * 1.0 / NULLIF(AMT_INCOME_TOTAL, 0) AS app_annuity_income_ratio,
    AMT_CREDIT * 1.0 / NULLIF(AMT_ANNUITY, 0) AS app_credit_annuity_term,
    AMT_CREDIT * 1.0 / NULLIF(AMT_GOODS_PRICE, 0) AS app_credit_goods_ratio,
    (AMT_CREDIT - AMT_GOODS_PRICE) AS app_credit_minus_goods,
    AMT_GOODS_PRICE * 1.0 / NULLIF(AMT_INCOME_TOTAL, 0) AS app_goods_income_ratio,
    AMT_INCOME_TOTAL * 1.0 / NULLIF(CNT_FAM_MEMBERS, 0) AS app_income_per_person,
    AMT_INCOME_TOTAL * 1.0 / (1.0 + COALESCE(CNT_CHILDREN, 0)) AS app_income_per_child,
    CNT_CHILDREN * 1.0 / NULLIF(CNT_FAM_MEMBERS, 0) AS app_children_ratio,
    (
        COALESCE(FLAG_DOCUMENT_2, 0) + COALESCE(FLAG_DOCUMENT_3, 0)
        + COALESCE(FLAG_DOCUMENT_4, 0) + COALESCE(FLAG_DOCUMENT_5, 0)
        + COALESCE(FLAG_DOCUMENT_6, 0) + COALESCE(FLAG_DOCUMENT_7, 0)
        + COALESCE(FLAG_DOCUMENT_8, 0) + COALESCE(FLAG_DOCUMENT_9, 0)
        + COALESCE(FLAG_DOCUMENT_10, 0) + COALESCE(FLAG_DOCUMENT_11, 0)
        + COALESCE(FLAG_DOCUMENT_12, 0) + COALESCE(FLAG_DOCUMENT_13, 0)
        + COALESCE(FLAG_DOCUMENT_14, 0) + COALESCE(FLAG_DOCUMENT_15, 0)
        + COALESCE(FLAG_DOCUMENT_16, 0) + COALESCE(FLAG_DOCUMENT_17, 0)
        + COALESCE(FLAG_DOCUMENT_18, 0) + COALESCE(FLAG_DOCUMENT_19, 0)
        + COALESCE(FLAG_DOCUMENT_20, 0) + COALESCE(FLAG_DOCUMENT_21, 0)
    ) AS app_document_count,
    (
        COALESCE(FLAG_MOBIL, 0) + COALESCE(FLAG_EMP_PHONE, 0)
        + COALESCE(FLAG_WORK_PHONE, 0) + COALESCE(FLAG_CONT_MOBILE, 0)
        + COALESCE(FLAG_PHONE, 0) + COALESCE(FLAG_EMAIL, 0)
    ) AS app_contact_count,
    (
        COALESCE(REG_REGION_NOT_LIVE_REGION, 0) + COALESCE(REG_REGION_NOT_WORK_REGION, 0)
        + COALESCE(LIVE_REGION_NOT_WORK_REGION, 0) + COALESCE(REG_CITY_NOT_LIVE_CITY, 0)
        + COALESCE(REG_CITY_NOT_WORK_CITY, 0) + COALESCE(LIVE_CITY_NOT_WORK_CITY, 0)
    ) AS app_reg_mismatch_count,
    CASE
        WHEN app_ext_source_count > 0 THEN
            (
                COALESCE(EXT_SOURCE_1, 0.0)
                + COALESCE(EXT_SOURCE_2, 0.0)
                + COALESCE(EXT_SOURCE_3, 0.0)
            ) / app_ext_source_count
        ELSE NULL
    END AS app_ext_source_mean,
    LEAST(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3) AS app_ext_source_min,
    GREATEST(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3) AS app_ext_source_max,
    (
        GREATEST(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)
        - LEAST(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)
    ) AS app_ext_source_range,
    (EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3) AS app_ext_source_prod,
    (EXT_SOURCE_1 * EXT_SOURCE_2) AS app_ext_source_1_x_2,
    (EXT_SOURCE_2 * EXT_SOURCE_3) AS app_ext_source_2_x_3,
    CASE WHEN EXT_SOURCE_1 IS NULL THEN 1 ELSE 0 END AS app_ext1_missing,
    CASE WHEN EXT_SOURCE_3 IS NULL THEN 1 ELSE 0 END AS app_ext3_missing,
    CASE WHEN OWN_CAR_AGE IS NULL THEN 1 ELSE 0 END AS app_own_car_age_missing,
    CASE WHEN APARTMENTS_AVG IS NULL THEN 1 ELSE 0 END AS app_apartments_missing,
    (DAYS_BIRTH - DAYS_ID_PUBLISH) AS app_days_id_after_birth,
    (DAYS_BIRTH - DAYS_REGISTRATION) AS app_days_reg_after_birth,
    DAYS_LAST_PHONE_CHANGE * 1.0 / NULLIF(DAYS_BIRTH, 0) AS app_phone_change_age_ratio
FROM base;
