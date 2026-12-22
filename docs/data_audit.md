# Data Quality & Table Relationship Audit

Source database: `data/home_credit.duckdb`

## 1. Row Counts & Exact Duplicates

| Table | Rows | Columns | Exact Duplicates |
|---|---:|---:|---:|
| `application_train` | 307,511 | 122 | 0 |
| `application_test` | 48,744 | 121 | 0 |
| `bureau` | 1,716,428 | 17 | 0 |
| `bureau_balance` | 27,299,925 | 3 | 0 |
| `previous_application` | 1,670,214 | 37 | 0 |
| `pos_cash_balance` | 10,001,358 | 8 | 0 |
| `installments_payments` | 13,605,401 | 8 | 0 |
| `credit_card_balance` | 3,840,312 | 23 | 0 |

## 2. Key Uniqueness

| Table | Key | Total Rows | Distinct Keys | Unique? |
|---|---|---:|---:|---|
| `application_train` | `SK_ID_CURR` | 307,511 | 307,511 | Yes |
| `application_test` | `SK_ID_CURR` | 48,744 | 48,744 | Yes |
| `bureau` | `SK_ID_BUREAU` | 1,716,428 | 1,716,428 | Yes |
| `bureau_balance` | `SK_ID_BUREAU, MONTHS_BALANCE` | 27,299,925 | 27,299,925 | Yes |
| `previous_application` | `SK_ID_PREV` | 1,670,214 | 1,670,214 | Yes |
| `pos_cash_balance` | `SK_ID_PREV, MONTHS_BALANCE` | 10,001,358 | 10,001,358 | Yes |
| `credit_card_balance` | `SK_ID_PREV, MONTHS_BALANCE` | 3,840,312 | 3,840,312 | Yes |

## 3. Join Coverage

| Parent | Child | Key | Parent Keys | Matched Keys | Coverage (%) |
|---|---|---|---:|---:|---:|
| `application_train` | `bureau` | `SK_ID_CURR` | 307,511 | 263,491 | 85.69% |
| `bureau` | `bureau_balance` | `SK_ID_BUREAU` | 1,716,428 | 774,354 | 45.11% |
| `application_train` | `previous_application` | `SK_ID_CURR` | 307,511 | 291,057 | 94.65% |
| `application_train` | `pos_cash_balance` | `SK_ID_CURR` | 307,511 | 289,444 | 94.12% |
| `application_train` | `installments_payments` | `SK_ID_CURR` | 307,511 | 291,643 | 94.84% |
| `application_train` | `credit_card_balance` | `SK_ID_CURR` | 307,511 | 86,905 | 28.26% |

## 4. Suspicious & Sentinel Values

| Table | Check | Count | Share (%) |
|---|---|---:|---:|
| `application_train` | DAYS_EMPLOYED = 365243 (sentinel for pensioner/unemployed) | 55,374 | 18.0072% |
| `application_test` | DAYS_EMPLOYED = 365243 (sentinel) | 9,274 | 19.0259% |
| `application_train` | CODE_GENDER = 'XNA' | 4 | 0.0013% |
| `application_train` | AMT_INCOME_TOTAL <= 0 | 0 | 0.0000% |
| `application_train` | OBS_30_CNT_SOCIAL_CIRCLE > 30 | 2 | 0.0007% |
| `bureau` | DAYS_CREDIT > 0 (future bureau record) | 0 | 0.0000% |
| `bureau` | AMT_CREDIT_SUM_DEBT < 0 (negative reported debt) | 8,418 | 0.4904% |
| `bureau` | CREDIT_DAY_OVERDUE > 0 | 4,217 | 0.2457% |
| `previous_application` | DAYS_FIRST_DRAWING = 365243 (sentinel) | 934,444 | 55.9476% |
| `previous_application` | DAYS_TERMINATION = 365243 (sentinel) | 225,913 | 13.5260% |
| `installments_payments` | AMT_PAYMENT = 0 | 1,440 | 0.0106% |

## 5. Constant Columns (`COUNT(DISTINCT col) <= 1`)

| Table | Column | Distinct Non-Null Values |
|---|---|---:|
| `application_test` | `FLAG_DOCUMENT_2` | 1 |
| `application_test` | `FLAG_DOCUMENT_10` | 1 |
| `application_test` | `FLAG_DOCUMENT_12` | 1 |
| `application_test` | `FLAG_DOCUMENT_13` | 1 |
| `application_test` | `FLAG_DOCUMENT_14` | 1 |
| `application_test` | `FLAG_DOCUMENT_15` | 1 |
| `application_test` | `FLAG_DOCUMENT_16` | 1 |
| `application_test` | `FLAG_DOCUMENT_17` | 1 |
| `application_test` | `FLAG_DOCUMENT_19` | 1 |
| `application_test` | `FLAG_DOCUMENT_20` | 1 |
| `application_test` | `FLAG_DOCUMENT_21` | 1 |

## 6. Missingness Summary (Columns with >0% Missing, Top 15 per Table)

### `application_train` (64 columns with missing values; 41 above 50%)

| Column | Missing (%) |
|---|---:|
| `COMMONAREA_AVG` | 69.87% |
| `COMMONAREA_MODE` | 69.87% |
| `COMMONAREA_MEDI` | 69.87% |
| `NONLIVINGAPARTMENTS_AVG` | 69.43% |
| `NONLIVINGAPARTMENTS_MODE` | 69.43% |
| `NONLIVINGAPARTMENTS_MEDI` | 69.43% |
| `FONDKAPREMONT_MODE` | 68.39% |
| `LIVINGAPARTMENTS_AVG` | 68.35% |
| `LIVINGAPARTMENTS_MODE` | 68.35% |
| `LIVINGAPARTMENTS_MEDI` | 68.35% |
| `FLOORSMIN_AVG` | 67.85% |
| `FLOORSMIN_MODE` | 67.85% |
| `FLOORSMIN_MEDI` | 67.85% |
| `YEARS_BUILD_AVG` | 66.50% |
| `YEARS_BUILD_MODE` | 66.50% |

### `application_test` (64 columns with missing values; 29 above 50%)

| Column | Missing (%) |
|---|---:|
| `COMMONAREA_AVG` | 68.72% |
| `COMMONAREA_MODE` | 68.72% |
| `COMMONAREA_MEDI` | 68.72% |
| `NONLIVINGAPARTMENTS_AVG` | 68.41% |
| `NONLIVINGAPARTMENTS_MODE` | 68.41% |
| `NONLIVINGAPARTMENTS_MEDI` | 68.41% |
| `FONDKAPREMONT_MODE` | 67.28% |
| `LIVINGAPARTMENTS_AVG` | 67.25% |
| `LIVINGAPARTMENTS_MODE` | 67.25% |
| `LIVINGAPARTMENTS_MEDI` | 67.25% |
| `FLOORSMIN_AVG` | 66.61% |
| `FLOORSMIN_MODE` | 66.61% |
| `FLOORSMIN_MEDI` | 66.61% |
| `OWN_CAR_AGE` | 66.29% |
| `YEARS_BUILD_AVG` | 65.28% |

### `bureau` (6 columns with missing values; 2 above 50%)

| Column | Missing (%) |
|---|---:|
| `AMT_ANNUITY` | 71.47% |
| `AMT_CREDIT_MAX_OVERDUE` | 65.51% |
| `DAYS_ENDDATE_FACT` | 36.92% |
| `AMT_CREDIT_SUM_LIMIT` | 34.48% |
| `AMT_CREDIT_SUM_DEBT` | 15.01% |
| `DAYS_CREDIT_ENDDATE` | 6.15% |

### `bureau_balance` (0 columns with missing values; 0 above 50%)

No missing values.

### `previous_application` (15 columns with missing values; 4 above 50%)

| Column | Missing (%) |
|---|---:|
| `RATE_INTEREST_PRIMARY` | 99.64% |
| `RATE_INTEREST_PRIVILEGED` | 99.64% |
| `AMT_DOWN_PAYMENT` | 53.64% |
| `RATE_DOWN_PAYMENT` | 53.64% |
| `NAME_TYPE_SUITE` | 49.12% |
| `DAYS_FIRST_DRAWING` | 40.30% |
| `DAYS_FIRST_DUE` | 40.30% |
| `DAYS_LAST_DUE_1ST_VERSION` | 40.30% |
| `DAYS_LAST_DUE` | 40.30% |
| `DAYS_TERMINATION` | 40.30% |
| `NFLAG_INSURED_ON_APPROVAL` | 40.30% |
| `AMT_GOODS_PRICE` | 23.08% |
| `AMT_ANNUITY` | 22.29% |
| `CNT_PAYMENT` | 22.29% |
| `PRODUCT_COMBINATION` | 0.02% |

### `pos_cash_balance` (2 columns with missing values; 0 above 50%)

| Column | Missing (%) |
|---|---:|
| `CNT_INSTALMENT` | 0.26% |
| `CNT_INSTALMENT_FUTURE` | 0.26% |

### `installments_payments` (2 columns with missing values; 0 above 50%)

| Column | Missing (%) |
|---|---:|
| `DAYS_ENTRY_PAYMENT` | 0.02% |
| `AMT_PAYMENT` | 0.02% |

### `credit_card_balance` (9 columns with missing values; 0 above 50%)

| Column | Missing (%) |
|---|---:|
| `AMT_PAYMENT_CURRENT` | 20.00% |
| `AMT_DRAWINGS_ATM_CURRENT` | 19.52% |
| `AMT_DRAWINGS_OTHER_CURRENT` | 19.52% |
| `AMT_DRAWINGS_POS_CURRENT` | 19.52% |
| `CNT_DRAWINGS_ATM_CURRENT` | 19.52% |
| `CNT_DRAWINGS_OTHER_CURRENT` | 19.52% |
| `CNT_DRAWINGS_POS_CURRENT` | 19.52% |
| `AMT_INST_MIN_REGULARITY` | 7.95% |
| `CNT_INSTALMENT_MATURE_CUM` | 7.95% |
