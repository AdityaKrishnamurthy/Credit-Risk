# Exploratory Data Analysis Summary (Train Split Only)

Evaluated strictly on the 80% training split (`n = 246,008` applicants; `19,860` defaults = **8.0729%** default rate). Hold-out test IDs (`61,503` rows in `data/splits/test_ids.csv`) were excluded throughout.

## Key Findings

1. **Class Imbalance (8.07% Default Rate)**
   - Predicting all `0` (repay) yields 91.93% accuracy while catching zero defaults, so ranking metrics (`ROC-AUC`, `PR-AUC`) and probability calibration (`Brier score`, log loss) are required.

2. **External Scores (`EXT_SOURCE_1/2/3`)**
   - `EXT_SOURCE_MEAN` shows a steep monotonic drop in default rate from the lowest decile to the highest.
   - **Mann-Whitney U test (`EXT_SOURCE_MEAN`):** median `0.3995` (default, `n = 19,848`) vs `0.5335` (repaid, `n = 226,021`); median difference **`-0.1340`**, rank-biserial correlation **`r_rb = -0.4330`** (`U = 1,271,690,283.5`, `p < 1e-300`). This is the single strongest continuous signal observed in EDA.

3. **Age & Employment Tenure**
   - Defaulters skew younger (`39.04` vs `43.46` median years; Mann-Whitney **`r_rb = -0.1686`**, `p < 1e-300`) and have shorter employment tenure (`3.36` vs `4.63` median years after replacing the `365243` sentinel).
   - **Sentinel `DAYS_EMPLOYED = 365243`:** occurs in `17.94%` of training applicants and corresponds to a substantially *lower* default rate (`5.37%` vs `8.66%` for active employment days), matching pensioners/non-salaried segments. It must be replaced with `NULL` **and** preserved as an explicit binary flag.

4. **Informative Missingness & Categorical Risk Segments**
   - Missingness itself carries signal: missing `EXT_SOURCE_3` (`9.28%` vs `7.77%`), missing `OWN_CAR_AGE` (`8.48%` vs `7.27%`), and missing `APARTMENTS_AVG` (`9.14%` vs `6.98%`) all differ from non-missing rows.
   - Cash loans, lower secondary education, working/unemployed income types, and `REGION_RATING_CLIENT_W_CITY = 3` exhibit higher default rates than overall baseline.

5. **Prior Credit Bureau Overdue Debt (Formal Hypothesis Test)**
   - **Hypothesis:** Applicants with any prior bureau overdue amount or overdue days default more often than applicants without prior bureau overdue records.
   - **Chi-square test (`has_bureau_overdue`):** `15.41%` default (`n = 2,869`) vs `7.99%` (`n = 243,139`), difference **`+7.42 pp`** (**95% CI: `[+6.14, +8.79] pp`**), risk ratio **`1.929`**, `chi2 = 210.35`, `p = 1.155e-47`.
   - **Conclusion:** Reject the null hypothesis—prior bureau overdue debt nearly doubles default incidence (`1.93x`).

---

## Feature Hypotheses for Plan 003 (SQL Feature Engineering)

| EDA Observation | Plan 003 SQL Feature Hypothesis |
|---|---|
| `DAYS_EMPLOYED = 365243` sentinel lowers default rate | Clean `DAYS_EMPLOYED` to `NULL` and add `flag_days_employed_sentinel` (`sql/10_application.sql`) |
| `EXT_SOURCE_1/2/3` and ratios separate risk non-linearly | Compute `ext_source_mean`, `ext_source_min`, `ext_source_max`, `ext_source_std`, missing count, `credit_income_ratio`, `annuity_income_ratio`, `credit_term_months` (`sql/10_application.sql`) |
| Prior bureau overdue nearly doubles default rate (`1.93x`) | Aggregate bureau counts, active loan share, total/mean debt, overdue sums, max overdue days, and recency (`sql/20_bureau.sql`) |
| Recent bureau delinquency matters more than stale history | Window-aggregate `bureau_balance` share of months with DPD > 0 in the last 12 months (`sql/21_bureau_balance.sql`) |
| Repeated Home Credit refusals and recent applications signal distress | Aggregate `previous_application` approval/refusal counts, requested-vs-granted ratios, and days since last application via `ROW_NUMBER` (`sql/30_previous.sql`) |
| Late or partial installment payments indicate liquidity stress | Compute late-payment share, mean days late, underpayment ratio, and last-12-installments late ratio using window functions (`sql/40_installments.sql`) |
| Revolving card utilization spikes precede default | Compute `credit_card_balance` mean/max utilization, DPD months, and utilization trend via `REGR_SLOPE` (`sql/60_credit_card.sql`) |
