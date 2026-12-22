# Model Card — Home Credit Default Risk Classifier

## 1. Model Details & Intended Use
- **Model:** Optuna-tuned `LGBMClassifier` (`759` trees, `num_leaves=17`, `max_depth=7`, `learning_rate=0.040`) inside a leak-free scikit-learn preprocessing pipeline (`OrdinalEncoder` + `float32` numeric passthrough, unweighted log-loss objective, no post-hoc calibration wrapper).
- **Features:** `262` applicant-grain features engineered via DuckDB SQL across 7 relational Home Credit tables (`application_train`, `bureau`, `bureau_balance`, `previous_application`, `installments_payments`, `pos_cash_balance`, `credit_card_balance`).
- **Intended Use:** **Portfolio and educational demonstration only.** Not validated, licensed, or compliant for real underwriting or adverse-action credit decisions.
- **Out-of-Scope Uses:** Automated consumer credit denial, real-time production lending without protected-class feature removal and regulatory disparate-impact review.

## 2. Training & Evaluation Data
- **Source:** Kaggle Home Credit Default Risk (`application_train`: `307,511` applications, `8.07%` default rate).
- **Split:** Deterministic stratified 80/20 split (`RANDOM_SEED = 42`):
  - **Train split:** `246,008` rows (`8.0729%` positive) used for EDA, 5-fold CV, Optuna tuning, calibration comparison, and threshold optimization.
  - **Hold-out test split:** `61,503` rows (`8.0728%` positive) locked in `data/splits/test_ids.csv` and evaluated **once** in Plan 006 (`64fd5dc`).

## 3. Performance Metrics (with 95% Confidence Intervals)
- **5-Fold Stratified CV (Train Split):** ROC-AUC `0.7896 ± 0.0009` · PR-AUC `0.2813 ± 0.0029` · Brier `0.0658 ± 0.0002` · Log Loss `0.2364 ± 0.0004`
- **Hold-Out Test Set (`n = 61,503`, 1,000 Bootstrap Resamples):**
  - **ROC-AUC:** `0.7932` (`95% CI: [0.7864, 0.8000]`)
  - **PR-AUC:** `0.2962` (`95% CI: [0.2839, 0.3094]`)
  - **Brier Score:** `0.0652` (`95% CI: [0.0637, 0.0667]`)
  - **Log Loss:** `0.2343` (`95% CI: [0.2299, 0.2390]`)

## 4. Decision Threshold & Cost Assumptions
- **Cost Assumption:** Approving a defaulting applicant (`FN`) costs **5x** the margin lost by rejecting a creditworthy applicant (`FP`).
- **Chosen Cutoff:** `p < 0.165` (approve if predicted default probability `< 0.165`), selected strictly on train out-of-fold predictions.
- **Hold-Out Policy Impact (at 5x ratio):**
  - **Approve everyone:** `100.00%` approved · `8.07%` approved default rate · `403.6` expected cost / 1,000
  - **Simple rule (`EXT_SOURCE_MEAN >= 0.33`):** `87.41%` approved · `6.05%` approved default rate · `362.4` cost / 1,000 (`-10.2%` vs approve-all)
  - **Model threshold (`p < 0.165`):** `87.18%` approved · `5.06%` approved default rate · `312.2` cost / 1,000 (**`22.7%` expected-loss reduction vs approve-all**, **`13.9%` vs simple rule**)

## 5. Top Model Drivers & Sanity Check (SHAP `TreeExplainer`, n = 2,000)
Top 5 global drivers (`mean|SHAP|`):
1. `app_ext_source_mean` (`0.3528`) — confirms EDA (`r_rb = -0.4330`).
2. `CODE_GENDER` (`0.1243`) — **important surprise/risk flag**: the model heavily weights gender due to historical base-rate differences (`10.17%` vs `6.99%`).
3. `prev_cnt_payment_mean` (`0.1111`) — prior loan installment term length.
4. `app_credit_annuity_term` (`0.0986`) — engineered credit-to-annuity ratio from EDA.
5. `inst_last12_late_ratio` (`0.0978`) — SQL window feature over the applicant's last 12 installment payments.

## 6. Group Fairness & Calibration Check (`threshold = 0.165`, `n = 61,503`)

This is a diagnostic audit, **not** a claim of fairness.

### By Age Band (`app_age_years`)
| Group | Count | Observed Default | Mean Pred Prob | Approval Rate | Default Rate (Approved) | TPR (Reject Default) | FPR (Reject Good) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `<30` | 8,905 | 11.30% | 11.36% | 77.70% | 6.62% | 54.47% | 18.20% | 0.0888 |
| `30-50` | 31,790 | 8.61% | 8.61% | 85.62% | 5.14% | 48.90% | 11.13% | 0.0689 |
| `>50` | 20,808 | 5.87% | 5.72% | 93.62% | 4.39% | 29.89% | 4.92% | 0.0493 |

### By Gender (`CODE_GENDER`)
| Group | Count | Observed Default | Mean Pred Prob | Approval Rate | Default Rate (Approved) | TPR (Reject Default) | FPR (Reject Good) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F` | 40,561 | 6.99% | 7.03% | 89.90% | 4.69% | 39.63% | 7.88% | 0.0581 |
| `M` | 20,940 | 10.17% | 9.97% | 81.90% | 5.84% | 52.98% | 14.15% | 0.0789 |
| `XNA` | 2 | 0.00% | 18.45% | 50.00% | 0.00% | 0.00% | 50.00% | 0.0507 |

**Key Observations:**
- Predicted probabilities align closely with observed default rates across age bands and genders (`|pred - obs| <= 0.20 pp` for all major groups), meaning the model is well-calibrated by subgroup.
- Because base default rates differ substantially (`11.30%` for `<30` vs `5.87%` for `>50`; `10.17%` for `M` vs `6.99%` for `F`), applying a uniform `0.165` risk cutoff produces large disparities in approval rates (`77.70%` vs `93.62%` by age; `81.90%` vs `89.90%` by gender) and false-positive rejection rates (`18.20%` vs `4.92%` by age; `14.15%` vs `7.88%` by gender).

## 7. Limitations & Ethical Considerations
- **Protected attributes included:** `CODE_GENDER` (#2 SHAP driver) and `DAYS_BIRTH`/`app_age_years` are directly in the feature matrix. Regulated lending systems must drop protected attributes, audit proxy features (such as `OWN_CAR_AGE` or `OCCUPATION_TYPE`), and run adversarial/disparate-impact mitigation.
- **Single lender & historical period:** Data reflects Home Credit consumer lending in a specific geographic/macroeconomic window; scores will drift across economic cycles, inflation regimes, and different lender populations.
- **Survivorship & selection bias:** Repayment history (`installments_payments`, `previous_application`) exists only for previously approved applicants (`application_train` excludes applicants rejected before origination elsewhere), so external deployment faces covariate shift.
- **No causal claims:** High SHAP values reflect statistical association in historical data, not causal triggers of default.
