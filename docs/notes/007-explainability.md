# Plan 007 Notes — Explainability, Fairness Diagnostics, and Model Cards

## Core Concepts Explained Simply

### 1. SHAP values (additive feature attributions)
SHAP (SHapley Additive exPlanations) borrows a fair-allocation rule from cooperative game theory: starting from the model's average base log-odds prediction, each feature receives a signed contribution (`shap_value`) whose sum equals the model's log-odds prediction for that exact applicant. Positive SHAP values push predicted default risk up; negative SHAP values push risk down. `TreeExplainer` computes exact SHAP values in milliseconds for tree ensembles like LightGBM.

### 2. Global vs local explanations & dependence plots
- **Global explanations** (`shap_bar.png`, `shap_beeswarm.png`) average `|SHAP|` across thousands of applicants to show *which* features drive the model overall and in which direction.
- **Dependence plots** (`shap_dependence_top5.png`) plot a single feature's value against its SHAP contribution to reveal non-linear thresholds (e.g., sharp risk jumps when `app_ext_source_mean` drops below `0.4`).
- **Local explanations** (`explain_applicant(...)`) return the top-5 reasons for *one* individual applicant, which powers human-readable adverse-action reasons in the API and dashboard.

### 3. Why group fairness metrics can conflict
In credit scoring, **calibration by group** (predicted 10% risk means 10% observed default in every subgroup) and **equal false-positive / approval rates** are mathematically incompatible whenever subgroups have different observed base default rates (`6.99%` for `F` vs `10.17%` for `M`; `11.30%` for `<30` vs `5.87%` for `>50`). Because the model tracks true group risk closely, a uniform `0.165` cutoff rejects a higher share of creditworthy `<30` and `M` applicants (`FPR 18.20%` and `14.15%`).

### 4. What a model card is for
A model card (`docs/model_card.md`) acts as the standardized safety datasheet for an ML system—recording intended use, out-of-scope warnings, data splits, confidence intervals, decision thresholds, subgroup fairness gaps, and known limitations so downstream reviewers never mistake a benchmark demo for a production underwriting tool.

---

## 5 Likely Interview Questions & Short Answers

1. **Why is `TreeExplainer` better than default LightGBM split/gain feature importance?**
   Split counts overstate high-cardinality continuous features and give no directionality. SHAP gives consistent, additive, signed attributions both globally and for a single loan applicant.

2. **Did your SHAP findings match your EDA, and were there any surprises?**
   `app_ext_source_mean` (#1), `app_credit_annuity_term` (#4), and our SQL window feature `inst_last12_late_ratio` (#5) matched EDA directly. A major surprise—and compliance warning—was `CODE_GENDER` ranking #2 globally (`mean|SHAP|=0.1243`), which would need to be removed and proxy-audited in regulated lending.

3. **If your model is calibrated across age and gender, why do approval rates and FPR still differ?**
   Because observed base default rates differ (`11.30%` for `<30` vs `5.87%` for `>50`), Chouldechova's / Kleinberg's impossibility theorem guarantees that a calibrated score cannot simultaneously equalize FPR and approval rates across groups under a single threshold.

4. **Why shouldn't you simply drop `CODE_GENDER` and claim the model is "fair"?**
   Dropping `CODE_GENDER` alone is "fairness through unawareness"—correlated proxies (income type, occupation, housing, car ownership) can reconstruct gender signal, so you must still measure subgroup calibration, TPR, FPR, and approval rates explicitly.

5. **Why can't SHAP explanations justify causal advice like "buy an older car to lower default risk"?**
   SHAP explains *what the model learned from historical associations*, not causal interventions. Changing a proxy attribute does not causally alter a borrower's true repayment capacity.
