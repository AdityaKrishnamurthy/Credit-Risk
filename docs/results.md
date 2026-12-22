# Model Validation Results (5-Fold Stratified CV on Train Split)

Training rows: **246,008** (hold-out test split locked in `data/splits/test_ids.csv`).

## Baseline Models (Plan 004)

| Model | ROC-AUC | PR-AUC | Brier | Log Loss |
|---|---|---|---|---|
| Majority class | 0.5000 ± 0.0000 | 0.0807 ± 0.0000 | 0.0807 ± 0.0000 | 2.7883 ± 0.0000 |
| Logistic Regression (application only, 151 cols) | 0.7484 ± 0.0013 | 0.2245 ± 0.0032 | 0.2025 ± 0.0009 | 0.5911 ± 0.0020 |
| Logistic Regression (all SQL features, 262 cols) | 0.7718 ± 0.0015 | 0.2521 ± 0.0040 | 0.1932 ± 0.0006 | 0.5702 ± 0.0017 |

> [!NOTE]
> `class_weight="balanced"` reweights the loss to 1:1, improving linear
> separability of rare defaults while inflating raw predicted probabilities
> (raising Brier score and log loss relative to base-rate predictions).

## Gradient Boosting Models (Plan 005)

| Model | ROC-AUC | PR-AUC | Brier | Log Loss |
|---|---|---|---|---|
| LightGBM (default, 262 cols) | 0.7844 ± 0.0011 | 0.2762 ± 0.0039 | 0.0661 ± 0.0002 | 0.2380 ± 0.0005 |
| XGBoost (default, 262 cols) | 0.7858 ± 0.0007 | 0.2762 ± 0.0040 | 0.0661 ± 0.0002 | 0.2378 ± 0.0004 |
| LightGBM (Optuna tuned, 262 cols) | 0.7896 ± 0.0009 | 0.2813 ± 0.0029 | 0.0658 ± 0.0002 | 0.2364 ± 0.0004 |

## Feature Ablation Study (Plan 005)

| Feature Set | Features | ROC-AUC | Δ ROC-AUC | PR-AUC | Δ PR-AUC | Brier |
|---|---:|---|---:|---|---:|---|
| Application only | 151 | 0.7679 ± 0.0012 | — | 0.2511 ± 0.0035 | — | 0.0674 ± 0.0001 |
| + Bureau | 190 | 0.7762 ± 0.0013 | +0.0083 | 0.2634 ± 0.0034 | +0.0123 | 0.0668 ± 0.0002 |
| + Previous | 211 | 0.7812 ± 0.0009 | +0.0050 | 0.2705 ± 0.0031 | +0.0071 | 0.0664 ± 0.0001 |
| + Installments | 231 | 0.7868 ± 0.0011 | +0.0057 | 0.2769 ± 0.0035 | +0.0064 | 0.0661 ± 0.0002 |
| + POS & Credit Card (all) | 262 | 0.7896 ± 0.0009 | +0.0027 | 0.2813 ± 0.0029 | +0.0044 | 0.0658 ± 0.0002 |

Total SQL history feature lift over application-only: **+0.0217 ROC-AUC** and **+0.0302 PR-AUC**.

## Imbalance & Ensemble Comparison (Plan 005)

| Variant | ROC-AUC | PR-AUC | Brier | Log Loss |
|---|---|---|---|---|
| Tuned LightGBM (unweighted) | 0.7896 ± 0.0009 | 0.2813 ± 0.0029 | 0.0658 ± 0.0002 | 0.2364 ± 0.0004 |
| Tuned LightGBM (scale_pos_weight=11.39) | 0.7879 ± 0.0005 | 0.2797 ± 0.0032 | 0.1710 ± 0.0008 | 0.5120 ± 0.0019 |
| XGBoost (max_depth=5, n=500) | 0.7860 ± 0.0007 | 0.2767 ± 0.0040 | 0.0661 ± 0.0002 | 0.2376 ± 0.0004 |
| 50/50 LightGBM + XGBoost OOF Blend | 0.7893 ± 0.0008 | 0.2817 ± 0.0036 | 0.0658 ± 0.0002 | 0.2364 ± 0.0004 |

Blend kept for final evaluation: **No** (blend ROC-AUC `0.7893` vs LightGBM `0.7896`).

## Hold-Out Test Evaluation (Plan 006, n = 61,503)

| Metric | Hold-Out Estimate | 95% Bootstrap CI (1,000 resamples) |
|---|---:|---|
| ROC-AUC | 0.7932 | [0.7864, 0.8000] |
| PR-AUC | 0.2962 | [0.2839, 0.3094] |
| Brier score | 0.0652 | [0.0637, 0.0667] |
| Log loss | 0.2343 | [0.2299, 0.2390] |

### Probability Calibration (Selected on Train OOF Only)

- Train OOF Brier: raw `0.06584` · sigmoid `0.06584` · isotonic `0.06584` → selected **`none`**
- Hold-out Brier: raw `0.06516` → final `0.06516`

### Policy Comparison at 5x Missed-Default Cost Ratio

| Policy | Approval Rate | Default Rate (Approved) | Cost / 1,000 | vs Approve All | vs Simple Rule |
|---|---:|---:|---:|---:|---:|
| Approve everyone | 100.00% | 8.07% | 403.6 | 0.0% | -11.4% |
| Simple rule (EXT_SOURCE_MEAN >= 0.33) | 87.41% | 6.05% | 362.4 | 10.2% | 0.0% |
| Model threshold (p < 0.165) | 87.18% | 5.06% | 312.2 | 22.7% | 13.9% |

### Cost-Ratio Sensitivity (3x, 5x, 10x)

| Cost Ratio | Train-Selected Cutoff | Approval Rate | Default Rate (Approved) | Model Cost / 1,000 | Approve-All Cost / 1,000 | Reduction vs Approve All | Reduction vs Rule |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3x | 0.255 | 94.15% | 6.24% | 212.8 | 242.2 | 12.1% | 10.7% |
| 5x | 0.165 | 87.18% | 5.06% | 312.2 | 403.6 | 22.7% | 13.9% |
| 10x | 0.080 | 68.94% | 3.31% | 480.6 | 807.3 | 40.5% | 16.6% |
