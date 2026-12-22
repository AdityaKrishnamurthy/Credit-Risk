# Plan 004 Notes — Baselines, Leak-Free CV, and Validation Metrics

## Core Concepts Explained Simply

### 1. Leakage examples and why pipelines stop it
Target or preprocessing leakage happens whenever validation rows influence statistics learned for training:
- **Imputer/scaler leakage:** Computing column medians or means on the whole dataset before splitting leaks validation distributions into the training fold. Wrapping `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a `sklearn.pipeline.Pipeline` ensures `.fit()` sees only the `4/5` training rows of each fold.
- **Hold-out leakage:** Even checking CV results on rows overlapping `test_ids.csv` biases model selection. `load_train_features()` filters out `test_ids.csv` and runs `assert_no_test_ids()` on every run.
- **Target encoding / feature leakage:** Computing target rates globally before CV inflates CV AUC artificially; our SQL features use zero `TARGET` information and all transformers fit per fold.

### 2. ROC-AUC vs PR-AUC with imbalanced data (~8% defaults)
- **ROC-AUC** measures the probability that a randomly chosen defaulter gets a higher predicted risk score than a randomly chosen non-defaulter (`0.5` = random/majority, `1.0` = perfect). Because False Positive Rate divides by the huge negative class (`~92%` of applicants), ROC-AUC can look fairly stable even when many flagged loans are false positives.
- **PR-AUC** (Average Precision) plots Precision against Recall on the rare positive class (`~8.07%` baseline). It drops sharply when a model creates false alarms, making it much more sensitive to improvements in high-risk default detection.

### 3. What Brier score measures
Brier score is the mean squared error between predicted default probabilities $p_i \in [0, 1]$ and binary outcomes $y_i \in \{0, 1\}$:
$$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$
Unlike ROC-AUC (which only cares about rank order), Brier score penalizes both poor discrimination and miscalibrated probabilities. For example, setting `class_weight="balanced"` can preserve good ranking (ROC-AUC) while pushing raw predicted probabilities near `0.5`, worsening Brier score until probabilities are calibrated.

---

## 5 Likely Interview Questions & Short Answers

1. **Why fit `SimpleImputer` and `StandardScaler` inside `Pipeline` rather than once before `StratifiedKFold`?**
   Fitting before `StratifiedKFold` lets validation-fold medians, means, variances, and category frequencies leak into training folds. Cloning and fitting the `Pipeline` inside each fold mimics true unseen production scoring.

2. **Why start with a Majority Class and Logistic Regression baseline before LightGBM?**
   The Majority Class model proves our harness catches the `ROC-AUC = 0.5000` / `PR-AUC ≈ 0.0807` floor. Balanced Logistic Regression gives a fast, interpretable linear benchmark on both application-only and all-SQL features so every tree model's added value is measured honestly.

3. **Why does `class_weight="balanced"` hurt Brier score and log loss?**
   Reweighting positives ~11:1 changes the effective prior in the logistic loss from ~8% to 50%, shifting predicted probabilities upward even if rank ordering improves. Calibration (Plan 006) or unweighted probabilities fix this.

4. **Why report both ROC-AUC and PR-AUC?**
   ROC-AUC evaluates ranking across all thresholds regardless of class prevalence, whereas PR-AUC focuses directly on precision and recall of the minority default class (`8.07%`), which drives lending losses.

5. **How did you prove your CV harness actually prevents leakage?**
   `tests/test_cv.py` places a `SpyTransformer` inside the `Pipeline` and asserts that `fit` is called exactly 5 times, each on a distinct `4/5` subset of training IDs with zero validation-fold overlap.
