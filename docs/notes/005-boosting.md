# Plan 005 Notes — Gradient Boosting, Optuna Tuning, and Feature Ablation

## Core Concepts Explained Simply

### 1. How gradient boosting works in simple words
Unlike random forests (which train many independent deep trees in parallel and average them), gradient boosting trains shallow decision trees **sequentially**. Tree 1 makes an initial probability prediction; Tree 2 fits the remaining errors (gradient residuals of log loss); Tree 3 corrects what Trees 1 and 2 still got wrong, scaled by a small learning rate (`0.02–0.08`). This sequential error correction handles skewed numeric distributions, interactions (`EXT_SOURCE * credit_term`), and `NULL` values natively.

### 2. LightGBM vs XGBoost
- **LightGBM** grows trees **leaf-wise** (splitting whichever leaf reduces loss the most, controlled by `num_leaves`) and uses histogram binning, making it very fast on 246k rows × 262 columns.
- **XGBoost (`tree_method="hist"`)** grows trees **depth-wise** (`max_depth`) with strong L1/L2 leaf regularization. Because they grow trees differently, blending their out-of-fold predictions can sometimes reduce variance.

### 3. What early stopping prevents
Without early stopping, adding more trees keeps reducing training loss even after validation ROC-AUC peaks, memorizing fold noise (overfitting). Stopping when validation ROC-AUC fails to improve for `50` rounds inside each CV fold selects the exact tree count (`best_iteration_`) where generalization peaks.

### 4. Why ablation is more convincing than feature importance
Built-in gain/split feature importance only tells you how often a column was split inside one trained model—highly correlated columns split importance among themselves and noisy high-cardinality columns can look artificially important. **Cumulative ablation** re-trains the full 5-fold CV pipeline adding one SQL table family at a time (`application → +bureau → +previous → +installments → +pos_cc`) and directly measures out-of-sample Δ ROC-AUC and Δ PR-AUC.

### 5. Imbalance handling (`scale_pos_weight` vs unweighted + threshold tuning)
At ~8.07% defaults, setting `scale_pos_weight ≈ 11.4` upweights minority errors during tree splitting. While that can shift raw probabilities sharply upward (worsening Brier score and log loss), ranking (`ROC-AUC`, `PR-AUC`) often changes very little because tree splits already separate risk smoothly—meaning unweighted probabilities + probability calibration + cost-based thresholding (Plan 006) usually work better than distorting class weights.

---

## 5 Likely Interview Questions & Short Answers

1. **How did you prevent Optuna tuning from leaking validation data?**
   Each Optuna trial runs 5-fold stratified CV strictly on the 80% training split; `OrdinalEncoder` is fitted only on each fold's `4/5` training subset, early stopping monitors only that fold's `1/5` validation subset, and the 20% hold-out test set remains completely untouched.

2. **Why choose `OrdinalEncoder` over `OneHotEncoder` for LightGBM/XGBoost?**
   One-hot encoding high-cardinality columns expands sparse width unnecessarily and dilutes tree splits. `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)` keeps 1 column per categorical variable, runs fast inside `ColumnTransformer`, and serializes cleanly into the inference pipeline.

3. **Why did you check both `scale_pos_weight` and unweighted LightGBM?**
   Gradient boosting produces well-ordered probabilities without resampling when you care about expected loss (`cost * p(default)`). Checking `scale_pos_weight` empirically verifies whether weighting improves ranking (`PR-AUC`) or merely degrades calibration (`Brier score`).

4. **How do you prove your SQL feature engineering actually helped?**
   Through the cumulative ablation table in `docs/results.md`, measuring exact 5-fold CV ROC-AUC and PR-AUC gains as `bureau`, `previous`, `installments`, and `pos_cc` features are added on top of `application` alone.

5. **How do you verify your tuned LightGBM parameters are reproducible?**
   By fixing `random_state=42` in `StratifiedKFold`, Optuna's `TPESampler`, and `LGBMClassifier`, saving `models/best_params.json`, and asserting that re-running `src.models.train` reproduces the recorded CV score within `0.001`.
