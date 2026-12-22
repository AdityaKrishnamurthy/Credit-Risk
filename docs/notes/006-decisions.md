# Plan 006 Notes — Hold-Out Evaluation, Calibration, and Cost-Based Thresholding

## Core Concepts Explained Simply

### 1. Why you only test on the hold-out set once
Every time you inspect hold-out metrics and tweak hyperparameters, features, calibration, or thresholds, information from the test set leaks into your model choices. Evaluating the locked `61,503`-row hold-out set **once** at the end—after freezing parameters, calibrator choice, and thresholds strictly from train out-of-fold predictions—ensures the final metrics estimate true unseen generalization.

### 2. Why calibration matters for a lending decision
ROC-AUC only measures rank order: a model can achieve 0.79 AUC even if every predicted probability is multiplied by 3. Expected-cost lending decisions (`approve if p < threshold`), however, compare predicted default probability directly against the cost ratio (`cost_fp / (cost_fp + cost_fn)`). Checking reliability curves and Brier score before and after Platt (`sigmoid`) and `isotonic` calibration ensures predicted probabilities match observed default frequencies.

### 3. How the cost matrix sets the threshold
Suppose rejecting a good applicant costs `1` unit of margin (`C_FP = 1`), while approving a loan that defaults costs `5` units (`C_FN = 5`). Approving an applicant with true default probability $p$ has expected cost $p \cdot C_{FN}$, whereas rejecting them has expected cost $(1 - p) \cdot C_{FP}$. Setting those equal gives the theoretical break-even cutoff:
$$t^* = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{1 + 5} \approx 0.167$$
Optimizing `t` empirically over train out-of-fold predictions handles any residual miscalibration and gives a transparent business lever when the cost ratio shifts (`3x`, `5x`, `10x`).

### 4. Why bootstrap confidence intervals matter
A single hold-out ROC-AUC or PR-AUC number is a point estimate on one 61,503-row sample. Resampling the test predictions with replacement `1,000` times produces a 95% bootstrap confidence interval showing the uncertainty range around ROC-AUC, PR-AUC, and Brier score.

---

## 5 Likely Interview Questions & Short Answers

1. **Why optimize the approval threshold on train out-of-fold predictions instead of directly on the test set?**
   Choosing a threshold using test labels leaks test information into the decision rule and overstates savings. Picking `t*` on train OOF predictions and applying it once to the hold-out mimics real deployment.

2. **When should you keep vs discard probability calibration?**
   Keep calibration only when it improves out-of-fold Brier score (or log loss) without overfitting—gradient boosting with log-loss objective is often already well-calibrated when unweighted, whereas `scale_pos_weight` models require recalibration.

3. **Why did you compare against both "approve everyone" and a simple `EXT_SOURCE` rule?**
   "Approve everyone" measures raw credit loss without risk screening, while a simple external-score rule tests whether a complex 262-feature gradient-boosted model actually beats a trivial single-score underwriting rule.

4. **How does changing the cost ratio from `3x` to `10x` change the threshold and approval rate?**
   Higher default penalty (`10x`) lowers the approval probability cutoff (`p < t`), rejecting more borderline applicants to avoid expensive defaults, which drops both approval rate and default rate among approved borrowers.

5. **Why isn't F1 score or accuracy the right way to pick a lending cutoff?**
   F1 treats precision and recall symmetrically without accounting for the asymmetric dollar cost of a missed default versus a missed interest margin, while accuracy ignores imbalance altogether.
