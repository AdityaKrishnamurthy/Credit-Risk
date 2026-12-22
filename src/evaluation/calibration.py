"""Probability calibration selection on train OOF and bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.evaluation.metrics import compute_classification_metrics


@dataclass(frozen=True)
class CalibrationSelection:
    """Result of comparing raw vs sigmoid vs isotonic calibration on train OOF."""

    chosen_method: str  # "none", "sigmoid", or "isotonic"
    raw_brier: float
    sigmoid_brier: float
    isotonic_brier: float
    oof_raw: np.ndarray
    oof_calibrated: np.ndarray


def select_calibration_on_train_oof(
    y_train: np.ndarray,
    oof_raw_probs: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> CalibrationSelection:
    """Evaluate Platt (sigmoid) and isotonic calibration strictly via CV on train OOF.

    Returns 'none' unless calibration strictly improves Brier score over raw probabilities.
    """
    y_arr = np.asarray(y_train, dtype=int)
    p_raw = np.clip(np.asarray(oof_raw_probs, dtype=float), 1e-15, 1.0 - 1e-15)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_sig = np.zeros(len(y_arr), dtype=float)
    oof_iso = np.zeros(len(y_arr), dtype=float)

    eps = 1e-15
    logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)

    for tr_idx, va_idx in skf.split(logits, y_arr):
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logits[tr_idx], y_arr[tr_idx])
        oof_sig[va_idx] = lr.predict_proba(logits[va_idx])[:, 1]

        iso = IsotonicRegression(y_min=eps, y_max=1.0 - eps, out_of_bounds="clip")
        iso.fit(p_raw[tr_idx], y_arr[tr_idx])
        oof_iso[va_idx] = iso.predict(p_raw[va_idx])

    raw_brier = compute_classification_metrics(y_arr, p_raw)["brier"]
    sig_brier = compute_classification_metrics(y_arr, oof_sig)["brier"]
    iso_brier = compute_classification_metrics(y_arr, oof_iso)["brier"]

    candidates = {"none": raw_brier, "sigmoid": sig_brier, "isotonic": iso_brier}
    best_method = min(candidates, key=lambda k: candidates[k])
    if candidates[best_method] >= raw_brier - 1e-6:
        best_method = "none"

    oof_final = (
        oof_sig if best_method == "sigmoid" else oof_iso if best_method == "isotonic" else p_raw
    )
    return CalibrationSelection(
        chosen_method=best_method,
        raw_brier=raw_brier,
        sigmoid_brier=sig_brier,
        isotonic_brier=iso_brier,
        oof_raw=p_raw,
        oof_calibrated=oof_final,
    )


class CalibratedRiskModel:
    """Wrap a fitted base pipeline with an optional out-of-fold probability calibrator."""

    def __init__(
        self,
        base_pipeline: BaseEstimator,
        method: str = "none",
        calibrator: object | None = None,
    ) -> None:
        self.base_pipeline = base_pipeline
        self.method = method
        self.calibrator = calibrator

    def predict_proba(self, X: object) -> np.ndarray:
        """Return calibrated [P(y=0), P(y=1)] probabilities."""
        raw_proba = self.base_pipeline.predict_proba(X)
        p1 = np.clip(raw_proba[:, 1], 1e-15, 1.0 - 1e-15)
        if self.method == "sigmoid" and isinstance(self.calibrator, LogisticRegression):
            logits = np.log(p1 / (1.0 - p1)).reshape(-1, 1)
            p1_cal = self.calibrator.predict_proba(logits)[:, 1]
        elif self.method == "isotonic" and isinstance(self.calibrator, IsotonicRegression):
            p1_cal = self.calibrator.predict(p1)
        else:
            p1_cal = p1
        p1_cal = np.clip(p1_cal, 1e-15, 1.0 - 1e-15)
        return np.column_stack([1.0 - p1_cal, p1_cal])


def fit_calibrated_model_from_oof(
    fitted_pipeline: BaseEstimator,
    y_train: np.ndarray,
    oof_raw_probs: np.ndarray,
    method: str,
) -> CalibratedRiskModel:
    """Fit Platt or isotonic calibrator strictly on train OOF predictions."""
    p_raw = np.clip(np.asarray(oof_raw_probs, dtype=float), 1e-15, 1.0 - 1e-15)
    y_arr = np.asarray(y_train, dtype=int)
    if method == "sigmoid":
        logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logits, y_arr)
        return CalibratedRiskModel(fitted_pipeline, method="sigmoid", calibrator=lr)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=1e-15, y_max=1.0 - 1e-15, out_of_bounds="clip")
        iso.fit(p_raw, y_arr)
        return CalibratedRiskModel(fitted_pipeline, method="isotonic", calibrator=iso)
    return CalibratedRiskModel(fitted_pipeline, method="none", calibrator=None)


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Compute point estimate and bootstrap (ci_low, ci_high) for each metric."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    point = compute_classification_metrics(y_arr, p_arr)

    rng = np.random.default_rng(random_state)
    n = len(y_arr)
    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y_b = y_arr[idx]
        if len(np.unique(y_b)) < 2:
            continue
        m = compute_classification_metrics(y_b, p_arr[idx])
        for k, v in m.items():
            samples[k].append(v)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    out: dict[str, tuple[float, float, float]] = {}
    for k, val in point.items():
        lo, hi = np.percentile(samples[k], [low_q, high_q])
        out[k] = (float(val), float(lo), float(hi))
    return out
