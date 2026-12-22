"""Tests for probability calibration selection and bootstrap confidence intervals."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation.calibration import (
    bootstrap_metrics_ci,
    fit_calibrated_model_from_oof,
    select_calibration_on_train_oof,
)


def test_select_calibration_improves_skewed_probabilities() -> None:
    """Calibration corrects systematically overconfident probabilities on train OOF."""
    rng = np.random.default_rng(42)
    n = 300
    true_p = rng.uniform(0.05, 0.35, size=n)
    y = rng.binomial(1, true_p)
    # Systematically inflated scores -> sigmoid/isotonic should reduce Brier score
    skewed_p = np.clip(true_p * 2.2, 0.01, 0.99)

    sel = select_calibration_on_train_oof(y, skewed_p, n_splits=5, random_state=42)
    assert sel.chosen_method in ("sigmoid", "isotonic")
    assert min(sel.sigmoid_brier, sel.isotonic_brier) < sel.raw_brier


def test_bootstrap_metrics_ci_brackets_point_estimate() -> None:
    """Bootstrap 95% intervals bracket point estimates for all four metrics."""
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.2, size=200)
    p = np.clip(0.1 + 0.3 * y + rng.normal(0, 0.1, size=200), 0.01, 0.99)
    ci = bootstrap_metrics_ci(y, p, n_resamples=100, random_state=42)
    for val, lo, hi in ci.values():
        assert lo <= val <= hi


def test_calibrated_risk_model_joblib_roundtrip(tmp_path: Path) -> None:
    """CalibratedRiskModel serializes cleanly and returns valid probabilities."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 2))
    y = rng.binomial(1, 0.2, size=80)
    base = LogisticRegression().fit(X, y)
    oof = base.predict_proba(X)[:, 1]
    model = fit_calibrated_model_from_oof(base, y, oof, method="sigmoid")

    out_path = tmp_path / "model.joblib"
    joblib.dump(model, out_path)
    loaded = joblib.load(out_path)
    proba = loaded.predict_proba(X[:5])
    assert proba.shape == (5, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
