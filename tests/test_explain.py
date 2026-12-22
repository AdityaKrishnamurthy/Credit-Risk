"""Tests for per-applicant and global SHAP explanation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.explain import explain_applicant
from src.models.boosting import build_lgbm_pipeline


def test_explain_applicant_returns_top_k_signed_contributions() -> None:
    """Verify per-applicant SHAP returns top-k features with signed contributions."""
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
            "f4": rng.normal(size=n),
            "f5": rng.normal(size=n),
            "cat": ["A" if i % 2 == 0 else "B" for i in range(n)],
        }
    )
    y = ((X["f1"] - 0.8 * X["f2"] + rng.normal(0, 0.2, size=n)) > 0).astype(int)
    pipe = build_lgbm_pipeline(X, params={"n_estimators": 20, "verbose": -1})
    pipe.fit(X, y)

    out = explain_applicant(pipe, X.iloc[[0]], top_k=5)
    reasons = out["reasons"]
    assert len(reasons) == 5
    mags = [abs(r["shap_value"]) for r in reasons]
    assert mags == sorted(mags, reverse=True)
    for r in reasons:
        expected_dir = "increases_risk" if r["shap_value"] > 0 else "decreases_risk"
        assert r["direction"] == expected_dir
