"""Tests for group fairness and calibration metric computation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.fairness import assign_age_band, compute_group_metrics


def test_assign_age_band_and_compute_group_metrics() -> None:
    """Verify age band assignment and group TPR/FPR/approval rate math."""
    df = pd.DataFrame(
        {
            "app_age_years": [25.0, 29.9, 30.0, 45.0, 55.0],
            "CODE_GENDER": ["F", "F", "M", "M", "F"],
            "TARGET": [1, 0, 1, 0, 0],
            "prob_final": [0.40, 0.10, 0.10, 0.25, 0.05],
        }
    )
    df["age_band"] = assign_age_band(df["app_age_years"])
    assert df["age_band"].tolist() == ["<30", "<30", "30-50", "30-50", ">50"]

    rows = {r["group"]: r for r in compute_group_metrics(df, "CODE_GENDER", threshold=0.20)}
    # Group F: ages 25(y=1,p=0.4->rej), 29.9(y=0,p=0.1->app), 55(y=0,p=0.05->app)
    assert rows["F"]["approval_rate"] == pytest.approx(2.0 / 3.0)
    assert rows["F"]["tpr_reject_default"] == pytest.approx(1.0)
    assert rows["F"]["fpr_reject_good"] == pytest.approx(0.0)
    assert rows["M"]["approval_rate"] == pytest.approx(0.5)
    assert rows["M"]["default_rate_approved"] == pytest.approx(1.0)
