"""Tests for Streamlit dashboard threshold recomputation and sample assets."""

from __future__ import annotations

import pandas as pd
import pytest

from dashboard.metrics import compute_threshold_metrics


def test_compute_threshold_metrics_recomputes_approval_and_cost() -> None:
    """Verify threshold slider logic updates approval rate, default rate, and savings."""
    df = pd.DataFrame(
        {
            "TARGET": [0, 0, 0, 1, 1],
            "prob_final": [0.05, 0.10, 0.25, 0.15, 0.60],
        }
    )
    # At t=0.20: approved rows = [0.05 (y=0), 0.10 (y=0), 0.15 (y=1)] -> 3/5 approved
    # Missed defaults = 1 (cost=5), rejected good = 1 (row 0.25, cost=1) -> 6 / 5 * 1000 = 1200
    m = compute_threshold_metrics(df, threshold=0.20, cost_ratio=5.0)
    assert m["approval_rate"] == pytest.approx(0.6)
    assert m["default_rate_approved"] == pytest.approx(1.0 / 3.0)
    assert m["expected_cost_per_1k"] == pytest.approx(1200.0)
    assert m["approve_all_cost_per_1k"] == pytest.approx(2000.0)
    assert m["cost_reduction_pct"] == pytest.approx(40.0)
