"""Tests for EDA chi-square and Mann-Whitney hypothesis tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.hypothesis import run_mann_whitney, run_proportion_chi2


def test_run_proportion_chi2_returns_exact_rates_and_ci() -> None:
    """Verify proportion difference, Newcombe CI ordering, and chi-square sign."""
    df = pd.DataFrame(
        {
            "has_overdue": [1] * 100 + [0] * 100,
            "TARGET": [1] * 25 + [0] * 75 + [1] * 5 + [0] * 95,
        }
    )
    res = run_proportion_chi2(df, flag_col="has_overdue")
    assert res.rate_exposed == pytest.approx(0.25)
    assert res.rate_unexposed == pytest.approx(0.05)
    assert res.rate_diff == pytest.approx(0.20)
    assert res.ci_low < res.rate_diff < res.ci_high
    assert res.risk_ratio == pytest.approx(5.0)
    assert res.p_value < 1e-4


def test_run_mann_whitney_detects_shift_and_rank_biserial() -> None:
    """Verify rank-biserial correlation sign and median difference."""
    df = pd.DataFrame(
        {
            "score": [0.1, 0.2, 0.3, 0.25, 0.7, 0.8, 0.9, 0.85],
            "TARGET": [1, 1, 1, 1, 0, 0, 0, 0],
        }
    )
    res = run_mann_whitney(df, value_col="score")
    assert res.median_default < res.median_repaid
    assert res.median_diff < 0
    assert res.rank_biserial_r == pytest.approx(-1.0)
    assert res.p_value < 0.05
