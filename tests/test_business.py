"""Tests for cost-based threshold selection and policy comparison."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from src.evaluation.business import (
    compare_policies,
    compute_expected_cost_per_1k,
    find_optimal_threshold,
)


def test_compute_expected_cost_hand_computed() -> None:
    """Verify cost per 1,000 matches hand-computed FN and FP penalties."""
    # 4 applicants: y=[0, 0, 1, 1], approve=[True, False, True, False]
    # 1 missed default (cost=5) + 1 rejected good (cost=1) = 6 / 4 * 1000 = 1500
    y = np.array([0, 0, 1, 1])
    approved = np.array([True, False, True, False])
    cost_1k, app_rate, def_rate = compute_expected_cost_per_1k(y, approved, cost_ratio=5.0)
    assert cost_1k == pytest.approx(1500.0)
    assert app_rate == pytest.approx(0.5)
    assert def_rate == pytest.approx(0.5)


def test_find_optimal_threshold_never_accepts_test_labels() -> None:
    """Assert threshold optimizer only inspects train OOF labels and probabilities."""
    sig = inspect.signature(find_optimal_threshold)
    assert list(sig.parameters) == ["y_train_oof", "p_train_oof", "cost_ratio", "grid"]

    y_oof = np.array([0, 0, 0, 0, 1, 1])
    p_oof = np.array([0.05, 0.10, 0.12, 0.14, 0.40, 0.80])
    t_opt, best_cost = find_optimal_threshold(y_oof, p_oof, cost_ratio=5.0)
    assert 0.14 < t_opt <= 0.40
    assert best_cost == pytest.approx(0.0)


def test_compare_policies_shows_cost_reduction() -> None:
    """Model threshold reduces cost compared to approving everyone."""
    y = np.array([0, 0, 0, 0, 1, 1])
    probs = np.array([0.05, 0.10, 0.12, 0.14, 0.40, 0.80])
    ext = np.array([0.7, 0.6, 0.5, 0.2, 0.4, 0.1])
    policies = compare_policies(y, probs, ext, threshold=0.25, ext_cutoff=0.35, cost_ratio=5.0)
    assert len(policies) == 3
    assert policies[2].expected_cost_per_1k == pytest.approx(0.0)
    assert policies[2].cost_reduction_vs_approve_all_pct == pytest.approx(100.0)
