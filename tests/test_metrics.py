"""Tests for classification metrics on toy data with hand-computed answers."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import compute_classification_metrics


def test_compute_classification_metrics_exact_toy_values() -> None:
    """Check ROC-AUC, PR-AUC, and Brier score against hand-computed values."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.35, 0.8])
    # Ordered descending by prob: 0.8 (1), 0.4 (0), 0.35 (1), 0.1 (0)
    # ROC-AUC: 3 concordant pairs out of 4 -> 0.75
    # PR-AUC (average_precision): (1/1 + 2/3) / 2 = 5/6
    # Brier: ((0.1)^2 + (0.4)^2 + (-0.65)^2 + (-0.2)^2) / 4 = 0.6325 / 4 = 0.158125
    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(5.0 / 6.0)
    assert metrics["brier"] == pytest.approx(0.158125)
    assert metrics["log_loss"] > 0.0
