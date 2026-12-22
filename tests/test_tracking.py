"""Tests for local MLflow experiment tracking helper."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np

from src.evaluation.cv import CVResult
from src.models.tracking import log_cv_run


def test_log_cv_run_persists_metrics_params_and_tags(tmp_path: Path) -> None:
    """Verify MLflow tracking logs CV metrics, feature_set, and git_commit tag."""
    cv_res = CVResult(
        fold_metrics=[{"roc_auc": 0.72, "pr_auc": 0.21, "brier": 0.07, "log_loss": 0.26}],
        summary={
            "roc_auc": (0.72, 0.01),
            "pr_auc": (0.21, 0.01),
            "brier": (0.07, 0.002),
            "log_loss": (0.26, 0.005),
        },
        oof_preds=np.array([0.1, 0.2]),
    )
    run_id = log_cv_run(
        experiment_name="test-exp",
        run_name="baseline-check",
        feature_set="application_only",
        cv_result=cv_res,
        params={"C": 1.0, "class_weight": "balanced"},
        mlruns_dir=tmp_path / "mlruns",
    )
    run = mlflow.get_run(run_id)
    assert run.data.metrics["roc_auc_mean"] == 0.72
    assert run.data.params["feature_set"] == "application_only"
    assert "git_commit" in run.data.tags
