"""Tests for Optuna LightGBM tuning and saved parameter reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.train import evaluate_saved_best_params, tune_lgbm_optuna


def test_tune_and_re_evaluate_reproducibility(tmp_path: Path) -> None:
    """Tuning writes best_params.json and re-running reproduces the same CV score."""
    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.normal(size=n)
    y = ((x1 + rng.normal(scale=0.6, size=n)) > 0.8).astype(int)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": y,
            "x1": x1,
            "x2": rng.normal(size=n),
            "cat": ["A" if i % 2 == 0 else "B" for i in range(n)],
        }
    )
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    best_params_path = tmp_path / "best_params.json"
    results_path = tmp_path / "results.md"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4]}).to_csv(test_ids_path, index=False)

    payload, cv_res = tune_lgbm_optuna(
        features_path=features_path,
        test_ids_path=test_ids_path,
        best_params_path=best_params_path,
        results_path=results_path,
        mlruns_dir=mlruns_dir,
        n_trials=3,
        n_splits=3,
        max_estimators=30,
        early_stopping_rounds=10,
    )
    assert best_params_path.is_file()
    saved = json.loads(best_params_path.read_text(encoding="utf-8"))
    assert saved["params"] == payload["params"]

    rerun_res = evaluate_saved_best_params(
        features_path=features_path,
        test_ids_path=test_ids_path,
        best_params_path=best_params_path,
        mlruns_dir=mlruns_dir,
        n_splits=3,
    )
    assert abs(rerun_res.summary["roc_auc"][0] - cv_res.summary["roc_auc"][0]) < 0.001
    assert payload["cv_metrics"]["roc_auc"]["mean"] == pytest.approx(cv_res.summary["roc_auc"][0])
