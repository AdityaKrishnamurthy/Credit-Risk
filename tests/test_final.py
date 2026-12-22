"""Tests for final hold-out evaluation, calibration, and cost-sensitivity pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.final import run_final_evaluation


def test_run_final_evaluation_on_synthetic_fixture(tmp_path: Path) -> None:
    """Verify final evaluation runs cleanly, saves artifacts, and outputs 3 cost ratios."""
    rng = np.random.default_rng(42)
    n = 100
    ext = rng.uniform(0.1, 0.9, size=n)
    y = ((0.6 - ext + rng.normal(0, 0.2, size=n)) > 0.25).astype(int)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": y,
            "CODE_GENDER": ["F" if i % 2 == 0 else "M" for i in range(n)],
            "app_age_years": rng.uniform(22, 65, size=n),
            "app_ext_source_mean": ext,
            "bur_loan_count": rng.integers(0, 5, size=n).astype(float),
        }
    )

    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    best_params_path = tmp_path / "best_params.json"
    model_path = tmp_path / "final.joblib"
    metrics_json_path = tmp_path / "final_metrics.json"
    holdout_preds_path = tmp_path / "holdout_preds.parquet"
    results_path = tmp_path / "results.md"
    figures_dir = tmp_path / "figures"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": list(range(1, 21))}).to_csv(test_ids_path, index=False)
    best_params_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "params": {"n_estimators": 20, "learning_rate": 0.05, "verbose": -1},
            }
        ),
        encoding="utf-8",
    )

    payload = run_final_evaluation(
        features_path=features_path,
        test_ids_path=test_ids_path,
        best_params_path=best_params_path,
        model_path=model_path,
        metrics_json_path=metrics_json_path,
        holdout_preds_path=holdout_preds_path,
        results_path=results_path,
        figures_dir=figures_dir,
        mlruns_dir=mlruns_dir,
        n_splits=3,
        n_bootstrap=50,
    )

    assert payload["n_train"] == 80
    assert payload["n_test"] == 20
    assert len(payload["sensitivity"]) == 3
    assert model_path.is_file()
    assert metrics_json_path.is_file()
    assert holdout_preds_path.is_file()
    assert (figures_dir / "results_roc_pr.png").is_file()
    assert (figures_dir / "results_calibration.png").is_file()
    assert (figures_dir / "results_cost_curve.png").is_file()
