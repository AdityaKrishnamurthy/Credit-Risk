"""Tests for cumulative feature-family ablation study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.ablation import run_ablation


def test_run_ablation_evaluates_all_five_stages(tmp_path: Path) -> None:
    """Verify all 5 cumulative feature stages run and write ablation markdown."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": [1 if i % 4 == 0 else 0 for i in range(n)],
            "AMT_INCOME_TOTAL": rng.normal(size=n),
            "bur_loan_count": rng.normal(size=n),
            "prev_app_count": rng.normal(size=n),
            "inst_late_ratio": rng.normal(size=n),
            "cc_util_mean": rng.normal(size=n),
        }
    )
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    best_params_path = tmp_path / "best_params.json"
    results_path = tmp_path / "results.md"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4]}).to_csv(test_ids_path, index=False)
    best_params_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "params": {"n_estimators": 20, "learning_rate": 0.05, "verbose": -1},
            }
        ),
        encoding="utf-8",
    )

    rows = run_ablation(
        features_path=features_path,
        test_ids_path=test_ids_path,
        best_params_path=best_params_path,
        results_path=results_path,
        mlruns_dir=mlruns_dir,
        n_splits=3,
    )
    assert len(rows) == 5
    assert [r["n_features"] for r in rows] == [1, 2, 3, 4, 5]
    assert "Total SQL history feature lift" in results_path.read_text(encoding="utf-8")
