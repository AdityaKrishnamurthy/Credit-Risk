"""Tests for class-imbalance comparison and OOF ensemble evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.imbalance import compare_imbalance_and_blend


def test_compare_imbalance_and_blend_updates_params_and_results(tmp_path: Path) -> None:
    """Verify scale_pos_weight comparison and blend decision on synthetic fixture."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": [1 if i % 5 == 0 else 0 for i in range(n)],
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
        }
    )
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    best_params_path = tmp_path / "best_params.json"
    results_path = tmp_path / "results.md"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3]}).to_csv(test_ids_path, index=False)
    best_params_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "params": {"n_estimators": 20, "learning_rate": 0.05, "verbose": -1},
            }
        ),
        encoding="utf-8",
    )

    out = compare_imbalance_and_blend(
        features_path=features_path,
        test_ids_path=test_ids_path,
        best_params_path=best_params_path,
        results_path=results_path,
        mlruns_dir=mlruns_dir,
        n_splits=3,
        xgb_estimators=20,
    )
    assert "keep_blend" in out
    saved = json.loads(best_params_path.read_text(encoding="utf-8"))
    assert "use_xgb_blend" in saved
    assert "Imbalance & Ensemble Comparison" in results_path.read_text(encoding="utf-8")
