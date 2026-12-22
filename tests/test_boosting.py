"""Tests for default LightGBM and XGBoost pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.boosting import run_default_boosting


def test_run_default_boosting_on_synthetic_fixture(tmp_path: Path) -> None:
    """Verify LightGBM and XGBoost pipelines run end-to-end excluding test_ids."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": [1 if i % 4 == 0 else 0 for i in range(n)],
            "num_a": rng.normal(size=n),
            "num_b": rng.uniform(size=n),
            "cat_a": ["A" if i % 2 == 0 else "B" for i in range(n)],
        }
    )
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    results_path = tmp_path / "results.md"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4, 5, 6]}).to_csv(test_ids_path, index=False)

    results = run_default_boosting(
        features_path=features_path,
        test_ids_path=test_ids_path,
        results_path=results_path,
        mlruns_dir=mlruns_dir,
        n_splits=3,
        n_estimators=20,
    )
    assert len(results) == 2
    text = results_path.read_text(encoding="utf-8")
    assert "LightGBM (default" in text
    assert "XGBoost (default" in text
