"""Tests for Plan 004 baseline models and leak-free train split usage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baselines import run_baselines


def test_run_baselines_evaluates_and_excludes_holdout(tmp_path: Path) -> None:
    """Run baselines on synthetic parquet and confirm test_ids are excluded."""
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n + 1),
            "TARGET": [1 if i % 5 == 0 else 0 for i in range(n)],
            "AMT_INCOME_TOTAL": rng.normal(100000, 20000, size=n),
            "NAME_CONTRACT_TYPE": [
                "Cash loans" if i % 2 == 0 else "Revolving loans" for i in range(n)
            ],
            "bur_loan_count": rng.integers(0, 5, size=n).astype(float),
        }
    )
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    results_path = tmp_path / "results.md"
    mlruns_dir = tmp_path / "mlruns"

    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}).to_csv(
        test_ids_path, index=False
    )

    results = run_baselines(
        features_path=features_path,
        test_ids_path=test_ids_path,
        results_path=results_path,
        mlruns_dir=mlruns_dir,
        n_splits=3,
        min_frequency=None,
    )
    assert len(results) == 3
    assert results["Majority class"].summary["roc_auc"][0] == 0.5
    assert "Training rows: **50**" in results_path.read_text(encoding="utf-8")
