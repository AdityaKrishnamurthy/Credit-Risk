"""Tests proving leak-free per-fold fitting and hold-out test exclusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation.cv import evaluate, load_train_features


class SpyTransformer(BaseEstimator, TransformerMixin):
    """Records every fit call and seen sample IDs to verify zero fold leakage."""

    def __init__(self, record_fn: object) -> None:
        self.record_fn = record_fn

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> SpyTransformer:
        self.record_fn(set(X["row_id"].astype(int).tolist()))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.drop(columns=["row_id"]).to_numpy(dtype=float)


def test_pipeline_fits_transformer_independently_per_fold() -> None:
    """Spy transformer must be fitted exactly n_splits times on strictly fold-train rows."""
    rng = np.random.default_rng(42)
    n = 50
    X = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
        }
    )
    y = np.array([1 if i < 10 else 0 for i in range(n)])
    fit_logs: list[set[int]] = []

    pipe = Pipeline(
        [
            ("spy", SpyTransformer(fit_logs.append)),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    result = evaluate(pipe, X, y, n_splits=5, random_state=42)

    assert len(fit_logs) == 5
    # Each fold trains on 40 rows (4/5 of 50), and all 5 train subsets are distinct.
    assert all(len(seen) == 40 for seen in fit_logs)
    assert len({frozenset(s) for s in fit_logs}) == 5
    assert result.oof_preds.shape == (n,)
    assert 0.0 <= result.summary["roc_auc"][0] <= 1.0


def test_load_train_features_excludes_test_ids(tmp_path: Path) -> None:
    """Hold-out test IDs are excluded when loading features for CV."""
    features_path = tmp_path / "features.parquet"
    test_ids_path = tmp_path / "test_ids.csv"
    df = pd.DataFrame(
        {"SK_ID_CURR": [1, 2, 3, 4], "TARGET": [0, 1, 0, 0], "x": [1.0, 2.0, 3.0, 4.0]}
    )
    df.to_parquet(features_path, index=False)
    pd.DataFrame({"SK_ID_CURR": [2, 4]}).to_csv(test_ids_path, index=False)

    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    assert train_df["SK_ID_CURR"].tolist() == [1, 3]
