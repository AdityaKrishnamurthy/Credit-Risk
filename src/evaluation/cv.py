"""Leak-free stratified cross-validation harness on train-only features."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold

from src.data.split import DEFAULT_TEST_IDS_PATH, assert_no_test_ids, filter_train_split
from src.evaluation.metrics import compute_classification_metrics

DEFAULT_FEATURES_PATH = Path("data/processed/features.parquet")
RANDOM_SEED = 42


@dataclass
class CVResult:
    """Per-fold metrics, summary mean/std, and out-of-fold probabilities."""

    fold_metrics: list[dict[str, float]]
    summary: dict[str, tuple[float, float]]
    oof_preds: np.ndarray

    def format_row(self, name: str) -> str:
        """Format mean ± std metrics as a Markdown table row."""
        roc_m, roc_s = self.summary["roc_auc"]
        pr_m, pr_s = self.summary["pr_auc"]
        br_m, br_s = self.summary["brier"]
        ll_m, ll_s = self.summary["log_loss"]
        return (
            f"| {name} | {roc_m:.4f} ± {roc_s:.4f} | {pr_m:.4f} ± {pr_s:.4f} | "
            f"{br_m:.4f} ± {br_s:.4f} | {ll_m:.4f} ± {ll_s:.4f} |"
        )


def load_train_features(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
) -> pd.DataFrame:
    """Load engineered features strictly excluding locked hold-out test IDs."""
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Feature table not found at '{features_path}'. Run 'uv run python tasks.py features'."
        )
    df = pd.read_parquet(features_path)
    train_df = filter_train_split(df, id_col="SK_ID_CURR", test_ids_path=test_ids_path)
    assert_no_test_ids(train_df, id_col="SK_ID_CURR", test_ids_path=test_ids_path)
    return train_df.reset_index(drop=True)


def evaluate(
    pipeline_or_factory: BaseEstimator | Callable[[], BaseEstimator],
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
    fit_params_fn: Callable[
        [pd.DataFrame | np.ndarray, np.ndarray, pd.DataFrame | np.ndarray, np.ndarray],
        dict[str, object],
    ]
    | None = None,
) -> CVResult:
    """Evaluate an estimator or factory with StratifiedKFold CV, cloning per fold."""
    y_arr = np.asarray(y, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_preds = np.zeros(len(y_arr), dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_arr)):
        estimator = (
            pipeline_or_factory()
            if callable(pipeline_or_factory)
            else clone(pipeline_or_factory)
        )
        X_tr = X.iloc[train_idx] if isinstance(X, pd.DataFrame) else X[train_idx]
        X_va = X.iloc[val_idx] if isinstance(X, pd.DataFrame) else X[val_idx]
        y_tr = y_arr[train_idx]
        y_va = y_arr[val_idx]

        extra_fit = fit_params_fn(X_tr, y_tr, X_va, y_va) if fit_params_fn is not None else {}
        estimator.fit(X_tr, y_tr, **extra_fit)
        probs = estimator.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = probs

        metrics = compute_classification_metrics(y_va, probs)
        metrics["fold"] = float(fold_idx)
        fold_metrics.append(metrics)

    summary: dict[str, tuple[float, float]] = {}
    for metric_name in ("roc_auc", "pr_auc", "brier", "log_loss"):
        vals = [m[metric_name] for m in fold_metrics]
        summary[metric_name] = (float(np.mean(vals)), float(np.std(vals)))

    return CVResult(fold_metrics=fold_metrics, summary=summary, oof_preds=oof_preds)
