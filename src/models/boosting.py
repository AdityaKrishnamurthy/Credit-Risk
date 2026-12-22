"""Default LightGBM and XGBoost pipelines evaluated with leak-free 5-fold CV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder
from xgboost import XGBClassifier

from src.data.split import DEFAULT_TEST_IDS_PATH
from src.evaluation.cv import (
    DEFAULT_FEATURES_PATH,
    RANDOM_SEED,
    CVResult,
    evaluate,
    load_train_features,
)
from src.models.baselines import DEFAULT_RESULTS_PATH, get_feature_columns, prepare_feature_frame
from src.models.tracking import DEFAULT_MLRUNS_DIR, log_cv_run


def to_float32_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Cast transformed feature columns to float32 while preserving column names."""
    return X.astype(np.float32)


def split_feature_types(X_sample: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for a feature DataFrame."""
    num_cols = [c for c in X_sample.columns if pd.api.types.is_numeric_dtype(X_sample[c])]
    cat_cols = [c for c in X_sample.columns if c not in num_cols]
    return num_cols, cat_cols


def build_tree_preprocessor(X_sample: pd.DataFrame) -> Pipeline:
    """Create a leak-free preprocessor outputting float32 columns with preserved names."""
    num_cols, cat_cols = split_feature_types(X_sample)
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                    dtype=np.float32,
                ),
                cat_cols,
            )
        )

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return Pipeline(
        [
            ("ct", ct),
            ("cast", FunctionTransformer(to_float32_frame, feature_names_out="one-to-one")),
        ]
    )


def build_lgbm_pipeline(
    X_sample: pd.DataFrame,
    params: dict[str, Any] | None = None,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Create a preprocessing + LGBMClassifier pipeline."""
    defaults: dict[str, Any] = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        defaults.update(params)
    return Pipeline(
        [("prep", build_tree_preprocessor(X_sample)), ("clf", LGBMClassifier(**defaults))]
    )


def build_xgb_pipeline(
    X_sample: pd.DataFrame,
    params: dict[str, Any] | None = None,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Create a preprocessing + XGBClassifier pipeline."""
    defaults: dict[str, Any] = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "tree_method": "hist",
        "eval_metric": "auc",
        "random_state": random_state,
        "n_jobs": -1,
    }
    if params:
        defaults.update(params)
    return Pipeline(
        [("prep", build_tree_preprocessor(X_sample)), ("clf", XGBClassifier(**defaults))]
    )


def upsert_markdown_section(results_path: Path, heading: str, section_body: str) -> None:
    """Replace an existing ## heading section in docs/results.md or append it."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing = results_path.read_text(encoding="utf-8") if results_path.is_file() else ""
    marker = f"## {heading}"
    if marker in existing:
        before, rest = existing.split(marker, maxsplit=1)
        next_idx = rest.find("\n## ")
        after = rest[next_idx:] if next_idx != -1 else ""
        updated = before.rstrip() + "\n\n" + section_body.strip() + "\n" + after.lstrip("\n")
    else:
        sep = "\n\n" if existing.strip() else ""
        updated = existing.rstrip() + sep + section_body.strip() + "\n"
    results_path.write_text(updated, encoding="utf-8")


def run_default_boosting(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
    n_estimators: int = 500,
) -> dict[str, CVResult]:
    """Evaluate default LightGBM and XGBoost on train-only SQL features."""
    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)
    cols = get_feature_columns(train_df, "all")
    X = prepare_feature_frame(train_df[cols])

    lgbm_res = evaluate(
        lambda: build_lgbm_pipeline(X, params={"n_estimators": n_estimators}),
        X,
        y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )
    log_cv_run(
        experiment_name="credit-risk-boosting",
        run_name="lightgbm-default",
        feature_set="all_sql",
        cv_result=lgbm_res,
        params={"model": "LGBMClassifier", "n_estimators": n_estimators, "learning_rate": 0.05},
        mlruns_dir=mlruns_dir,
    )

    xgb_res = evaluate(
        lambda: build_xgb_pipeline(X, params={"n_estimators": n_estimators}),
        X,
        y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )
    log_cv_run(
        experiment_name="credit-risk-boosting",
        run_name="xgboost-default",
        feature_set="all_sql",
        cv_result=xgb_res,
        params={
            "model": "XGBClassifier",
            "n_estimators": n_estimators,
            "learning_rate": 0.05,
            "max_depth": 6,
        },
        mlruns_dir=mlruns_dir,
    )

    results = {
        f"LightGBM (default, {len(cols)} cols)": lgbm_res,
        f"XGBoost (default, {len(cols)} cols)": xgb_res,
    }
    lines = [
        "## Gradient Boosting Models (Plan 005)",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier | Log Loss |",
        "|---|---|---|---|---|",
    ]
    for name, res in results.items():
        lines.append(res.format_row(name))
    upsert_markdown_section(results_path, "Gradient Boosting Models (Plan 005)", "\n".join(lines))
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for evaluating default LightGBM and XGBoost."""
    parser = argparse.ArgumentParser(description="Evaluate default LightGBM and XGBoost.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    results = run_default_boosting(
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        results_path=args.results_path,
        mlruns_dir=args.mlruns_dir,
    )
    for name, res in results.items():
        print(res.format_row(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
