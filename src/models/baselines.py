"""Evaluate majority-class and logistic regression baselines with leak-free CV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.split import DEFAULT_TEST_IDS_PATH
from src.evaluation.cv import (
    DEFAULT_FEATURES_PATH,
    RANDOM_SEED,
    CVResult,
    evaluate,
    load_train_features,
)
from src.features.build import classify_feature_family
from src.models.tracking import DEFAULT_MLRUNS_DIR, log_cv_run

DEFAULT_RESULTS_PATH = Path("docs/results.md")


def get_feature_columns(df: pd.DataFrame, feature_set: str = "all") -> list[str]:
    """Select feature columns for 'application_only' or 'all' SQL features."""
    all_cols = [c for c in df.columns if c not in {"SK_ID_CURR", "TARGET"}]
    if feature_set == "application_only":
        return [c for c in all_cols if classify_feature_family(c) == "application"]
    if feature_set == "all":
        return all_cols
    raise ValueError(f"Unknown feature_set {feature_set!r}")


def prepare_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Cast object/string/category columns to object with consistent NaNs for sklearn."""
    out = X.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("string").astype(object)
            out[col] = out[col].where(pd.notna(out[col]), np.nan)
    return out


def build_logistic_pipeline(
    X_sample: pd.DataFrame,
    c_reg: float = 0.1,
    max_iter: int = 1000,
    min_frequency: int | float | None = 50,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Create a leak-free preprocessing + balanced LogisticRegression pipeline."""
    num_cols = [c for c in X_sample.columns if pd.api.types.is_numeric_dtype(X_sample[c])]
    cat_cols = [c for c in X_sample.columns if c not in num_cols]

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=True,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        C=c_reg,
        class_weight="balanced",
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def run_baselines(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
    min_frequency: int | float | None = 50,
) -> dict[str, CVResult]:
    """Run all three Plan 004 baseline models and write docs/results.md."""
    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)

    app_cols = get_feature_columns(train_df, "application_only")
    all_cols = get_feature_columns(train_df, "all")

    X_app = prepare_feature_frame(train_df[app_cols])
    X_all = prepare_feature_frame(train_df[all_cols])

    results: dict[str, CVResult] = {}

    # 1. Majority-class baseline
    majority_res = evaluate(
        DummyClassifier(strategy="most_frequent"),
        X_app,
        y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )
    log_cv_run(
        experiment_name="credit-risk-baselines",
        run_name="majority-class",
        feature_set="application_only",
        cv_result=majority_res,
        params={"strategy": "most_frequent"},
        mlruns_dir=mlruns_dir,
    )
    results["Majority class"] = majority_res

    # 2. Logistic regression on application-only features
    logreg_app_res = evaluate(
        lambda: build_logistic_pipeline(X_app, min_frequency=min_frequency),
        X_app,
        y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )
    log_cv_run(
        experiment_name="credit-risk-baselines",
        run_name="logreg-application-only",
        feature_set="application_only",
        cv_result=logreg_app_res,
        params={"C": 0.1, "class_weight": "balanced", "n_features": len(app_cols)},
        mlruns_dir=mlruns_dir,
    )
    results[f"Logistic Regression (application only, {len(app_cols)} cols)"] = logreg_app_res

    # 3. Logistic regression on all SQL features
    logreg_all_res = evaluate(
        lambda: build_logistic_pipeline(X_all, min_frequency=min_frequency),
        X_all,
        y,
        n_splits=n_splits,
        random_state=RANDOM_SEED,
    )
    log_cv_run(
        experiment_name="credit-risk-baselines",
        run_name="logreg-all-sql",
        feature_set="all_sql",
        cv_result=logreg_all_res,
        params={"C": 0.1, "class_weight": "balanced", "n_features": len(all_cols)},
        mlruns_dir=mlruns_dir,
    )
    results[f"Logistic Regression (all SQL features, {len(all_cols)} cols)"] = logreg_all_res

    lines = [
        "# Model Validation Results (5-Fold Stratified CV on Train Split)",
        "",
        f"Training rows: **{len(train_df):,}** "
        "(hold-out test split locked in `data/splits/test_ids.csv`).",
        "",
        "## Baseline Models (Plan 004)",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier | Log Loss |",
        "|---|---|---|---|---|",
    ]
    for name, res in results.items():
        lines.append(res.format_row(name))

    lines.extend(
        [
            "",
            "> [!NOTE]",
            "> `class_weight=\"balanced\"` reweights the loss to 1:1, improving linear ",
            "> separability of rare defaults while inflating raw predicted probabilities ",
            "> (raising Brier score and log loss relative to base-rate predictions).",
            "",
        ]
    )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("\n".join(lines), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Plan 004 baseline evaluations."""
    parser = argparse.ArgumentParser(description="Evaluate Plan 004 baseline models.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    results = run_baselines(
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
