"""Export model metadata JSON and an anonymized test-split sample for serving/dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.split import DEFAULT_TEST_IDS_PATH, load_test_ids
from src.evaluation.cv import DEFAULT_FEATURES_PATH, RANDOM_SEED
from src.evaluation.explain import build_tree_explainer, explain_applicant, unwrap_pipeline
from src.evaluation.final import (
    DEFAULT_HOLDOUT_PREDS_PATH,
    DEFAULT_METRICS_JSON_PATH,
    DEFAULT_MODEL_PATH,
)
from src.models.baselines import get_feature_columns

DEFAULT_METADATA_PATH = Path("models/metadata.json")
DEFAULT_SAMPLE_PATH = Path("dashboard/data/sample_applicants.parquet")


def export_serving_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    holdout_preds_path: Path = DEFAULT_HOLDOUT_PREDS_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    sample_path: Path = DEFAULT_SAMPLE_PATH,
    sample_size: int = 200,
    model_version: str = "1.0.0",
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Write models/metadata.json and an anonymized test-split sample for the dashboard."""
    model = joblib.load(model_path)
    metrics_payload = json.loads(metrics_json_path.read_text(encoding="utf-8"))

    prep, clf = unwrap_pipeline(model)
    feature_list = list(prep.feature_names_in_)

    full_df = pd.read_parquet(features_path)
    test_ids = load_test_ids(test_ids_path)
    test_df = full_df[full_df["SK_ID_CURR"].astype(int).isin(test_ids)].reset_index(drop=True)

    # Identify feature types from test_df schema without exposing labels in defaults
    num_features = [c for c in feature_list if pd.api.types.is_numeric_dtype(test_df[c])]
    cat_features = [c for c in feature_list if c not in num_features]

    metadata: dict[str, Any] = {
        "model_version": model_version,
        "model_type": type(clf).__name__,
        "git_commit": metrics_payload.get("git_commit", "unknown"),
        "calibration_method": metrics_payload["calibration"]["chosen_method"],
        "threshold": float(metrics_payload["chosen_threshold_5x"]),
        "n_features": len(feature_list),
        "feature_list": feature_list,
        "numeric_features": num_features,
        "categorical_features": cat_features,
        "holdout_metrics_ci95": metrics_payload["holdout_metrics_ci95"],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Export small anonymized test-split sample (<5 MB) with precomputed SHAP reasons
    holdout_preds = pd.read_parquet(holdout_preds_path)[["SK_ID_CURR", "prob_final"]]
    merged = test_df.merge(holdout_preds, on="SK_ID_CURR", how="inner")
    n_take = min(sample_size, len(merged))
    sampled = merged.sample(n=n_take, random_state=random_state).reset_index(drop=True)

    explainer_bundle = build_tree_explainer(model)
    shap_json_list: list[str] = []
    for idx in range(len(sampled)):
        exp = explain_applicant(
            model,
            sampled.iloc[[idx]][get_feature_columns(test_df, "all")],
            top_k=5,
            explainer_bundle=explainer_bundle,
        )
        shap_json_list.append(json.dumps(exp))

    sample_out = sampled[feature_list + ["TARGET", "prob_final"]].copy()
    sample_out.insert(0, "applicant_id", [f"APP-{i + 1:03d}" for i in range(len(sample_out))])
    sample_out["shap_top5_json"] = shap_json_list
    for col in cat_features:
        sample_out[col] = sample_out[col].astype("string").where(pd.notna(sample_out[col]), np.nan)

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_out.to_parquet(sample_path, index=False)
    return metadata


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for exporting serving metadata and dashboard sample."""
    parser = argparse.ArgumentParser(description="Export model metadata and dashboard sample.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-json-path", type=Path, default=DEFAULT_METRICS_JSON_PATH)
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--holdout-preds-path", type=Path, default=DEFAULT_HOLDOUT_PREDS_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--sample-size", type=int, default=200)
    args = parser.parse_args(argv)

    meta = export_serving_artifacts(
        model_path=args.model_path,
        metrics_json_path=args.metrics_json_path,
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        holdout_preds_path=args.holdout_preds_path,
        metadata_path=args.metadata_path,
        sample_path=args.sample_path,
        sample_size=args.sample_size,
    )
    size_kb = args.sample_path.stat().st_size / 1024.0
    print(
        f"Exported metadata ({meta['n_features']} features, threshold={meta['threshold']}) "
        f"and {args.sample_size} sample applicants ({size_kb:.1f} KB) to {args.sample_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
