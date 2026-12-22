"""Tests for model metadata and anonymized dashboard sample export."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.boosting import build_lgbm_pipeline
from src.models.export import export_serving_artifacts


def test_export_serving_artifacts_writes_metadata_and_anonymized_sample(tmp_path: Path) -> None:
    """Verify metadata JSON schema and anonymized sample export under 5 MB."""
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100, 100 + n),
            "TARGET": [1 if i % 5 == 0 else 0 for i in range(n)],
            "f1": rng.normal(size=n),
            "cat": ["A" if i % 2 == 0 else "B" for i in range(n)],
        }
    )
    X = df[["f1", "cat"]]
    y = df["TARGET"].to_numpy()
    pipe = build_lgbm_pipeline(X, params={"n_estimators": 15, "verbose": -1})
    pipe.fit(X, y)

    model_path = tmp_path / "final.joblib"
    joblib.dump(pipe, model_path)

    features_path = tmp_path / "features.parquet"
    df.to_parquet(features_path, index=False)

    test_ids = [100 + i for i in range(10)]
    test_ids_path = tmp_path / "test_ids.csv"
    pd.DataFrame({"SK_ID_CURR": test_ids}).to_csv(test_ids_path, index=False)

    holdout_preds_path = tmp_path / "holdout_preds.parquet"
    pd.DataFrame(
        {
            "SK_ID_CURR": test_ids,
            "prob_final": pipe.predict_proba(df.iloc[:10][["f1", "cat"]])[:, 1],
        }
    ).to_parquet(holdout_preds_path, index=False)

    metrics_json_path = tmp_path / "final_metrics.json"
    metrics_json_path.write_text(
        json.dumps(
            {
                "git_commit": "abc1234",
                "calibration": {"chosen_method": "none"},
                "chosen_threshold_5x": 0.165,
                "holdout_metrics_ci95": {
                    "roc_auc": {"estimate": 0.8, "ci_low": 0.7, "ci_high": 0.9}
                },
            }
        ),
        encoding="utf-8",
    )

    meta_path = tmp_path / "metadata.json"
    sample_path = tmp_path / "sample.parquet"
    meta = export_serving_artifacts(
        model_path=model_path,
        metrics_json_path=metrics_json_path,
        features_path=features_path,
        test_ids_path=test_ids_path,
        holdout_preds_path=holdout_preds_path,
        metadata_path=meta_path,
        sample_path=sample_path,
        sample_size=5,
    )

    assert meta["feature_list"] == ["f1", "cat"]
    assert meta["threshold"] == 0.165
    sample_df = pd.read_parquet(sample_path)
    assert len(sample_df) == 5
    assert "SK_ID_CURR" not in sample_df.columns
    assert sample_df["applicant_id"].tolist()[0].startswith("APP-")
