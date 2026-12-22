"""Tests for FastAPI /health, /predict, and /explain endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.models.boosting import build_lgbm_pipeline


def _build_test_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=40),
            "f2": rng.normal(size=40),
            "cat": ["A" if i % 2 == 0 else "B" for i in range(40)],
        }
    )
    y = ((X["f1"] + rng.normal(0, 0.2, size=40)) > 0).astype(int)
    pipe = build_lgbm_pipeline(X, params={"n_estimators": 15, "verbose": -1})
    pipe.fit(X, y)

    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "metadata.json"
    joblib.dump(pipe, model_path)
    meta_path.write_text(
        json.dumps(
            {
                "model_version": "1.0.0",
                "threshold": 0.20,
                "feature_list": ["f1", "f2", "cat"],
                "numeric_features": ["f1", "f2"],
                "categorical_features": ["cat"],
            }
        ),
        encoding="utf-8",
    )
    return model_path, meta_path


def test_api_health_predict_and_explain(tmp_path: Path) -> None:
    """Verify /health, /predict, /explain, and validation errors with TestClient."""
    model_path, meta_path = _build_test_artifacts(tmp_path)
    app = create_app(model_path=model_path, metadata_path=meta_path)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        pred = client.post("/predict", json={"features": {"f1": 1.2, "f2": -0.3, "cat": "A"}})
        assert pred.status_code == 200
        body = pred.json()
        assert 0.0 < body["probability"] < 1.0
        assert body["decision"] in ("approve", "reject")

        exp = client.post("/explain", json={"features": {"f1": 1.2, "f2": -0.3, "cat": "A"}})
        assert exp.status_code == 200
        assert len(exp.json()["reasons"]) == 3

        bad = client.post("/predict", json={"features": {"unknown_col": 1.0}})
        assert bad.status_code == 422


@pytest.mark.skipif(
    not Path("models/final_pipeline.joblib").is_file()
    or not Path("dashboard/data/demo_applicants.parquet").is_file(),
    reason="Full trained model artifact not present in CI",
)
def test_api_matches_saved_model_for_5_sample_applicants() -> None:
    """Compare live API probabilities with the exported synthetic dashboard scores."""
    meta = json.loads(Path("models/metadata.json").read_text(encoding="utf-8"))
    sample_df = pd.read_parquet("dashboard/data/demo_applicants.parquet").head(5)
    feature_list = [name for name in meta["feature_list"] if name in sample_df]

    app = create_app()
    with TestClient(app) as client:
        for idx in range(5):
            raw_row = sample_df.iloc[idx][feature_list].to_dict()
            clean_row = {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in raw_row.items()
            }
            resp = client.post("/predict", json={"features": clean_row})
            assert resp.status_code == 200
            expected = float(sample_df.iloc[idx]["prob_final"])
            assert resp.json()["probability"] == pytest.approx(expected, abs=1e-6)
