"""FastAPI inference and SHAP explanation service for credit risk prediction."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.evaluation.explain import build_tree_explainer, explain_applicant
from src.evaluation.final import DEFAULT_MODEL_PATH
from src.models.baselines import prepare_feature_frame
from src.models.export import DEFAULT_METADATA_PATH

FeatureValue = float | int | str | None


class PredictRequest(BaseModel):
    """Applicant feature payload for default risk prediction or explanation."""

    features: dict[str, FeatureValue] = Field(..., min_length=1)
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class PredictResponse(BaseModel):
    """Default probability and thresholded lending decision."""

    probability: float
    decision: Literal["approve", "reject"]
    threshold: float
    model_version: str


class ShapReason(BaseModel):
    """Single top-k SHAP contribution for an applicant."""

    feature: str
    value: FeatureValue
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class ExplainResponse(PredictResponse):
    """Default prediction accompanied by top-5 SHAP drivers."""

    base_value: float
    reasons: list[ShapReason]


def _align_features(
    raw_features: dict[str, FeatureValue],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Align incoming feature dictionary to exact training schema and dtypes."""
    feature_list: list[str] = list(metadata["feature_list"])
    num_set = set(metadata.get("numeric_features", []))
    known = set(feature_list)

    if not any(k in known for k in raw_features):
        raise HTTPException(
            status_code=422,
            detail="Request must include at least one recognized model feature.",
        )

    row: dict[str, Any] = {}
    for col in feature_list:
        val = raw_features.get(col, None)
        if col in num_set:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[col] = np.nan
            else:
                try:
                    row[col] = float(val)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Feature '{col}' must be numeric; got {val!r}.",
                    ) from exc
        else:
            row[col] = None if val is None else str(val)

    return prepare_feature_frame(pd.DataFrame([row], columns=feature_list))


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> FastAPI:
    """Create FastAPI app loading model and metadata once during startup."""
    state: dict[str, Any] = {}

    def _ensure_loaded() -> None:
        if "model" in state:
            return
        if not model_path.is_file() or not metadata_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are not loaded. Run final evaluation and export first.",
            )
        state["model"] = joblib.load(model_path)
        state["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
        state["explainer_bundle"] = build_tree_explainer(state["model"])

    @asynccontextmanager
    async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
        if model_path.is_file() and metadata_path.is_file():
            _ensure_loaded()
        yield

    application = FastAPI(
        title="Credit Risk Default Prediction API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        if "metadata" not in state and metadata_path.is_file():
            state["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
        meta = state.get("metadata", {})
        return {
            "status": "ok",
            "model_loaded": "model" in state or model_path.is_file(),
            "model_version": meta.get("model_version", "unknown"),
            "threshold": meta.get("threshold", 0.165),
        }

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        _ensure_loaded()
        meta = state["metadata"]
        model = state["model"]
        cutoff = float(payload.threshold if payload.threshold is not None else meta["threshold"])
        X = _align_features(payload.features, meta)
        prob = float(model.predict_proba(X)[0, 1])
        decision: Literal["approve", "reject"] = "approve" if prob < cutoff else "reject"
        return PredictResponse(
            probability=prob,
            decision=decision,
            threshold=cutoff,
            model_version=str(meta["model_version"]),
        )

    @application.post("/explain", response_model=ExplainResponse)
    def explain(payload: PredictRequest) -> ExplainResponse:
        _ensure_loaded()
        meta = state["metadata"]
        model = state["model"]
        cutoff = float(payload.threshold if payload.threshold is not None else meta["threshold"])
        X = _align_features(payload.features, meta)
        prob = float(model.predict_proba(X)[0, 1])
        decision: Literal["approve", "reject"] = "approve" if prob < cutoff else "reject"
        exp = explain_applicant(model, X, top_k=5, explainer_bundle=state["explainer_bundle"])
        return ExplainResponse(
            probability=prob,
            decision=decision,
            threshold=cutoff,
            model_version=str(meta["model_version"]),
            base_value=float(exp["base_value"]),
            reasons=[ShapReason(**r) for r in exp["reasons"]],
        )

    return application


app = create_app()
