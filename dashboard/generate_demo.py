"""Generate public demo rows from synthetic inputs and the saved model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from api.main import _align_features
from src.evaluation.explain import build_tree_explainer, explain_applicant


def main() -> None:
    metadata = json.loads(Path("models/metadata.json").read_text(encoding="utf-8"))
    model = joblib.load("models/final_pipeline.joblib")
    explainer = build_tree_explainer(model)
    rng = np.random.default_rng(42)
    rows = []

    for index in range(200):
        age = int(rng.integers(22, 69))
        income = int(rng.integers(55_000, 380_000))
        credit = int(rng.integers(120_000, 950_000))
        score = round(float(rng.uniform(0.12, 0.88)), 3)
        features = {
            "app_age_years": age,
            "DAYS_BIRTH": -age * 365,
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "app_ext_source_mean": score,
            "EXT_SOURCE_2": score,
        }
        frame = _align_features(features, metadata)
        probability = float(model.predict_proba(frame)[0, 1])
        explanation = explain_applicant(model, frame, top_k=5, explainer_bundle=explainer)
        simulated_default = float(np.clip(0.03 + 0.45 * (1 - score) ** 3, 0, 1))
        rows.append(
            {
                "applicant_id": f"DEMO-{index + 1:03d}",
                **features,
                "TARGET": int(rng.random() < simulated_default),
                "prob_final": probability,
                "shap_top5_json": json.dumps(explanation),
            }
        )

    destination = Path("dashboard/data/demo_applicants.parquet")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(destination, index=False)


if __name__ == "__main__":
    main()
