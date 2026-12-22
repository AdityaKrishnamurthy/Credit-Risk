# Plan 008 Notes — Model Packaging, API Serving, and Dashboarding

## Core Concepts Explained Simply

### 1. Why the whole pipeline is saved, not just the model
`LGBMClassifier` expects exact feature ordering, column count (`262`), `float32` dtypes, and the exact `OrdinalEncoder` category integer mapping learned on the training split. Saving only `clf` without `prep` (`ColumnTransformer` + `OrdinalEncoder`) would cause silent category ID mismatches or crashes at inference time. Saving the full pipeline (`models/final_pipeline.joblib`) plus `models/metadata.json` (`feature_list`, types, threshold, model version) guarantees exact train/serve parity.

### 2. Input validation with Pydantic & serving consistency
FastAPI validates JSON payloads against `PredictRequest` before touching the model, rejecting empty payloads or malformed numeric values with HTTP `422` and aligning fields to `metadata["feature_list"]`. Unit tests verify that `POST /predict` produces probabilities matching `final_pipeline.predict_proba` to within `1e-6` across 5 real test-split applicants.

### 3. Train/serve skew
Train/serve skew occurs when offline training features differ from live API features—for example, forgetting to map `DAYS_EMPLOYED = 365243` to `NULL`, applying a different missing-value sentinel, or dropping column names. Centralizing SQL definitions in `sql/`, preprocessing inside the saved scikit-learn `Pipeline`, and schema alignment in `api/main.py` prevents skew.

### 4. Containerizing ML APIs
Packaging the FastAPI service in a `Dockerfile` with `uv.lock` and `libgomp1` (required by LightGBM on Linux) pins the OS, Python 3.12, and package versions so `http://localhost:8000` runs identically on Windows, Linux, or cloud hosts like Render / Hugging Face Spaces.

---

## 5 Likely Interview Questions & Short Answers

1. **Why save both `final_pipeline.joblib` and `models/metadata.json`?**
   The `.joblib` bundle encapsulates all fitted preprocessing and model weights, while lightweight human-readable `metadata.json` exposes `feature_list`, `threshold`, `model_version`, and hold-out metrics for API schema alignment, health checks, and auditing without unpickling code.

2. **How did you prove your FastAPI `/predict` endpoint has zero train/serve skew?**
   `tests/test_api.py` sends 5 anonymized test-split applicants through `TestClient` `POST /predict` and asserts the returned probabilities match direct `final_pipeline.predict_proba()` outputs within `1e-6`.

3. **Why does the Streamlit dashboard use a 200-row sample instead of the full 1.3 GB DuckDB?**
   Cloud free tiers (like Streamlit Community Cloud) have strict memory and repo-size limits. Committing a `324 KB` anonymized sample of test-split applicants with precomputed top-5 SHAP attributions keeps the interactive dashboard fast and portable.

4. **Why separate `/predict` and `/explain` endpoints?**
   `/predict` runs fast tree scoring for high-throughput decisions, while `/explain` invokes `TreeExplainer` to compute exact SHAP feature attributions only when human analysts or adverse-action notices need reason codes.

5. **What does the threshold slider on the dashboard let a business stakeholder see?**
   Instead of picking an arbitrary `0.5` cutoff, stakeholders adjust the default-risk threshold (`t`) and cost ratio (`3x`, `5x`, `10x`) to see the live trade-off between approval volume, portfolio default rate, and expected loss per 1,000 applications.
