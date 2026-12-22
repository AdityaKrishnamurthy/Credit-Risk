# Resume Bullets (Verified Numbers Only)

- **End-to-End Credit Default Prediction (`Python`, `DuckDB SQL`, `LightGBM`, `Optuna`, `SHAP`, `FastAPI`, `Streamlit`):**
  - Engineered **262** applicant-grain credit risk features across **7 relational tables** (**58.1M** historical rows) using DuckDB SQL window functions (`ROW_NUMBER`, `LAG`, `REGR_SLOPE`), improving 5-fold CV ROC-AUC by **+0.0217** (`0.7679 → 0.7896`) and PR-AUC by **+0.0302** (`0.2511 → 0.2813`) over application-only features.
  - Tuned LightGBM with 50-trial Optuna CV (`MLflow`-tracked, leak-free per-fold preprocessing) and evaluated once on a locked **61,503**-applicant hold-out split, achieving **0.7932 ROC-AUC** (`95% CI [0.7864, 0.8000]`), **0.2962 PR-AUC**, and **0.0652 Brier score**.
  - Optimized a cost-based approval cutoff (`p < 0.165`) on train out-of-fold predictions assuming a **5x** missed-default cost ratio, reducing expected credit loss by **22.7%** vs approving all applicants and **13.9%** vs an external-score baseline while preserving an **87.2%** approval rate, and deployed `/predict` & `/explain` (`FastAPI` + Docker) alongside a `Streamlit` SHAP & threshold explorer.
