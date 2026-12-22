# Credit Risk Default Prediction

[Live dashboard](https://adityak-credit-risk.streamlit.app/) · [API docs](https://credit-risk-api-7zvy.onrender.com/docs) · [API health](https://credit-risk-api-7zvy.onrender.com/health) · [Screenshots](#screenshots)

An end-to-end, reproducible credit default scoring system built on the [Kaggle Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset: DuckDB SQL feature engineering across 7 relational tables, statistical EDA, leak-free 5-fold CV, Optuna-tuned LightGBM, cost-based underwriting thresholding, SHAP explainability, subgroup fairness auditing, and a containerized FastAPI + Streamlit interface.

The public dashboard uses 200 synthetic applicants scored by the saved model.
Their outcomes are simulated for the threshold controls. Reported hold-out
metrics are aggregate results from the original evaluation. To reproduce that
evaluation, download the source data directly from Kaggle after accepting its
competition rules. This is a portfolio demonstration for educational use.

> [!NOTE]
> **Portfolio / Demo Only:** This project uses historical lending data from one consumer finance institution and includes demographic fields (`CODE_GENDER`, age) audited in [docs/model_card.md](docs/model_card.md). It is **not** intended or compliant for real underwriting decisions.

## Screenshots

**Explore one applicant.** Select a synthetic profile and see which inputs contributed to its model score.

![Credit Risk synthetic applicant with SHAP risk drivers](docs/screenshots/applicant-explorer.jpg)

**Compare cutoff policies.** Change the approval threshold and cost ratio to see their effect on simulated loss.

![Credit Risk expected-cost curve and aggregate hold-out comparison](docs/screenshots/threshold-explorer.jpg)

Try lowering the cutoff toward 0.030 to see approval rates change on the
synthetic sample. The API and dashboard run on free hosts and may need a
moment to wake after inactivity.

## Pipeline Architecture

```mermaid
flowchart LR
    A["7 Kaggle CSVs (2.50 GB)"] --> B["DuckDB (home_credit.duckdb)"]
    B --> C["80/20 Stratified Split (test_ids.csv locked)"]
    B --> D["SQL Feature Pipeline (262 cols, window functions)"]
    C --> E["Leak-Free 5-Fold CV + Optuna + MLflow"]
    D --> E
    E --> F["Train-OOF Calibration & 5x Cost Cutoff (t=0.165)"]
    F --> G["Single Hold-Out Eval + SHAP + Fairness Audit"]
    G --> H["FastAPI (/predict, /explain) + Streamlit Dashboard"]
```

## Data & SQL Feature Engineering

- **Scale:** `307,511` training applications (`8.07%` default rate) joined cleanly to `58.1M` historical rows across `bureau` (1.72M), `bureau_balance` (27.30M), `previous_application` (1.67M), `pos_cash_balance` (10.00M), `installments_payments` (13.61M), and `credit_card_balance` (3.84M).
- **Zero-leakage split:** `61,503` hold-out test IDs (`8.0728%` default) were locked in `data/splits/test_ids.csv` prior to EDA and evaluated **once** at the end; all transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`) fit inside CV folds.
- **SQL window features (`sql/`):** `262` applicant-grain features including `DAYS_EMPLOYED = 365243` sentinel cleaning + binary flag, `ROW_NUMBER()` over trailing-12 installment lateness (`inst_last12_late_ratio`), trailing-12m bureau DPD share (`bb_dpd_share_12m_mean`), `LAG()` inter-loan spacing (`bur_mean_days_between_loans`), and `REGR_SLOPE()` credit-card utilisation trend (`cc_util_trend`). See [docs/features.md](docs/features.md).

## Model Validation & Hold-Out Results

| Model / Stage | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | 5-Fold CV Brier |
|---|---:|---:|---:|
| Majority class | `0.5000 ± 0.0000` | `0.0807 ± 0.0000` | `0.0807 ± 0.0000` |
| Logistic Regression (application only, 151 cols) | `0.7484 ± 0.0013` | `0.2245 ± 0.0032` | `0.2025 ± 0.0009` |
| Logistic Regression (all SQL features, 262 cols) | `0.7718 ± 0.0015` | `0.2521 ± 0.0040` | `0.1932 ± 0.0006` |
| LightGBM (default, 262 cols) | `0.7844 ± 0.0011` | `0.2762 ± 0.0039` | `0.0661 ± 0.0002` |
| XGBoost (default, 262 cols) | `0.7858 ± 0.0007` | `0.2762 ± 0.0040` | `0.0661 ± 0.0002` |
| **LightGBM (Optuna tuned, 262 cols)** | **`0.7896 ± 0.0009`** | **`0.2813 ± 0.0029`** | **`0.0658 ± 0.0002`** |

- **Locked Hold-Out Test Set (`n = 61,503`, 1,000 bootstrap resamples):**
  - **ROC-AUC:** **`0.7932`** (`95% CI: [0.7864, 0.8000]`)
  - **PR-AUC:** **`0.2962`** (`95% CI: [0.2839, 0.3094]`)
  - **Brier Score:** **`0.0652`** (`95% CI: [0.0637, 0.0667]`)
  - **Log Loss:** **`0.2343`** (`95% CI: [0.2299, 0.2390]`)

## Cumulative SQL Feature Ablation

Adding each relational history table monotonically improved 5-fold CV LightGBM performance—delivering **`+0.0217` ROC-AUC** and **`+0.0302` PR-AUC** over application features alone (`0.7679 → 0.7896` ROC-AUC; `0.2511 → 0.2813` PR-AUC):

![SQL Feature Ablation Curve](docs/figures/ablation_curve.png)

## Business Impact (Cost-Based Decision Threshold)

Under the assumption that approving a defaulting loan costs **5x** the margin lost from rejecting a good applicant, the cost-minimizing threshold chosen strictly on train out-of-fold predictions is **`p < 0.165`**:

| Hold-Out Policy (`n = 61,503`, 5x cost ratio) | Approval Rate | Approved Default Rate | Expected Cost / 1,000 | Savings vs Approve-All | Savings vs Rule |
|---|---:|---:|---:|---:|---:|
| Approve everyone | 100.00% | 8.07% | 403.6 | — | -11.4% |
| Simple rule (`EXT_SOURCE_MEAN >= 0.33`) | 87.41% | 6.05% | 362.4 | 10.2% | — |
| **LightGBM (`p < 0.165`)** | **87.18%** | **5.06%** | **312.2** | **22.7%** | **13.9%** |

Across cost ratios (`3x`, `5x`, `10x`), expected-loss savings vs approving everyone scale from **12.1%** (`3x`) to **22.7%** (`5x`) to **40.5%** (`10x`). See [docs/results.md](docs/results.md).

![Expected Cost vs Approval Threshold](docs/figures/results_cost_curve.png)

## Top Drivers & Fairness Diagnostic

Top global SHAP drivers (`TreeExplainer`, `n = 2,000`): `app_ext_source_mean` (`0.3528`), `CODE_GENDER` (`0.1243`), `prev_cnt_payment_mean` (`0.1111`), `app_credit_annuity_term` (`0.0986`), and the SQL window feature `inst_last12_late_ratio` (`0.0978`).

![Global Top SHAP Features](docs/figures/shap_bar.png)

- **Fairness & Calibration Check:** Subgroup calibration stays within `0.20 pp` across major age bands (`<30`, `30–50`, `>50`) and genders (`F`, `M`), but differing subgroup base rates (`11.30%` `<30` vs `5.87%` `>50`; `10.17%` `M` vs `6.99%` `F`) result in higher rejection rates and false-positive rejections for younger and male applicants at `t = 0.165`. Full audit in [docs/model_card.md](docs/model_card.md).

## Limitations

- Single lender and single historical macro window; no out-of-time validation or macroeconomic drift testing.
- `CODE_GENDER` (#2 SHAP driver) and age are included in the feature matrix and would need removal and proxy auditing prior to regulated credit use.
- Repayment history features are missing (`NULL`) for first-time applicants without prior Home Credit or bureau trades.

## Reproduce From a Clean Clone

1. **Prerequisites:** Install `uv` and configure Kaggle API credentials (`~/.kaggle/kaggle.json` or `~/.kaggle/access_token`), then accept the rules at `https://www.kaggle.com/competitions/home-credit-default-risk/rules`.
2. **Install & run the full pipeline:**
   ```bash
   uv sync --locked
   uv run python tasks.py data        # Download CSVs & load data/home_credit.duckdb
   uv run python tasks.py features    # Run sql/*.sql -> data/processed/features.parquet
   uv run python -m src.data.audit    # Optional data quality audit -> docs/data_audit.md
   uv run python -m src.data.split    # Lock 20% test_ids.csv (seed=42)
   uv run python -m src.models.baselines
   uv run python -m src.models.train --tune --trials 50
   uv run python -m src.models.ablation
   uv run python -m src.models.imbalance
   uv run python tasks.py evaluate    # Single hold-out eval -> models/final_pipeline.joblib
   uv run python -m src.evaluation.explain
   uv run python -m src.evaluation.fairness
   uv run python -m src.models.export
   ```
3. **Run unit tests & linter (no Kaggle data required):**
   ```bash
   uv run ruff check .
   uv run pytest -q
   ```

## Run Locally on Localhost

- **FastAPI inference & SHAP API (`http://127.0.0.1:8000/docs`):**
  ```bash
  uv run uvicorn api.main:app --reload --port 8000
  ```
  Or via Docker:
  ```bash
  docker build -t credit-risk-api .
  docker run -p 8000:8000 credit-risk-api
  ```
- **Streamlit interactive dashboard (`http://localhost:8501`):**
  ```bash
  uv run streamlit run dashboard/app.py
  ```
