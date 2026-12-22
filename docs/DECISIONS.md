# Decisions Log

| Date | Decision | Alternatives considered | Reason |
|---|---|---|---|
| 2026-12-06 | Use `uv` with pinned Python 3.12 (`pyproject.toml` + `uv.lock`) | `pip` + `requirements.txt`, Conda | Fast deterministic resolution and lockfile reproducibility across Windows and Linux CI |
| 2026-12-06 | Provide both `Makefile` and `tasks.py` with identical targets | `Makefile` only | Windows environments often lack GNU `make`; `tasks.py` guarantees cross-platform execution via `uv run python tasks.py <target>` |
| 2026-12-06 | Store raw CSVs in DuckDB (`data/home_credit.duckdb`) without committing raw data | Loading 7 multi-million-row CSVs repeatedly in pandas | In-process SQL over Parquet/DuckDB avoids memory spikes and keeps raw data out of Git |
| 2026-12-06 | Lock an 80/20 stratified hold-out split (`RANDOM_SEED = 42`) in `data/splits/test_ids.csv` | Random unstratified split or K-fold only | Preserves the ~8.07% default rate and keeps an untouched test set for final unbiased evaluation in Plan 006 |
| 2026-12-06 | Pre-aggregate each relational table to `SK_ID_CURR` in ordered DuckDB `.sql` files and save ZSTD Parquet (`262` features) | Ad-hoc pandas merges or wide join before aggregation | Prevents Cartesian row explosion across 67M+ child rows and keeps SQL modular and testable on synthetic DuckDB fixtures |
| 2026-12-07 | Keep unweighted Optuna-tuned LightGBM (no `scale_pos_weight`, no XGBoost blend) | `scale_pos_weight=11.39` or 50/50 LightGBM+XGBoost blend | Unweighted LightGBM scored highest CV ROC-AUC (`0.7896` vs `0.7879` weighted and `0.7893` blend) and preserved calibrated Brier (`0.0658` vs `0.1710` weighted) |
| 2026-12-07 | Keep uncalibrated LightGBM probabilities (`none`) and 5x cost threshold `p < 0.165` chosen on train OOF | Platt (`sigmoid`) or `isotonic` post-hoc calibration | Raw LightGBM train OOF Brier (`0.06584`) already matched/beat Platt and Isotonic, and `p < 0.165` cuts expected loss by `22.7%` vs approve-all |
| 2026-12-07 | Commit a 324 KB anonymized 200-row hold-out sample with precomputed top-5 SHAP in `dashboard/data/sample_applicants.parquet` | Loading full 94 MB Parquet or 1.3 GB DuckDB in Streamlit | Enables portable, fast Streamlit serving and interactive SHAP waterfalls without shipping raw/large datasets in Git |
