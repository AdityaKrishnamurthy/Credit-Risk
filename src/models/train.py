"""Optuna hyperparameter tuning and reproducible LightGBM training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold

from src.data.split import DEFAULT_TEST_IDS_PATH
from src.evaluation.cv import (
    DEFAULT_FEATURES_PATH,
    RANDOM_SEED,
    CVResult,
    evaluate,
    load_train_features,
)
from src.evaluation.metrics import compute_classification_metrics
from src.models.baselines import DEFAULT_RESULTS_PATH, get_feature_columns, prepare_feature_frame
from src.models.boosting import (
    build_lgbm_pipeline,
    build_tree_preprocessor,
    upsert_markdown_section,
)
from src.models.tracking import DEFAULT_MLRUNS_DIR, log_cv_run

DEFAULT_BEST_PARAMS_PATH = Path("models/best_params.json")


def tune_lgbm_optuna(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_trials: int = 50,
    n_splits: int = 5,
    tune_splits: int = 3,
    max_estimators: int = 800,
    early_stopping_rounds: int = 40,
    random_state: int = RANDOM_SEED,
) -> tuple[dict[str, Any], CVResult]:
    """Tune LightGBM inside stratified CV with early stopping and save best_params.json."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)
    cols = get_feature_columns(train_df, "all")
    X = prepare_feature_frame(train_df[cols])

    # Pre-fit preprocessor strictly on each tuning fold's training rows once.
    skf = StratifiedKFold(n_splits=tune_splits, shuffle=True, random_state=random_state)
    fold_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in skf.split(X, y):
        prep = build_tree_preprocessor(X)
        X_tr = prep.fit_transform(X.iloc[train_idx]).to_numpy(dtype=np.float32)
        X_va = prep.transform(X.iloc[val_idx]).to_numpy(dtype=np.float32)
        fold_arrays.append((X_tr, y[train_idx], X_va, y[val_idx]))

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": max_estimators,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 220),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "force_col_wise": True,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }

        fold_metrics: list[dict[str, float]] = []
        best_iters: list[int] = []
        oof_dummy = np.zeros(len(y), dtype=float)

        for X_tr, y_tr, X_va, y_va in fold_arrays:
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                eval_X=X_va,
                eval_y=y_va,
                eval_metric="auc",
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            probs = model.predict_proba(X_va)[:, 1]
            fold_metrics.append(compute_classification_metrics(y_va, probs))
            best_iters.append(int(model.best_iteration_ or max_estimators))

        summary = {
            m: (
                float(np.mean([fm[m] for fm in fold_metrics])),
                float(np.std([fm[m] for fm in fold_metrics])),
            )
            for m in ("roc_auc", "pr_auc", "brier", "log_loss")
        }
        mean_iter = int(round(float(np.mean(best_iters))))
        trial.set_user_attr("mean_best_iteration", mean_iter)

        log_cv_run(
            experiment_name="credit-risk-optuna",
            run_name=f"trial-{trial.number:03d}",
            feature_set="all_sql",
            cv_result=CVResult(fold_metrics=fold_metrics, summary=summary, oof_preds=oof_dummy),
            params={**params, "mean_best_iteration": mean_iter, "trial": trial.number},
            mlruns_dir=mlruns_dir,
        )
        return summary["roc_auc"][0]

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    best_params: dict[str, Any] = {
        **best_trial.params,
        "subsample_freq": 1,
        "force_col_wise": True,
        "n_estimators": int(best_trial.user_attrs["mean_best_iteration"]),
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }

    # Re-evaluate via full sklearn Pipeline CV harness to confirm exact pipeline score.
    cv_res = evaluate(
        lambda: build_lgbm_pipeline(X, params=best_params, random_state=random_state),
        X,
        y,
        n_splits=n_splits,
        random_state=random_state,
    )
    log_cv_run(
        experiment_name="credit-risk-boosting",
        run_name="lightgbm-tuned",
        feature_set="all_sql",
        cv_result=cv_res,
        params=best_params,
        mlruns_dir=mlruns_dir,
    )

    payload = {
        "model": "LGBMClassifier",
        "seed": random_state,
        "n_trials": n_trials,
        "n_features": len(cols),
        "params": best_params,
        "cv_metrics": {
            k: {"mean": v[0], "std": v[1]} for k, v in cv_res.summary.items()
        },
    }
    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    best_params_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _append_tuned_row_to_results(results_path, len(cols), cv_res)
    return payload, cv_res


def evaluate_saved_best_params(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
) -> CVResult:
    """Re-run 5-fold CV using saved models/best_params.json to verify reproducibility."""
    if not best_params_path.is_file():
        raise FileNotFoundError(
            f"Saved parameters not found at '{best_params_path}'. Run with --tune first."
        )
    payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    params = dict(payload["params"])
    seed = int(payload.get("seed", RANDOM_SEED))

    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)
    cols = get_feature_columns(train_df, "all")
    X = prepare_feature_frame(train_df[cols])

    cv_res = evaluate(
        lambda: build_lgbm_pipeline(X, params=params, random_state=seed),
        X,
        y,
        n_splits=n_splits,
        random_state=seed,
    )
    log_cv_run(
        experiment_name="credit-risk-boosting",
        run_name="lightgbm-tuned-verify",
        feature_set="all_sql",
        cv_result=cv_res,
        params=params,
        mlruns_dir=mlruns_dir,
    )
    return cv_res


def _append_tuned_row_to_results(results_path: Path, n_cols: int, cv_res: CVResult) -> None:
    """Insert or update Tuned LightGBM row inside the Gradient Boosting section."""
    label = f"LightGBM (Optuna tuned, {n_cols} cols)"
    new_row = cv_res.format_row(label)
    if results_path.is_file():
        text = results_path.read_text(encoding="utf-8")
        lines = [line for line in text.splitlines() if not line.startswith(f"| {label} |")]
        idx = next(
            (i for i, line in enumerate(lines) if line.startswith("| XGBoost (default")),
            None,
        )
        if idx is not None:
            lines.insert(idx + 1, new_row)
            results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return

    section = "\n".join(
        [
            "## Gradient Boosting Models (Plan 005)",
            "",
            "| Model | ROC-AUC | PR-AUC | Brier | Log Loss |",
            "|---|---|---|---|---|",
            new_row,
        ]
    )
    upsert_markdown_section(results_path, "Gradient Boosting Models (Plan 005)", section)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Optuna LightGBM tuning and reproducible re-evaluation."""
    parser = argparse.ArgumentParser(description="Tune or evaluate LightGBM with Optuna.")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning.")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--best-params-path", type=Path, default=DEFAULT_BEST_PARAMS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    if args.tune:
        payload, cv_res = tune_lgbm_optuna(
            features_path=args.features_path,
            test_ids_path=args.test_ids_path,
            best_params_path=args.best_params_path,
            results_path=args.results_path,
            mlruns_dir=args.mlruns_dir,
            n_trials=args.trials,
        )
        print(f"Saved best params to {args.best_params_path}: {payload['params']}")
        print(cv_res.format_row(f"LightGBM (Optuna tuned, {payload['n_features']} cols)"))
    else:
        cv_res = evaluate_saved_best_params(
            features_path=args.features_path,
            test_ids_path=args.test_ids_path,
            best_params_path=args.best_params_path,
            mlruns_dir=args.mlruns_dir,
        )
        print(cv_res.format_row("LightGBM (Optuna tuned, verified)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
