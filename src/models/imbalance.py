"""Compare class-imbalance weighting and optional LightGBM + XGBoost ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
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
from src.models.boosting import build_lgbm_pipeline, build_xgb_pipeline, upsert_markdown_section
from src.models.tracking import DEFAULT_MLRUNS_DIR, log_cv_run
from src.models.train import DEFAULT_BEST_PARAMS_PATH


def compare_imbalance_and_blend(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
    xgb_estimators: int = 500,
) -> dict[str, Any]:
    """Compare unweighted vs scale_pos_weight LightGBM and OOF blend with XGBoost."""
    if not best_params_path.is_file():
        raise FileNotFoundError(
            f"Best params not found at '{best_params_path}'. Run 'train.py --tune' first."
        )
    payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    params = dict(payload["params"])
    seed = int(payload.get("seed", RANDOM_SEED))

    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)
    cols = get_feature_columns(train_df, "all")
    X = prepare_feature_frame(train_df[cols])

    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    pos_weight = float(neg_count / pos_count)

    unweighted_res = evaluate(
        lambda: build_lgbm_pipeline(X, params=params, random_state=seed),
        X,
        y,
        n_splits=n_splits,
        random_state=seed,
    )
    weighted_params = {**params, "scale_pos_weight": pos_weight}
    weighted_res = evaluate(
        lambda: build_lgbm_pipeline(X, params=weighted_params, random_state=seed),
        X,
        y,
        n_splits=n_splits,
        random_state=seed,
    )
    log_cv_run(
        experiment_name="credit-risk-boosting",
        run_name="lightgbm-scale-pos-weight",
        feature_set="all_sql",
        cv_result=weighted_res,
        params=weighted_params,
        mlruns_dir=mlruns_dir,
    )

    xgb_res = evaluate(
        lambda: build_xgb_pipeline(
            X,
            params={"n_estimators": xgb_estimators, "learning_rate": 0.05, "max_depth": 5},
            random_state=seed,
        ),
        X,
        y,
        n_splits=n_splits,
        random_state=seed,
    )

    blend_oof = 0.5 * unweighted_res.oof_preds + 0.5 * xgb_res.oof_preds
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    blend_folds = []
    for fold_idx, (_, val_idx) in enumerate(skf.split(X, y)):
        m = compute_classification_metrics(y[val_idx], blend_oof[val_idx])
        m["fold"] = float(fold_idx)
        blend_folds.append(m)
    blend_summary = {
        k: (
            float(np.mean([fm[k] for fm in blend_folds])),
            float(np.std([fm[k] for fm in blend_folds])),
        )
        for k in ("roc_auc", "pr_auc", "brier", "log_loss")
    }
    blend_res = CVResult(fold_metrics=blend_folds, summary=blend_summary, oof_preds=blend_oof)

    keep_blend = blend_res.summary["roc_auc"][0] > unweighted_res.summary["roc_auc"][0]
    payload["use_scale_pos_weight"] = False
    payload["use_xgb_blend"] = keep_blend
    payload["xgb_params"] = {
        "n_estimators": xgb_estimators,
        "learning_rate": 0.05,
        "max_depth": 5,
    }
    payload["blend_cv_roc_auc_mean"] = blend_res.summary["roc_auc"][0]
    best_params_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "## Imbalance & Ensemble Comparison (Plan 005)",
        "",
        "| Variant | ROC-AUC | PR-AUC | Brier | Log Loss |",
        "|---|---|---|---|---|",
        unweighted_res.format_row("Tuned LightGBM (unweighted)"),
        weighted_res.format_row(f"Tuned LightGBM (scale_pos_weight={pos_weight:.2f})"),
        xgb_res.format_row(f"XGBoost (max_depth=5, n={xgb_estimators})"),
        blend_res.format_row("50/50 LightGBM + XGBoost OOF Blend"),
        "",
        f"Blend kept for final evaluation: **{'Yes' if keep_blend else 'No'}** "
        f"(blend ROC-AUC `{blend_res.summary['roc_auc'][0]:.4f}` vs LightGBM "
        f"`{unweighted_res.summary['roc_auc'][0]:.4f}`).",
    ]
    upsert_markdown_section(
        results_path, "Imbalance & Ensemble Comparison (Plan 005)", "\n".join(lines)
    )

    return {
        "unweighted": unweighted_res,
        "weighted": weighted_res,
        "xgb": xgb_res,
        "blend": blend_res,
        "keep_blend": keep_blend,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for imbalance strategy and ensemble comparison."""
    parser = argparse.ArgumentParser(description="Compare imbalance strategies and OOF blend.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--best-params-path", type=Path, default=DEFAULT_BEST_PARAMS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    out = compare_imbalance_and_blend(
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        best_params_path=args.best_params_path,
        results_path=args.results_path,
        mlruns_dir=args.mlruns_dir,
    )
    print(out["unweighted"].format_row("Unweighted"))
    print(out["weighted"].format_row("Weighted"))
    print(out["blend"].format_row("Blend"))
    print("Keep blend:", out["keep_blend"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
