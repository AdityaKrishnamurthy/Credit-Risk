"""Cumulative feature-family ablation study using tuned LightGBM parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.split import DEFAULT_TEST_IDS_PATH
from src.evaluation.cv import (
    DEFAULT_FEATURES_PATH,
    RANDOM_SEED,
    CVResult,
    evaluate,
    load_train_features,
)
from src.features.build import classify_feature_family
from src.models.baselines import DEFAULT_RESULTS_PATH, get_feature_columns, prepare_feature_frame
from src.models.boosting import build_lgbm_pipeline, upsert_markdown_section
from src.models.tracking import DEFAULT_MLRUNS_DIR, log_cv_run
from src.models.train import DEFAULT_BEST_PARAMS_PATH

ABLATION_STAGES: list[tuple[str, tuple[str, ...]]] = [
    ("Application only", ("application",)),
    ("+ Bureau", ("application", "bureau")),
    ("+ Previous", ("application", "bureau", "previous")),
    ("+ Installments", ("application", "bureau", "previous", "installments")),
    ("+ POS & Credit Card (all)", ("application", "bureau", "previous", "installments", "pos_cc")),
]


def select_columns_for_families(all_cols: list[str], families: tuple[str, ...]) -> list[str]:
    """Return feature columns belonging to any family in families."""
    allowed = set(families)
    return [col for col in all_cols if classify_feature_family(col) in allowed]


def run_ablation(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """Run cumulative 5-fold CV ablation across SQL feature families."""
    if not best_params_path.is_file():
        raise FileNotFoundError(
            f"Best params not found at '{best_params_path}'. Run 'train.py --tune' first."
        )
    payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    params = dict(payload["params"])
    seed = int(payload.get("seed", RANDOM_SEED))

    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    y = train_df["TARGET"].to_numpy(dtype=int)
    all_cols = get_feature_columns(train_df, "all")
    X_all = prepare_feature_frame(train_df[all_cols])

    rows: list[dict[str, Any]] = []
    prev_roc: float | None = None
    prev_pr: float | None = None

    for stage_name, families in ABLATION_STAGES:
        cols = select_columns_for_families(all_cols, families)
        X_sub = X_all[cols]
        cv_res: CVResult = evaluate(
            lambda X_s=X_sub: build_lgbm_pipeline(X_s, params=params, random_state=seed),
            X_sub,
            y,
            n_splits=n_splits,
            random_state=seed,
        )
        log_cv_run(
            experiment_name="credit-risk-ablation",
            run_name=stage_name,
            feature_set="+".join(families),
            cv_result=cv_res,
            params={**params, "n_features": len(cols)},
            mlruns_dir=mlruns_dir,
        )

        roc_m, roc_s = cv_res.summary["roc_auc"]
        pr_m, pr_s = cv_res.summary["pr_auc"]
        br_m, br_s = cv_res.summary["brier"]
        d_roc = 0.0 if prev_roc is None else roc_m - prev_roc
        d_pr = 0.0 if prev_pr is None else pr_m - prev_pr
        prev_roc, prev_pr = roc_m, pr_m

        rows.append(
            {
                "stage": stage_name,
                "n_features": len(cols),
                "roc_mean": roc_m,
                "roc_std": roc_s,
                "delta_roc": d_roc,
                "pr_mean": pr_m,
                "pr_std": pr_s,
                "delta_pr": d_pr,
                "brier_mean": br_m,
                "brier_std": br_s,
            }
        )

    total_roc_lift = rows[-1]["roc_mean"] - rows[0]["roc_mean"]
    total_pr_lift = rows[-1]["pr_mean"] - rows[0]["pr_mean"]

    md_lines = [
        "## Feature Ablation Study (Plan 005)",
        "",
        "| Feature Set | Features | ROC-AUC | Δ ROC-AUC | PR-AUC | Δ PR-AUC | Brier |",
        "|---|---:|---|---:|---|---:|---|",
    ]
    for idx, r in enumerate(rows):
        d_roc_str = "—" if idx == 0 else f"{r['delta_roc']:+.4f}"
        d_pr_str = "—" if idx == 0 else f"{r['delta_pr']:+.4f}"
        md_lines.append(
            f"| {r['stage']} | {r['n_features']} | {r['roc_mean']:.4f} ± {r['roc_std']:.4f} | "
            f"{d_roc_str} | {r['pr_mean']:.4f} ± {r['pr_std']:.4f} | {d_pr_str} | "
            f"{r['brier_mean']:.4f} ± {r['brier_std']:.4f} |"
        )
    md_lines.extend(
        [
            "",
            f"Total SQL history feature lift over application-only: "
            f"**{total_roc_lift:+.4f} ROC-AUC** and **{total_pr_lift:+.4f} PR-AUC**.",
        ]
    )
    upsert_markdown_section(results_path, "Feature Ablation Study (Plan 005)", "\n".join(md_lines))
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for cumulative feature-family ablation."""
    parser = argparse.ArgumentParser(description="Run feature-family ablation study.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--best-params-path", type=Path, default=DEFAULT_BEST_PARAMS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    rows = run_ablation(
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        best_params_path=args.best_params_path,
        results_path=args.results_path,
        mlruns_dir=args.mlruns_dir,
    )
    for r in rows:
        print(
            f"{r['stage']:<28} cols={r['n_features']:>3} "
            f"ROC={r['roc_mean']:.4f} ({r['delta_roc']:+.4f}) "
            f"PR={r['pr_mean']:.4f} ({r['delta_pr']:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
