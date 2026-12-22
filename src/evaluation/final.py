"""Single-pass final hold-out evaluation, calibration, and cost-threshold analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.data.split import DEFAULT_TEST_IDS_PATH, assert_no_test_ids, load_test_ids
from src.evaluation.business import (
    compare_policies,
    compute_expected_cost_per_1k,
    find_optimal_ext_source_cutoff,
    find_optimal_threshold,
)
from src.evaluation.calibration import (
    bootstrap_metrics_ci,
    fit_calibrated_model_from_oof,
    select_calibration_on_train_oof,
)
from src.evaluation.cv import DEFAULT_FEATURES_PATH, RANDOM_SEED, evaluate
from src.evaluation.metrics import compute_classification_metrics
from src.models.baselines import DEFAULT_RESULTS_PATH, get_feature_columns, prepare_feature_frame
from src.models.boosting import build_lgbm_pipeline, upsert_markdown_section
from src.models.tracking import DEFAULT_MLRUNS_DIR, configure_mlflow, get_git_commit
from src.models.train import DEFAULT_BEST_PARAMS_PATH

matplotlib.use("Agg")

DEFAULT_MODEL_PATH = Path("models/final_pipeline.joblib")
DEFAULT_METRICS_JSON_PATH = Path("models/final_metrics.json")
DEFAULT_HOLDOUT_PREDS_PATH = Path("data/processed/holdout_predictions.parquet")
DEFAULT_FIGURES_DIR = Path("docs/figures")
COST_RATIOS = (3.0, 5.0, 10.0)


def _plot_roc_pr(y_test: np.ndarray, p_final: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_test, p_final)
    prec, rec, _ = precision_recall_curve(y_test, p_final)
    roc_auc_val = auc(fpr, tpr)
    pr_auc_val = compute_classification_metrics(y_test, p_final)["pr_auc"]
    base_rate = float(np.mean(y_test))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(fpr, tpr, linewidth=2, color="#4C72B0", label=f"LightGBM (AUC = {roc_auc_val:.4f})")
    ax1.plot([0, 1], [0, 1], "--", color="#888888", label="Random (0.5000)")
    ax1.set_title("Hold-Out ROC Curve")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")

    ax2.plot(rec, prec, linewidth=2, color="#C44E52", label=f"LightGBM (PR-AUC = {pr_auc_val:.4f})")
    ax2.axhline(base_rate, linestyle="--", color="#888888", label=f"Baseline ({base_rate:.4f})")
    ax2.set_title("Hold-Out Precision-Recall Curve")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_calibration(
    y_test: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    chosen_method: str,
    out_path: Path,
) -> None:
    raw_brier = compute_classification_metrics(y_test, p_raw)["brier"]
    cal_brier = compute_classification_metrics(y_test, p_cal)["brier"]
    f_raw, m_raw = calibration_curve(y_test, p_raw, n_bins=10, strategy="quantile")
    f_cal, m_cal = calibration_curve(y_test, p_cal, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.plot([0, 1], [0, 1], "--", color="#888888", label="Perfectly calibrated")
    ax.plot(m_raw, f_raw, "o-", color="#4C72B0", label=f"Uncalibrated (Brier={raw_brier:.4f})")
    if chosen_method != "none":
        ax.plot(
            m_cal,
            f_cal,
            "s-",
            color="#55A868",
            label=f"Calibrated ({chosen_method}, Brier={cal_brier:.4f})",
        )
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 0.55)
    ax.set_title("Hold-Out Reliability Curve (10 Quantile Bins)")
    ax.set_xlabel("Mean Predicted Default Probability")
    ax.set_ylabel("Observed Default Fraction")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cost_curve(
    y_test: np.ndarray,
    p_final: np.ndarray,
    chosen_threshold: float,
    approve_all_cost: float,
    out_path: Path,
) -> None:
    grid = np.linspace(0.02, 0.45, 87)
    costs = [
        compute_expected_cost_per_1k(y_test, p_final < t, cost_ratio=5.0)[0] for t in grid
    ]
    chosen_cost, _, _ = compute_expected_cost_per_1k(
        y_test, p_final < chosen_threshold, cost_ratio=5.0
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, costs, linewidth=2, color="#4C72B0", label="Model threshold cost")
    ax.axhline(
        approve_all_cost,
        linestyle="--",
        color="#C44E52",
        label=f"Approve all ({approve_all_cost:.1f}/1k)",
    )
    ax.scatter([chosen_threshold], [chosen_cost], color="#55A868", zorder=5, s=70)
    ax.annotate(
        f"Train-selected t={chosen_threshold:.3f}\n({chosen_cost:.1f}/1k)",
        xy=(chosen_threshold, chosen_cost),
        xytext=(chosen_threshold + 0.04, chosen_cost + 25),
        arrowprops={"arrowstyle": "->", "color": "#55A868"},
    )
    ax.set_title("Expected Lending Cost vs Approval Threshold (5x Default/Rejection Ratio)")
    ax.set_xlabel("Approval Cutoff (Approve if P(default) < t)")
    ax.set_ylabel("Expected Cost per 1,000 Applicants")
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_final_evaluation(
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    best_params_path: Path = DEFAULT_BEST_PARAMS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON_PATH,
    holdout_preds_path: Path = DEFAULT_HOLDOUT_PREDS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    n_splits: int = 5,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Fit on full train, choose calibration & thresholds on train OOF, evaluate hold-out once."""
    if not best_params_path.is_file():
        raise FileNotFoundError(f"Best params not found at '{best_params_path}'.")

    params_payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    params = dict(params_payload["params"])
    seed = int(params_payload.get("seed", RANDOM_SEED))

    full_df = pd.read_parquet(features_path)
    test_ids = load_test_ids(test_ids_path)
    is_test = full_df["SK_ID_CURR"].astype(int).isin(test_ids)
    train_df = full_df.loc[~is_test].reset_index(drop=True)
    test_df = full_df.loc[is_test].reset_index(drop=True)
    assert_no_test_ids(train_df, test_ids_path=test_ids_path)

    feature_cols = get_feature_columns(train_df, "all")
    X_train = prepare_feature_frame(train_df[feature_cols])
    y_train = train_df["TARGET"].to_numpy(dtype=int)

    # 1. Train-only OOF predictions for calibration selection and threshold optimization
    cv_res = evaluate(
        lambda: build_lgbm_pipeline(X_train, params=params, random_state=seed),
        X_train,
        y_train,
        n_splits=n_splits,
        random_state=seed,
    )
    cal_sel = select_calibration_on_train_oof(
        y_train, cv_res.oof_preds, n_splits=n_splits, random_state=seed
    )

    ext_train = (
        train_df["app_ext_source_mean"].to_numpy(dtype=float)
        if "app_ext_source_mean" in train_df.columns
        else np.full(len(train_df), 0.5)
    )
    thresholds_by_ratio: dict[float, float] = {}
    ext_cutoffs_by_ratio: dict[float, float] = {}
    for ratio in COST_RATIOS:
        t_opt, _ = find_optimal_threshold(y_train, cal_sel.oof_calibrated, cost_ratio=ratio)
        thresholds_by_ratio[ratio] = t_opt
        ext_cutoffs_by_ratio[ratio] = find_optimal_ext_source_cutoff(
            y_train, ext_train, cost_ratio=ratio
        )

    # 2. Fit base pipeline on full train split and apply chosen train-OOF calibrator
    base_pipeline = build_lgbm_pipeline(X_train, params=params, random_state=seed)
    base_pipeline.fit(X_train, y_train)
    final_model = fit_calibrated_model_from_oof(
        base_pipeline, y_train, cal_sel.oof_raw, method=cal_sel.chosen_method
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    # 3. Single hold-out evaluation pass
    X_test = prepare_feature_frame(test_df[feature_cols])
    y_test = test_df["TARGET"].to_numpy(dtype=int)
    p_test_raw = np.clip(base_pipeline.predict_proba(X_test)[:, 1], 1e-15, 1.0 - 1e-15)
    p_test_final = np.clip(final_model.predict_proba(X_test)[:, 1], 1e-15, 1.0 - 1e-15)

    holdout_raw_metrics = compute_classification_metrics(y_test, p_test_raw)
    holdout_ci = bootstrap_metrics_ci(
        y_test, p_test_final, n_resamples=n_bootstrap, random_state=seed
    )

    ext_test = (
        test_df["app_ext_source_mean"].to_numpy(dtype=float)
        if "app_ext_source_mean" in test_df.columns
        else np.full(len(test_df), 0.5)
    )

    policies_5x = compare_policies(
        y_test,
        p_test_final,
        ext_test,
        threshold=thresholds_by_ratio[5.0],
        ext_cutoff=ext_cutoffs_by_ratio[5.0],
        cost_ratio=5.0,
    )
    sensitivity_rows = []
    for ratio in COST_RATIOS:
        pols = compare_policies(
            y_test,
            p_test_final,
            ext_test,
            threshold=thresholds_by_ratio[ratio],
            ext_cutoff=ext_cutoffs_by_ratio[ratio],
            cost_ratio=ratio,
        )
        sensitivity_rows.append(
            {
                "cost_ratio": ratio,
                "threshold": thresholds_by_ratio[ratio],
                "ext_cutoff": ext_cutoffs_by_ratio[ratio],
                "approve_all_cost_per_1k": pols[0].expected_cost_per_1k,
                "rule_cost_per_1k": pols[1].expected_cost_per_1k,
                "model_cost_per_1k": pols[2].expected_cost_per_1k,
                "approval_rate": pols[2].approval_rate,
                "default_rate_approved": pols[2].default_rate_approved,
                "reduction_vs_approve_all_pct": pols[2].cost_reduction_vs_approve_all_pct,
                "reduction_vs_rule_pct": pols[2].cost_reduction_vs_rule_pct,
            }
        )

    # Save hold-out predictions for Plan 007 / 008 without touching test labels again
    holdout_out = pd.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"].astype(int),
            "TARGET": y_test,
            "prob_raw": p_test_raw,
            "prob_final": p_test_final,
        }
    )
    for extra_col in ("CODE_GENDER", "app_age_years", "app_ext_source_mean"):
        if extra_col in test_df.columns:
            holdout_out[extra_col] = test_df[extra_col]
    holdout_preds_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_out.to_parquet(holdout_preds_path, index=False)

    # Generate evaluation plots
    _plot_roc_pr(y_test, p_test_final, figures_dir / "results_roc_pr.png")
    _plot_calibration(
        y_test,
        p_test_raw,
        p_test_final,
        cal_sel.chosen_method,
        figures_dir / "results_calibration.png",
    )
    _plot_cost_curve(
        y_test,
        p_test_final,
        thresholds_by_ratio[5.0],
        policies_5x[0].expected_cost_per_1k,
        figures_dir / "results_cost_curve.png",
    )

    summary_payload: dict[str, Any] = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features": len(feature_cols),
        "git_commit": get_git_commit(),
        "calibration": {
            "chosen_method": cal_sel.chosen_method,
            "train_oof_raw_brier": cal_sel.raw_brier,
            "train_oof_sigmoid_brier": cal_sel.sigmoid_brier,
            "train_oof_isotonic_brier": cal_sel.isotonic_brier,
            "holdout_raw_brier": holdout_raw_metrics["brier"],
            "holdout_final_brier": holdout_ci["brier"][0],
        },
        "holdout_metrics_ci95": {
            k: {"estimate": v[0], "ci_low": v[1], "ci_high": v[2]} for k, v in holdout_ci.items()
        },
        "chosen_threshold_5x": thresholds_by_ratio[5.0],
        "policies_5x": [
            {
                "policy": p.policy_name,
                "threshold": p.threshold,
                "approval_rate": p.approval_rate,
                "default_rate_approved": p.default_rate_approved,
                "expected_cost_per_1k": p.expected_cost_per_1k,
                "reduction_vs_approve_all_pct": p.cost_reduction_vs_approve_all_pct,
                "reduction_vs_rule_pct": p.cost_reduction_vs_rule_pct,
            }
            for p in policies_5x
        ],
        "sensitivity": sensitivity_rows,
    }
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Log final hold-out run to MLflow
    import mlflow

    configure_mlflow(mlruns_dir)
    mlflow.set_experiment("credit-risk-final")
    with mlflow.start_run(run_name="holdout-final"):
        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.log_params(
            {
                "calibration_method": cal_sel.chosen_method,
                "threshold_5x": thresholds_by_ratio[5.0],
                "n_train": len(train_df),
                "n_test": len(test_df),
            }
        )
        mlflow.log_metrics({f"holdout_{k}": v[0] for k, v in holdout_ci.items()})

    _write_holdout_markdown(results_path, summary_payload)
    return summary_payload


def _write_holdout_markdown(results_path: Path, payload: dict[str, Any]) -> None:
    ci = payload["holdout_metrics_ci95"]
    cal = payload["calibration"]
    lines = [
        f"## Hold-Out Test Evaluation (Plan 006, n = {payload['n_test']:,})",
        "",
        "| Metric | Hold-Out Estimate | 95% Bootstrap CI (1,000 resamples) |",
        "|---|---:|---|",
        f"| ROC-AUC | {ci['roc_auc']['estimate']:.4f} | "
        f"[{ci['roc_auc']['ci_low']:.4f}, {ci['roc_auc']['ci_high']:.4f}] |",
        f"| PR-AUC | {ci['pr_auc']['estimate']:.4f} | "
        f"[{ci['pr_auc']['ci_low']:.4f}, {ci['pr_auc']['ci_high']:.4f}] |",
        f"| Brier score | {ci['brier']['estimate']:.4f} | "
        f"[{ci['brier']['ci_low']:.4f}, {ci['brier']['ci_high']:.4f}] |",
        f"| Log loss | {ci['log_loss']['estimate']:.4f} | "
        f"[{ci['log_loss']['ci_low']:.4f}, {ci['log_loss']['ci_high']:.4f}] |",
        "",
        "### Probability Calibration (Selected on Train OOF Only)",
        "",
        f"- Train OOF Brier: raw `{cal['train_oof_raw_brier']:.5f}` · "
        f"sigmoid `{cal['train_oof_sigmoid_brier']:.5f}` · "
        f"isotonic `{cal['train_oof_isotonic_brier']:.5f}` → "
        f"selected **`{cal['chosen_method']}`**",
        f"- Hold-out Brier: raw `{cal['holdout_raw_brier']:.5f}` → "
        f"final `{cal['holdout_final_brier']:.5f}`",
        "",
        "### Policy Comparison at 5x Missed-Default Cost Ratio",
        "",
        "| Policy | Approval Rate | Default Rate (Approved) | Cost / 1,000 "
        "| vs Approve All | vs Simple Rule |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in payload["policies_5x"]:
        lines.append(
            f"| {p['policy']} | {p['approval_rate']:.2%} | {p['default_rate_approved']:.2%} | "
            f"{p['expected_cost_per_1k']:.1f} | {p['reduction_vs_approve_all_pct']:.1f}% | "
            f"{p['reduction_vs_rule_pct']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "### Cost-Ratio Sensitivity (3x, 5x, 10x)",
            "",
            "| Cost Ratio | Train-Selected Cutoff | Approval Rate | Default Rate (Approved) | "
            "Model Cost / 1,000 | Approve-All Cost / 1,000 | Reduction vs Approve All "
            "| Reduction vs Rule |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["sensitivity"]:
        lines.append(
            f"| {row['cost_ratio']:.0f}x | {row['threshold']:.3f} | "
            f"{row['approval_rate']:.2%} | {row['default_rate_approved']:.2%} | "
            f"{row['model_cost_per_1k']:.1f} | {row['approve_all_cost_per_1k']:.1f} | "
            f"{row['reduction_vs_approve_all_pct']:.1f}% | {row['reduction_vs_rule_pct']:.1f}% |"
        )

    upsert_markdown_section(
        results_path,
        f"Hold-Out Test Evaluation (Plan 006, n = {payload['n_test']:,})",
        "\n".join(lines),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for final hold-out evaluation."""
    parser = argparse.ArgumentParser(description="Run single-pass final hold-out evaluation.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--best-params-path", type=Path, default=DEFAULT_BEST_PARAMS_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-json-path", type=Path, default=DEFAULT_METRICS_JSON_PATH)
    parser.add_argument("--holdout-preds-path", type=Path, default=DEFAULT_HOLDOUT_PREDS_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    args = parser.parse_args(argv)

    payload = run_final_evaluation(
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        best_params_path=args.best_params_path,
        model_path=args.model_path,
        metrics_json_path=args.metrics_json_path,
        holdout_preds_path=args.holdout_preds_path,
        results_path=args.results_path,
        figures_dir=args.figures_dir,
        mlruns_dir=args.mlruns_dir,
    )
    ci = payload["holdout_metrics_ci95"]
    print(
        f"Hold-out ROC-AUC={ci['roc_auc']['estimate']:.4f} "
        f"[{ci['roc_auc']['ci_low']:.4f}, {ci['roc_auc']['ci_high']:.4f}], "
        f"PR-AUC={ci['pr_auc']['estimate']:.4f}, "
        f"Brier={ci['brier']['estimate']:.4f}, "
        f"threshold_5x={payload['chosen_threshold_5x']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
