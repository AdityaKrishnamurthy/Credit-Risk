"""Global and local SHAP explanations for the final LightGBM credit risk model."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data.split import DEFAULT_TEST_IDS_PATH
from src.evaluation.cv import DEFAULT_FEATURES_PATH, RANDOM_SEED, load_train_features
from src.evaluation.final import DEFAULT_FIGURES_DIR, DEFAULT_MODEL_PATH
from src.models.baselines import get_feature_columns, prepare_feature_frame

matplotlib.use("Agg")

DEFAULT_SHAP_SUMMARY_PATH = Path("models/shap_top_features.json")


def unwrap_pipeline(model: Any) -> tuple[Any, Any]:
    """Return (preprocessor, LGBMClassifier) from a pipeline or CalibratedRiskModel."""
    base = model.base_pipeline if hasattr(model, "base_pipeline") else model
    return base.named_steps["prep"], base.named_steps["clf"]


def _extract_positive_shap(
    shap_values: Any, expected_value: Any
) -> tuple[np.ndarray, float]:
    """Normalize TreeExplainer output across shap versions to (2D array, float base)."""
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base = float(ev_arr[-1])
    else:
        base = float(expected_value)
    return sv, base


def build_tree_explainer(model: Any) -> tuple[Any, shap.TreeExplainer, list[str]]:
    """Build a TreeExplainer on the underlying tree classifier and return feature names."""
    prep, clf = unwrap_pipeline(model)
    explainer = shap.TreeExplainer(clf)
    feature_names = list(clf.feature_name_) if hasattr(clf, "feature_name_") else []
    return prep, explainer, feature_names


def explain_applicant(
    model: Any,
    applicant_df: pd.DataFrame,
    top_k: int = 5,
    explainer_bundle: tuple[Any, shap.TreeExplainer, list[str]] | None = None,
) -> dict[str, Any]:
    """Return base logit, SHAP sum, and top-k signed feature contributions for 1 row."""
    if len(applicant_df) != 1:
        raise ValueError(f"Expected 1 applicant row, got {len(applicant_df)}.")

    prep, explainer, clf_features = (
        explainer_bundle if explainer_bundle is not None else build_tree_explainer(model)
    )
    input_cols = list(prep.feature_names_in_) if hasattr(prep, "feature_names_in_") else list(
        applicant_df.columns
    )
    X_in = prepare_feature_frame(applicant_df[input_cols])
    X_trans = prep.transform(X_in)
    col_names = list(X_trans.columns) if hasattr(X_trans, "columns") else clf_features

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw_sv = explainer.shap_values(X_trans)
    sv_arr, base_val = _extract_positive_shap(raw_sv, explainer.expected_value)
    row_sv = sv_arr[0]

    order = np.argsort(np.abs(row_sv))[::-1][:top_k]
    reasons: list[dict[str, Any]] = []
    for idx in order:
        feat = col_names[int(idx)] if idx < len(col_names) else f"feature_{idx}"
        raw_val = applicant_df.iloc[0][feat] if feat in applicant_df.columns else None
        if pd.isna(raw_val):
            clean_val: Any = None
        elif isinstance(raw_val, (np.floating, float)):
            clean_val = round(float(raw_val), 4)
        elif isinstance(raw_val, (np.integer, int)):
            clean_val = int(raw_val)
        else:
            clean_val = str(raw_val)
        sv = float(row_sv[int(idx)])
        reasons.append(
            {
                "feature": feat,
                "value": clean_val,
                "shap_value": sv,
                "direction": "increases_risk" if sv > 0 else "decreases_risk",
            }
        )

    return {
        "base_value": base_val,
        "shap_sum_logit": float(base_val + np.sum(row_sv)),
        "reasons": reasons,
    }


def generate_global_shap_report(
    model_path: Path = DEFAULT_MODEL_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    summary_path: Path = DEFAULT_SHAP_SUMMARY_PATH,
    sample_size: int = 2000,
    random_state: int = RANDOM_SEED,
) -> list[dict[str, float | str]]:
    """Compute global SHAP beeswarm, bar, and top-5 dependence plots on train sample."""
    model = joblib.load(model_path)
    train_df = load_train_features(features_path=features_path, test_ids_path=test_ids_path)
    n_sample = min(sample_size, len(train_df))
    sample_df = train_df.sample(n=n_sample, random_state=random_state).reset_index(drop=True)

    prep, explainer, clf_features = build_tree_explainer(model)
    feature_cols = (
        list(prep.feature_names_in_)
        if hasattr(prep, "feature_names_in_")
        else get_feature_columns(sample_df, "all")
    )
    X_in = prepare_feature_frame(sample_df[feature_cols])
    X_trans = prep.transform(X_in)
    col_names = list(X_trans.columns) if hasattr(X_trans, "columns") else clf_features

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw_sv = explainer.shap_values(X_trans)
    sv_arr, _ = _extract_positive_shap(raw_sv, explainer.expected_value)

    mean_abs = np.mean(np.abs(sv_arr), axis=0)
    top_order = np.argsort(mean_abs)[::-1]
    top_features = [
        {"feature": str(col_names[int(i)]), "mean_abs_shap": float(mean_abs[int(i)])}
        for i in top_order[:20]
    ]

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_arr, X_trans, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv_arr, X_trans, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    top5_names = [item["feature"] for item in top_features[:5]]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, feat in zip(axes, top5_names, strict=True):
        idx = col_names.index(feat)
        vals = (
            X_trans[feat].to_numpy(dtype=float)
            if hasattr(X_trans, "columns")
            else X_trans[:, idx]
        )
        mask = ~np.isnan(vals)
        ax.scatter(vals[mask], sv_arr[mask, idx], s=8, alpha=0.35, color="#4C72B0")
        ax.axhline(0.0, linestyle="--", color="#888888", linewidth=1)
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel("Feature Value")
        ax.set_ylabel("SHAP Value" if feat == top5_names[0] else "")
    fig.suptitle("SHAP Dependence Plots — Top 5 Features", y=1.03)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_dependence_top5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(top_features, indent=2), encoding="utf-8")
    return top_features


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating global SHAP plots and top-feature summary."""
    parser = argparse.ArgumentParser(description="Run SHAP explainability analysis.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SHAP_SUMMARY_PATH)
    parser.add_argument("--sample-size", type=int, default=2000)
    args = parser.parse_args(argv)

    top_features = generate_global_shap_report(
        model_path=args.model_path,
        features_path=args.features_path,
        test_ids_path=args.test_ids_path,
        figures_dir=args.figures_dir,
        summary_path=args.summary_path,
        sample_size=args.sample_size,
    )
    print("Top 10 global SHAP features:")
    for rank, item in enumerate(top_features[:10], start=1):
        print(f"  {rank:>2}. {item['feature']:<35} mean|SHAP|={item['mean_abs_shap']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
