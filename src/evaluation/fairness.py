"""Group fairness and calibration audit across age bands and CODE_GENDER."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.final import DEFAULT_HOLDOUT_PREDS_PATH, DEFAULT_METRICS_JSON_PATH
from src.evaluation.metrics import compute_classification_metrics

DEFAULT_FAIRNESS_PATH = Path("models/fairness_metrics.json")


def assign_age_band(age_years: pd.Series) -> pd.Series:
    """Map applicant age in years to <30, 30-50, or >50 bands."""
    return pd.cut(
        age_years,
        bins=[-np.inf, 30.0, 50.0, np.inf],
        labels=["<30", "30-50", ">50"],
        right=False,
    ).astype(str)


def compute_group_metrics(
    df: pd.DataFrame,
    group_col: str,
    threshold: float,
    prob_col: str = "prob_final",
    target_col: str = "TARGET",
) -> list[dict[str, Any]]:
    """Compute approval rate, approved default rate, TPR, FPR, and calibration per group."""
    total_n = len(df)
    rows: list[dict[str, Any]] = []
    for group_val, grp in df.groupby(group_col, dropna=False, sort=True):
        y = grp[target_col].to_numpy(dtype=int)
        p = grp[prob_col].to_numpy(dtype=float)
        approved = p < threshold
        rejected = ~approved

        n = len(grp)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        n_app = int(np.sum(approved))

        tpr = float(np.sum((y == 1) & rejected) / n_pos) if n_pos > 0 else 0.0
        fpr = float(np.sum((y == 0) & rejected) / n_neg) if n_neg > 0 else 0.0
        def_app = float(np.sum((y == 1) & approved) / n_app) if n_app > 0 else 0.0
        obs_rate = float(np.mean(y))
        pred_mean = float(np.mean(p))
        brier = (
            compute_classification_metrics(y, p)["brier"]
            if n_pos > 0 and n_neg > 0
            else float(np.mean((p - y) ** 2))
        )

        rows.append(
            {
                "group": str(group_val),
                "count": int(n),
                "share_pct": 100.0 * n / total_n if total_n else 0.0,
                "observed_default_rate": obs_rate,
                "mean_predicted_prob": pred_mean,
                "calibration_gap": pred_mean - obs_rate,
                "brier": float(brier),
                "approval_rate": float(np.mean(approved)),
                "default_rate_approved": def_app,
                "tpr_reject_default": tpr,
                "fpr_reject_good": fpr,
            }
        )
    return rows


def run_fairness_audit(
    holdout_preds_path: Path = DEFAULT_HOLDOUT_PREDS_PATH,
    metrics_json_path: Path = DEFAULT_METRICS_JSON_PATH,
    fairness_path: Path = DEFAULT_FAIRNESS_PATH,
) -> dict[str, Any]:
    """Compute group metrics by age band and CODE_GENDER on saved hold-out predictions."""
    df = pd.read_parquet(holdout_preds_path)
    metrics_payload = json.loads(metrics_json_path.read_text(encoding="utf-8"))
    threshold = float(metrics_payload["chosen_threshold_5x"])

    df = df.copy()
    df["age_band"] = assign_age_band(df["app_age_years"])

    by_age = compute_group_metrics(df, "age_band", threshold=threshold)
    by_gender = compute_group_metrics(df, "CODE_GENDER", threshold=threshold)

    payload = {
        "threshold": threshold,
        "n_test": int(len(df)),
        "by_age_band": by_age,
        "by_gender": by_gender,
    }
    fairness_path.parent.mkdir(parents=True, exist_ok=True)
    fairness_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Plan 007 fairness and calibration check."""
    parser = argparse.ArgumentParser(description="Audit group metrics on hold-out predictions.")
    parser.add_argument("--holdout-preds-path", type=Path, default=DEFAULT_HOLDOUT_PREDS_PATH)
    parser.add_argument("--metrics-json-path", type=Path, default=DEFAULT_METRICS_JSON_PATH)
    parser.add_argument("--fairness-path", type=Path, default=DEFAULT_FAIRNESS_PATH)
    args = parser.parse_args(argv)

    payload = run_fairness_audit(
        holdout_preds_path=args.holdout_preds_path,
        metrics_json_path=args.metrics_json_path,
        fairness_path=args.fairness_path,
    )
    for section, rows in [("Age Band", payload["by_age_band"]), ("Gender", payload["by_gender"])]:
        print(f"\n{section} (threshold={payload['threshold']:.3f}):")
        for r in rows:
            print(
                f"  {r['group']:<6} n={r['count']:>6,} app={r['approval_rate']:.2%} "
                f"def_app={r['default_rate_approved']:.2%} TPR={r['tpr_reject_default']:.2%} "
                f"FPR={r['fpr_reject_good']:.2%} obs={r['observed_default_rate']:.2%} "
                f"pred={r['mean_predicted_prob']:.2%}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
