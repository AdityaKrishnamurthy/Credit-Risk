"""Pure live-recomputation helpers for the Streamlit threshold explorer."""

from __future__ import annotations

import pandas as pd

from src.evaluation.business import compute_expected_cost_per_1k


def compute_threshold_metrics(
    sample_df: pd.DataFrame,
    threshold: float,
    cost_ratio: float = 5.0,
    prob_col: str = "prob_final",
    target_col: str = "TARGET",
) -> dict[str, float]:
    """Recompute approval rate, approved default rate, and expected cost at threshold."""
    y = sample_df[target_col].to_numpy(dtype=int)
    probs = sample_df[prob_col].to_numpy(dtype=float)

    cost_1k, app_rate, def_rate_app = compute_expected_cost_per_1k(
        y, probs < threshold, cost_ratio=cost_ratio
    )
    all_cost_1k, _, all_def_rate = compute_expected_cost_per_1k(
        y, [True] * len(y), cost_ratio=cost_ratio
    )
    reduction_pct = (100.0 * (all_cost_1k - cost_1k) / all_cost_1k) if all_cost_1k > 0 else 0.0

    return {
        "threshold": float(threshold),
        "cost_ratio": float(cost_ratio),
        "approval_rate": app_rate,
        "default_rate_approved": def_rate_app,
        "baseline_default_rate": all_def_rate,
        "expected_cost_per_1k": cost_1k,
        "approve_all_cost_per_1k": all_cost_1k,
        "cost_reduction_pct": reduction_pct,
    }
