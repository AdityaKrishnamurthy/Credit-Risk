"""Cost-based approval threshold selection and lending policy comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PolicyMetrics:
    """Business metrics for an approval decision rule."""

    policy_name: str
    threshold: float
    cost_ratio: float
    approval_rate: float
    default_rate_approved: float
    expected_cost_per_1k: float
    cost_reduction_vs_approve_all_pct: float
    cost_reduction_vs_rule_pct: float


def compute_expected_cost_per_1k(
    y_true: np.ndarray,
    approved_mask: np.ndarray,
    cost_ratio: float = 5.0,
    cost_fp: float = 1.0,
) -> tuple[float, float, float]:
    """Return (expected_cost_per_1k, approval_rate, default_rate_among_approved).

    Approving a defaulter (y=1, approved=True) incurs cost_ratio * cost_fp.
    Rejecting a good applicant (y=0, approved=False) incurs cost_fp.
    """
    y_arr = np.asarray(y_true, dtype=int)
    app = np.asarray(approved_mask, dtype=bool)
    n = len(y_arr)
    if n == 0:
        return (0.0, 0.0, 0.0)

    missed_defaults = int(np.sum((y_arr == 1) & app))
    rejected_good = int(np.sum((y_arr == 0) & (~app)))
    total_cost = missed_defaults * (cost_ratio * cost_fp) + rejected_good * cost_fp

    cost_per_1k = 1000.0 * total_cost / n
    approval_rate = float(np.mean(app))
    n_approved = int(np.sum(app))
    default_rate_approved = float(missed_defaults / n_approved) if n_approved > 0 else 0.0
    return (float(cost_per_1k), approval_rate, default_rate_approved)


def find_optimal_threshold(
    y_train_oof: np.ndarray,
    p_train_oof: np.ndarray,
    cost_ratio: float = 5.0,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select the risk threshold t (approve if p < t) minimizing expected cost on train OOF."""
    y_arr = np.asarray(y_train_oof, dtype=int)
    p_arr = np.asarray(p_train_oof, dtype=float)
    thresholds = grid if grid is not None else np.linspace(0.01, 0.60, 591)

    best_t = float(thresholds[0])
    best_cost = float("inf")
    for t in thresholds:
        cost_1k, _, _ = compute_expected_cost_per_1k(y_arr, p_arr < t, cost_ratio=cost_ratio)
        if cost_1k < best_cost:
            best_cost = cost_1k
            best_t = float(t)
    return (best_t, best_cost)


def find_optimal_ext_source_cutoff(
    y_train: np.ndarray,
    ext_source_mean_train: np.ndarray,
    cost_ratio: float = 5.0,
) -> float:
    """Find best simple-rule cutoff (approve if EXT_SOURCE_MEAN >= cutoff) on train only."""
    y_arr = np.asarray(y_train, dtype=int)
    ext = np.asarray(ext_source_mean_train, dtype=float)
    best_cut = 0.25
    best_cost = float("inf")
    for cut in np.linspace(0.10, 0.70, 61):
        approved = np.where(np.isnan(ext), False, ext >= cut)
        cost_1k, _, _ = compute_expected_cost_per_1k(y_arr, approved, cost_ratio=cost_ratio)
        if cost_1k < best_cost:
            best_cost = cost_1k
            best_cut = float(cut)
    return best_cut


def compare_policies(
    y_true: np.ndarray,
    model_probs: np.ndarray,
    ext_source_mean: np.ndarray,
    threshold: float,
    ext_cutoff: float,
    cost_ratio: float = 5.0,
) -> list[PolicyMetrics]:
    """Compare approve-all, simple EXT_SOURCE rule, and model threshold at cost_ratio."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(model_probs, dtype=float)
    ext = np.asarray(ext_source_mean, dtype=float)

    all_cost, all_app, all_def = compute_expected_cost_per_1k(
        y_arr, np.ones(len(y_arr), dtype=bool), cost_ratio=cost_ratio
    )
    rule_mask = np.where(np.isnan(ext), False, ext >= ext_cutoff)
    rule_cost, rule_app, rule_def = compute_expected_cost_per_1k(
        y_arr, rule_mask, cost_ratio=cost_ratio
    )
    mod_cost, mod_app, mod_def = compute_expected_cost_per_1k(
        y_arr, probs < threshold, cost_ratio=cost_ratio
    )

    def _red(base: float, val: float) -> float:
        return (100.0 * (base - val) / base) if base > 0 else 0.0

    return [
        PolicyMetrics(
            policy_name="Approve everyone",
            threshold=1.0,
            cost_ratio=cost_ratio,
            approval_rate=all_app,
            default_rate_approved=all_def,
            expected_cost_per_1k=all_cost,
            cost_reduction_vs_approve_all_pct=0.0,
            cost_reduction_vs_rule_pct=_red(rule_cost, all_cost),
        ),
        PolicyMetrics(
            policy_name=f"Simple rule (EXT_SOURCE_MEAN >= {ext_cutoff:.2f})",
            threshold=ext_cutoff,
            cost_ratio=cost_ratio,
            approval_rate=rule_app,
            default_rate_approved=rule_def,
            expected_cost_per_1k=rule_cost,
            cost_reduction_vs_approve_all_pct=_red(all_cost, rule_cost),
            cost_reduction_vs_rule_pct=0.0,
        ),
        PolicyMetrics(
            policy_name=f"Model threshold (p < {threshold:.3f})",
            threshold=threshold,
            cost_ratio=cost_ratio,
            approval_rate=mod_app,
            default_rate_approved=mod_def,
            expected_cost_per_1k=mod_cost,
            cost_reduction_vs_approve_all_pct=_red(all_cost, mod_cost),
            cost_reduction_vs_rule_pct=_red(rule_cost, mod_cost),
        ),
    ]
