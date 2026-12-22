"""Hypothesis tests and effect-size calculations for Home Credit EDA (train split only)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.data.split import (
    DEFAULT_DB_PATH,
    DEFAULT_TEST_IDS_PATH,
    assert_no_test_ids,
    filter_train_split,
)


@dataclass(frozen=True)
class ProportionTestResult:
    """Chi-square test and difference-in-proportions summary."""

    group_name: str
    n_exposed: int
    n_unexposed: int
    rate_exposed: float
    rate_unexposed: float
    rate_diff: float
    ci_low: float
    ci_high: float
    risk_ratio: float
    chi2: float
    p_value: float


@dataclass(frozen=True)
class MannWhitneyResult:
    """Two-sided Mann-Whitney U test with median difference and rank-biserial effect size."""

    feature: str
    n_default: int
    n_repaid: int
    median_default: float
    median_repaid: float
    median_diff: float
    u_stat: float
    p_value: float
    rank_biserial_r: float


def _wilson_bounds(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson score 95% interval (lower, upper) for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (center - half, center + half)


def run_proportion_chi2(
    df: pd.DataFrame,
    flag_col: str,
    target_col: str = "TARGET",
) -> ProportionTestResult:
    """Run Pearson chi-square test and compute Newcombe 95% CI on rate difference."""
    sub = df[[flag_col, target_col]].dropna()
    exposed = sub[sub[flag_col].astype(bool)][target_col].astype(int)
    unexposed = sub[~sub[flag_col].astype(bool)][target_col].astype(int)

    n1, n0 = len(exposed), len(unexposed)
    k1, k0 = int(exposed.sum()), int(unexposed.sum())
    p1 = k1 / n1 if n1 else 0.0
    p0 = k0 / n0 if n0 else 0.0
    diff = p1 - p0

    l1, u1 = _wilson_bounds(k1, n1)
    l0, u0 = _wilson_bounds(k0, n0)
    ci_low = diff - sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    ci_high = diff + sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)

    table = np.array([[k1, n1 - k1], [k0, n0 - k0]])
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    risk_ratio = (p1 / p0) if p0 > 0 else float("inf")

    return ProportionTestResult(
        group_name=flag_col,
        n_exposed=n1,
        n_unexposed=n0,
        rate_exposed=float(p1),
        rate_unexposed=float(p0),
        rate_diff=float(diff),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        risk_ratio=float(risk_ratio),
        chi2=float(chi2),
        p_value=float(p_value),
    )


def run_mann_whitney(
    df: pd.DataFrame,
    value_col: str,
    target_col: str = "TARGET",
) -> MannWhitneyResult:
    """Run Mann-Whitney U test comparing defaulters vs repaid applicants."""
    sub = df[[value_col, target_col]].dropna()
    pos = sub.loc[sub[target_col] == 1, value_col].to_numpy(dtype=float)
    neg = sub.loc[sub[target_col] == 0, value_col].to_numpy(dtype=float)

    u_stat, p_value = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    n1, n0 = len(pos), len(neg)
    rank_biserial = float((2.0 * u_stat) / (n1 * n0) - 1.0) if n1 and n0 else 0.0
    med_pos = float(np.median(pos))
    med_neg = float(np.median(neg))

    return MannWhitneyResult(
        feature=value_col,
        n_default=n1,
        n_repaid=n0,
        median_default=med_pos,
        median_repaid=med_neg,
        median_diff=med_pos - med_neg,
        u_stat=float(u_stat),
        p_value=float(p_value),
        rank_biserial_r=rank_biserial,
    )


def run_eda_hypothesis_tests(
    db_path: Path = DEFAULT_DB_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
) -> tuple[ProportionTestResult, list[MannWhitneyResult]]:
    """Load train-only applicant and bureau overdue data and run planned EDA tests."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            WITH bureau_overdue AS (
                SELECT
                    SK_ID_CURR,
                    MAX(
                        CASE
                            WHEN COALESCE(AMT_CREDIT_SUM_OVERDUE, 0) > 0
                              OR COALESCE(CREDIT_DAY_OVERDUE, 0) > 0
                            THEN 1 ELSE 0
                        END
                    ) AS has_bureau_overdue
                FROM bureau
                GROUP BY SK_ID_CURR
            )
            SELECT
                a.SK_ID_CURR,
                a.TARGET,
                -a.DAYS_BIRTH / 365.25 AS AGE_YEARS,
                (
                    COALESCE(a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3)
                ) AS _any_ext,
                (
                    CASE WHEN a.EXT_SOURCE_1 IS NOT NULL THEN 1 ELSE 0 END
                    + CASE WHEN a.EXT_SOURCE_2 IS NOT NULL THEN 1 ELSE 0 END
                    + CASE WHEN a.EXT_SOURCE_3 IS NOT NULL THEN 1 ELSE 0 END
                ) AS _ext_cnt,
                (
                    COALESCE(a.EXT_SOURCE_1, 0.0)
                    + COALESCE(a.EXT_SOURCE_2, 0.0)
                    + COALESCE(a.EXT_SOURCE_3, 0.0)
                ) AS _ext_sum,
                COALESCE(b.has_bureau_overdue, 0) AS has_bureau_overdue
            FROM application_train a
            LEFT JOIN bureau_overdue b ON a.SK_ID_CURR = b.SK_ID_CURR
            """
        ).fetch_df()
    finally:
        con.close()

    train_df = filter_train_split(df, test_ids_path=test_ids_path)
    assert_no_test_ids(train_df, test_ids_path=test_ids_path)

    train_df["EXT_SOURCE_MEAN"] = np.where(
        train_df["_ext_cnt"] > 0,
        train_df["_ext_sum"] / train_df["_ext_cnt"],
        np.nan,
    )

    prop_res = run_proportion_chi2(train_df, flag_col="has_bureau_overdue")
    mw_results = [
        run_mann_whitney(train_df, value_col="EXT_SOURCE_MEAN"),
        run_mann_whitney(train_df, value_col="AGE_YEARS"),
    ]
    return prop_res, mw_results


def format_hypothesis_report(
    prop_res: ProportionTestResult, mw_results: list[MannWhitneyResult]
) -> str:
    """Format hypothesis test results into a concise multi-line report."""
    lines = [
        f"Chi-square ({prop_res.group_name}): "
        f"exposed={prop_res.rate_exposed:.4%} (n={prop_res.n_exposed:,}) vs "
        f"unexposed={prop_res.rate_unexposed:.4%} (n={prop_res.n_unexposed:,}) | "
        f"diff={prop_res.rate_diff * 100:+.2f} pp "
        f"(95% CI [{prop_res.ci_low * 100:+.2f}, {prop_res.ci_high * 100:+.2f}] pp) | "
        f"RR={prop_res.risk_ratio:.3f} | chi2={prop_res.chi2:.2f}, p={prop_res.p_value:.3e}"
    ]
    for mw in mw_results:
        lines.append(
            f"Mann-Whitney ({mw.feature}): "
            f"median_default={mw.median_default:.4f} (n={mw.n_default:,}) vs "
            f"median_repaid={mw.median_repaid:.4f} (n={mw.n_repaid:,}) | "
            f"median_diff={mw.median_diff:+.4f} | r_rb={mw.rank_biserial_r:+.4f} | "
            f"U={mw.u_stat:.1f}, p={mw.p_value:.3e}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing hypothesis test statistics, CIs, and effect sizes."""
    parser = argparse.ArgumentParser(description="Run EDA hypothesis tests on train split.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    args = parser.parse_args(argv)

    prop_res, mw_results = run_eda_hypothesis_tests(
        db_path=args.db_path, test_ids_path=args.test_ids_path
    )
    print(format_hypothesis_report(prop_res, mw_results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
