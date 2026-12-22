"""Interactive Streamlit credit risk scoring, SHAP, and threshold explorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.metrics import compute_threshold_metrics  # noqa: E402

SAMPLE_PATH = ROOT / "dashboard" / "data" / "demo_applicants.parquet"
METADATA_PATH = ROOT / "models" / "metadata.json"
METRICS_PATH = ROOT / "models" / "final_metrics.json"
FAIRNESS_PATH = ROOT / "models" / "fairness_metrics.json"
FIGURES_DIR = ROOT / "docs" / "figures"


@st.cache_data
def load_dashboard_assets() -> tuple[pd.DataFrame, dict, dict, dict]:
    """Load synthetic demo applicants and aggregate model evaluation results."""
    sample_df = pd.read_parquet(SAMPLE_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    final_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    fairness = json.loads(FAIRNESS_PATH.read_text(encoding="utf-8"))
    return sample_df, metadata, final_metrics, fairness


def render_shap_waterfall(shap_payload: dict) -> plt.Figure:
    """Render a clean horizontal SHAP driver bar chart for one applicant."""
    reasons = list(reversed(shap_payload["reasons"]))
    labels = [f"{r['feature']} = {r['value']}" for r in reasons]
    values = [float(r["shap_value"]) for r in reasons]
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in values]

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh(labels, values, color=colors)
    ax.axvline(0.0, color="#444444", linewidth=1)
    for bar, val in zip(bars, values, strict=True):
        offset = 0.01 if val >= 0 else -0.01
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha)
    ax.set_xlabel("SHAP Contribution to Default Log-Odds (Red = Higher Risk, Blue = Lower Risk)")
    ax.set_title("Top 5 Local Risk Drivers")
    pad = max(0.08, max(abs(v) for v in values) * 0.25)
    ax.set_xlim(min(values) - pad, max(values) + pad)
    fig.tight_layout()
    return fig


def main() -> None:
    """Run the Credit Risk Prediction Streamlit app."""
    st.set_page_config(page_title="Credit Risk Default Prediction", layout="wide")
    st.title("Credit Risk Default Prediction & Decision Explorer")
    st.caption(
        "Portfolio demonstration on Kaggle Home Credit Default Risk (262 DuckDB SQL features, "
        "Optuna-tuned LightGBM). The interactive explorer uses 200 synthetic applicants "
        "and simulated outcomes. Aggregate hold-out results are shown separately."
    )

    sample_df, metadata, final_metrics, fairness = load_dashboard_assets()
    default_cutoff = float(metadata["threshold"])

    st.sidebar.header("Decision Policy Controls")
    threshold = st.sidebar.slider(
        "Approval Cutoff (Approve if P(default) < t)",
        min_value=0.02,
        max_value=0.50,
        value=default_cutoff,
        step=0.005,
        format="%.3f",
    )
    cost_ratio = float(
        st.sidebar.selectbox(
            "Missed-Default Cost Ratio (FN : FP)",
            options=[3, 5, 10],
            index=1,
            help="How many times worse a missed default is than rejecting a good applicant.",
        )
    )
    st.sidebar.markdown("---")
    roc_est = final_metrics["holdout_metrics_ci95"]["roc_auc"]["estimate"]
    pr_est = final_metrics["holdout_metrics_ci95"]["pr_auc"]["estimate"]
    st.sidebar.markdown(
        f"**Model Version:** `{metadata['model_version']}`  \n"
        f"**Hold-Out ROC-AUC:** `{roc_est:.4f}`  \n"
        f"**Hold-Out PR-AUC:** `{pr_est:.4f}`"
    )

    live = compute_threshold_metrics(sample_df, threshold=threshold, cost_ratio=cost_ratio)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample Approval Rate", f"{live['approval_rate']:.1%}")
    c2.metric("Approved Default Rate", f"{live['default_rate_approved']:.2%}")
    c3.metric("Expected Cost / 1,000", f"{live['expected_cost_per_1k']:.1f}")
    c4.metric("Savings vs Approve-All", f"{live['cost_reduction_pct']:.1f}%")

    tab1, tab2, tab3 = st.tabs(
        ["Applicant Lookup & SHAP", "Threshold & Business Impact", "Model Performance & Fairness"]
    )

    with tab1:
        col_sel, col_info = st.columns([1, 2])
        with col_sel:
            app_id = st.selectbox("Select Synthetic Applicant", sample_df["applicant_id"])
            row = sample_df.loc[sample_df["applicant_id"] == app_id].iloc[0]
            prob = float(row["prob_final"])
            decision = "APPROVE" if prob < threshold else "REJECT"
            actual = "Default (1)" if int(row["TARGET"]) == 1 else "Repaid (0)"

            st.metric("Predicted Default Risk", f"{prob:.2%}")
            st.metric("Policy Decision", decision, delta=f"Cutoff {threshold:.3f}")
            st.write(f"**Simulated Outcome:** {actual}")
            st.write(f"**Age:** {row.get('app_age_years', float('nan')):.1f} yrs")
            st.write(f"**Income:** {row.get('AMT_INCOME_TOTAL', float('nan')):,.0f}")
            st.write(f"**Credit Amount:** {row.get('AMT_CREDIT', float('nan')):,.0f}")
            st.write(f"**External Score Mean:** {row.get('app_ext_source_mean', float('nan')):.3f}")

        with col_info:
            shap_payload = json.loads(str(row["shap_top5_json"]))
            fig = render_shap_waterfall(shap_payload)
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(pd.DataFrame(shap_payload["reasons"]), width="stretch")

    with tab2:
        st.subheader("Live Expected-Cost Curve (200 Synthetic Applicants)")
        grid = np.linspace(0.02, 0.50, 97)
        costs = [
            compute_threshold_metrics(sample_df, float(t), cost_ratio=cost_ratio)[
                "expected_cost_per_1k"
            ]
            for t in grid
        ]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(grid, costs, linewidth=2, color="#4C72B0", label="Model policy cost")
        ax.axhline(
            live["approve_all_cost_per_1k"],
            linestyle="--",
            color="#C44E52",
            label=f"Approve everyone ({live['approve_all_cost_per_1k']:.1f}/1k)",
        )
        ax.scatter([threshold], [live["expected_cost_per_1k"]], color="#55A868", s=80, zorder=5)
        ax.set_xlabel("Approval Cutoff t (Approve if P(default) < t)")
        ax.set_ylabel("Expected Cost per 1,000 Applicants")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Full Hold-Out Policy Comparison (n = 61,503, 5x Cost Ratio)")
        st.dataframe(pd.DataFrame(final_metrics["policies_5x"]).round(4), width="stretch")

        st.subheader("Cost-Ratio Sensitivity (3x, 5x, 10x on Full Hold-Out)")
        st.dataframe(pd.DataFrame(final_metrics["sensitivity"]).round(4), width="stretch")

    with tab3:
        st.subheader("Hold-Out Metrics (95% Bootstrap CI, n = 61,503)")
        ci_df = pd.DataFrame(
            [{"metric": k, **v} for k, v in final_metrics["holdout_metrics_ci95"].items()]
        ).round(4)
        st.dataframe(ci_df, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.image(str(FIGURES_DIR / "results_roc_pr.png"), caption="Hold-Out ROC & PR Curves")
            st.image(str(FIGURES_DIR / "ablation_curve.png"), caption="SQL Feature-Family Ablation")
        with col_b:
            st.image(str(FIGURES_DIR / "results_calibration.png"), caption="Calibration Curve")
            st.image(str(FIGURES_DIR / "shap_bar.png"), caption="Global Top SHAP Features")

        st.subheader("Subgroup Fairness & Calibration Audit (threshold = 0.165)")
        st.caption(
            "Reported transparently as a diagnostic check, not a claim of fairness. "
            "See docs/model_card.md for full discussion."
        )
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown("**By Age Band**")
            st.dataframe(pd.DataFrame(fairness["by_age_band"]).round(4), width="stretch")
        with f_col2:
            st.markdown("**By Gender (`CODE_GENDER`)**")
            st.dataframe(pd.DataFrame(fairness["by_gender"]).round(4), width="stretch")


if __name__ == "__main__":
    main()
