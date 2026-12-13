"""Dashboard 5 — Cross-Model Performance Leaderboard, Head-to-Head Diff & Paired Bootstrap."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.viewer_utils import DARK_PLOT_LAYOUT
from src.ml.ledger import load_ledger, load_run_details
from src.ml.metrics import dataframe_to_predictions, paired_bootstrap_delta
from src.preprocess.curate import COND_SHORT, CONDITIONS, LEVEL_SHORT, LEVELS

st.set_page_config(page_title="Model Comparison Arena", page_icon="🏆", layout="wide")
st.title("🏆 Cross-Model Performance Comparison & Statistical Arena")
st.caption(
    "Compare Trivial Prior → Simple 2.5D CNN → Fine-Tuned Pretrained → RSNA 2-Stage SOTA → "
    "Medical Vision Foundation backbones on the exact same frozen `val` split (`120` studies)."
)

EXP_DIR = _REPO_ROOT / "experiments"
ledger = load_ledger(EXP_DIR)

if ledger.empty:
    st.info("No runs logged in `experiments/LEDGER.jsonl` yet.")
    st.stop()

# ======================================================================================
# 1. MASTER LEADERBOARD TABLE (RANKED BY OFFICIAL RSNA WEIGHTED LOG-LOSS)
# ======================================================================================
st.subheader("🥇 Master Validation Leaderboard (Frozen 120-Study Val Split)")
b0_rows = ledger[ledger["run_id"] == "baseline0_trivial_prior"]
b0_wll = float(b0_rows.iloc[0]["rsna_weighted_log_loss"]) if not b0_rows.empty else None

lb = ledger.copy()
if b0_wll is not None:
    lb["delta_vs_prior"] = (lb["rsna_weighted_log_loss"] - b0_wll).round(4)
else:
    lb["delta_vs_prior"] = np.nan

show_cols = [
    "run_id",
    "model_family",
    "arch",
    "device",
    "num_params_m",
    "epochs_completed",
    "rsna_weighted_log_loss",
    "delta_vs_prior",
    "accuracy",
    "macro_f1",
    "severe_recall",
    "moderate_recall",
    "ece",
    "infer_ms_per_study",
    "train_time_sec",
]
st.dataframe(lb[[c for c in show_cols if c in lb.columns]], width="stretch", hide_index=True)

# ======================================================================================
# 2. PARETO EFFICIENCY & MULTI-RUN OVERLAY
# ======================================================================================
c1, c2 = st.columns(2)
with c1:
    st.subheader("⚡ Accuracy–Efficiency Pareto Frontier")
    pareto_df = lb.copy()
    pareto_df["size_bubble"] = np.clip(pareto_df["num_params_m"].fillna(0.5) + 1.0, 1.0, 50.0)
    fig_p = px.scatter(
        pareto_df,
        x="infer_ms_per_study",
        y="rsna_weighted_log_loss",
        size="size_bubble",
        color="model_family",
        hover_name="run_id",
        hover_data=["arch", "accuracy", "macro_f1", "severe_recall", "num_params_m"],
        labels={"infer_ms_per_study": "Inference Latency (ms / study)", "rsna_weighted_log_loss": "Val RSNA Weighted Log-Loss (Lower = Better)"},
        title="RSNA Weighted Log-Loss vs. Inference Latency (Bubble = Params M)",
    )
    fig_p.update_layout(**DARK_PLOT_LAYOUT, height=380)
    st.plotly_chart(fig_p, width="stretch")

with c2:
    st.subheader("📈 Multi-Run Validation Curve Overlay")
    all_ids = lb["run_id"].tolist()
    picked_runs = st.multiselect("Runs to Overlay", all_ids, default=all_ids[: min(5, len(all_ids))])
    curve_metric = st.radio(
        "Overlay Metric",
        [("val_rsna_wll", "Val RSNA Weighted Log-Loss"), ("val_macro_f1", "Val Macro F1"), ("val_severe_recall", "Val Severe Recall")],
        format_func=lambda x: x[1],
        horizontal=True,
    )
    fig_ov = go.Figure()
    for rid in picked_runs:
        det = load_run_details(rid, EXP_DIR)
        h = det["history"]
        if not h.empty and curve_metric[0] in h.columns:
            fig_ov.add_trace(go.Scatter(x=h["epoch"], y=h[curve_metric[0]], mode="lines+markers", name=rid))
    fig_ov.update_layout(
        **DARK_PLOT_LAYOUT,
        title=f"Cross-Model {curve_metric[1]} Progression",
        xaxis_title="Epoch",
        yaxis_title=curve_metric[1],
        height=315,
    )
    st.plotly_chart(fig_ov, width="stretch")

# ======================================================================================
# 3. HEAD-TO-HEAD MODEL ARENA (MODEL A vs MODEL B + PAIRED BOOTSTRAP SIGNIFICANCE!)
# ======================================================================================
st.divider()
st.subheader("⚔️ Head-to-Head Model Arena (25-Target Diff + Paired Bootstrap Significance)")

if len(all_ids) < 2:
    st.info(
        "Log at least 2 runs (e.g. `baseline0_trivial_prior` + `baseline1_simple_cnn` or `baseline2_pretrained`) "
        "to unlock Head-to-Head 25-target diff heatmaps and paired bootstrap statistical testing!"
    )
    st.stop()


@st.fragment
def _arena_fragment() -> None:
    s1, s2, s3 = st.columns([1.4, 1.4, 1.2])
    default_a = all_ids.index("baseline0_trivial_prior") if "baseline0_trivial_prior" in all_ids else min(len(all_ids) - 1, 1)
    run_a = s1.selectbox("Baseline Model (A)", all_ids, index=default_a)
    run_b = s2.selectbox("Challenger Model (B)", all_ids, index=0)
    diff_metric = s3.selectbox(
        "25-Target Diff Metric",
        [("weighted_log_loss", "Δ Weighted Log-Loss (B − A, <0 wins)"), ("accuracy", "Δ Accuracy (B − A)"), ("macro_f1", "Δ Macro F1 (B − A)"), ("severe_recall", "Δ Severe Recall (B − A)")],
        format_func=lambda x: x[1],
    )

    det_a = load_run_details(run_a, EXP_DIR)
    det_b = load_run_details(run_b, EXP_DIR)
    met_a, met_b = det_a["metrics"], det_b["metrics"]

    # Paired Bootstrap Statistical Significance Test on val_predictions.parquet
    pa_df, pb_df = det_a["val_predictions"], det_b["val_predictions"]
    if not pa_df.empty and not pb_df.empty and run_a != run_b:
        common_a = pa_df.assign(study_id=pa_df["study_id"].astype(str)).sort_values("study_id").reset_index(drop=True)
        common_b = pb_df.assign(study_id=pb_df["study_id"].astype(str)).sort_values("study_id").reset_index(drop=True)
        if common_a["study_id"].equals(common_b["study_id"]):
            _, y_true, prob_a = dataframe_to_predictions(common_a)
            _, _, prob_b = dataframe_to_predictions(common_b)
            boot = paired_bootstrap_delta(y_true, prob_a, prob_b, n_boot=1000)

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Δ RSNA Weighted Log-Loss (B − A)", f"{boot['mean_delta']:+.5f}", "Lower is better", delta_color="inverse")
            b2.metric("95% Bootstrap CI", f"[{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}]")
            b3.metric("P(Model B beats Model A)", f"{100.0 * boot['prob_b_better']:.1f}%")
            verdict = (
                "✅ Statistically Significant Win for B"
                if boot["ci95_high"] < 0
                else ("⚠️ Statistically Significant Win for A" if boot["ci95_low"] > 0 else "➖ Inconclusive (CI crosses 0)")
            )
            b4.metric("Paired Bootstrap Verdict", verdict)

    # Side-by-side Condition Comparison & 25-Target Diff Heatmap
    hl, hr = st.columns(2)
    with hl:
        ta = pd.DataFrame(met_a.get("per_target", []))
        tb = pd.DataFrame(met_b.get("per_target", []))
        if not ta.empty and not tb.empty:
            mcol = diff_metric[0]
            merged = ta[["condition", "level", mcol]].merge(tb[["condition", "level", mcol]], on=["condition", "level"], suffixes=("_a", "_b"))
            merged["delta"] = merged[f"{mcol}_b"] - merged[f"{mcol}_a"]
            piv = merged.pivot(index="condition", columns="level", values="delta").reindex(index=list(CONDITIONS), columns=list(LEVELS))
            piv.index = [COND_SHORT[c] for c in piv.index]
            piv.columns = [LEVEL_SHORT[lvl] for lvl in piv.columns]
            # For log-loss negative is green (better); for accuracy/F1/recall positive is green
            scale = "RdYlGn_r" if mcol == "weighted_log_loss" else "RdYlGn"
            fig_diff = px.imshow(
                piv,
                text_auto="+.3f",
                color_continuous_scale=scale,
                color_continuous_midpoint=0.0,
                aspect="auto",
                title=f"25-Target Improvement Map ({run_b} − {run_a})",
            )
            fig_diff.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_diff, width="stretch")

    with hr:
        rows_cmp = []
        for cond in CONDITIONS:
            ca = met_a.get("per_condition", {}).get(cond, {})
            cb = met_b.get("per_condition", {}).get(cond, {})
            rows_cmp.append({"Condition": COND_SHORT[cond], "Model": run_a, "Weighted Log-Loss": ca.get("weighted_log_loss", np.nan), "Severe Recall": ca.get("severe_recall", np.nan)})
            rows_cmp.append({"Condition": COND_SHORT[cond], "Model": run_b, "Weighted Log-Loss": cb.get("weighted_log_loss", np.nan), "Severe Recall": cb.get("severe_recall", np.nan)})
        fig_c = px.bar(
            pd.DataFrame(rows_cmp),
            x="Condition",
            y="Weighted Log-Loss",
            color="Model",
            barmode="group",
            title="Per-Condition RSNA Weighted Log-Loss (Lower = Better)",
        )
        fig_c.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_c, width="stretch")


_arena_fragment()
