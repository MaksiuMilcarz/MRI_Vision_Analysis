"""Dashboard 4 — Training Metrics, Learning Curves, 25-Target Error Analysis & Calibration."""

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
from src.ml.ledger import (
    load_ledger,
    load_run_details,
    sync_runs_from_directory,
    sync_runs_from_zip_bytes,
)
from src.preprocess.curate import COND_SHORT, CONDITIONS, LEVEL_SHORT, LEVELS

st.set_page_config(page_title="Training Runs & Metrics", page_icon="📈", layout="wide")
st.title("📈 Training Runs & Model Diagnostics")
st.caption(
    "Inspect epoch-by-epoch learning curves, 25-target accuracy/recall heatmaps, calibration reliability, "
    "confusion matrices, and worst-K validation failures for every local & Google Colab Pro run."
)

EXP_DIR = _REPO_ROOT / "experiments"

with st.sidebar:
    st.header("🔄 Sync Colab Drive Runs")
    if "sync_notice" in st.session_state:
        lvl, msg = st.session_state.pop("sync_notice")
        getattr(st, lvl)(msg)

    up_zip = st.file_uploader(
        "Upload `colab_runs_export.zip`",
        type=["zip"],
        help="Drag & drop the exported Colab runs zip directly — no folder path needed!",
    )
    if up_zip is not None and st.button("Import Uploaded Zip", width="stretch", type="primary"):
        imported = sync_runs_from_zip_bytes(up_zip.getvalue(), EXP_DIR)
        if imported:
            st.session_state["sync_notice"] = ("success", f"Imported {len(imported)} run(s): {', '.join(imported)}")
            st.rerun()
        else:
            st.warning("No valid runs (`config.json` + `metrics.json`) found inside that zip archive.")

    default_ext = "downloads/colab_runs_export" if (_REPO_ROOT / "downloads/colab_runs_export").exists() else ""
    ext_path = st.text_input(
        "Or Folder / `.zip` Path",
        value=default_ext,
        placeholder="downloads/colab_runs_export or ~/Downloads/colab_runs_export.zip",
        help="Accepts ANY nesting depth: `.zip`, parent folder, `runs/` folder, or single run folder.",
    )
    if st.button("Sync External Runs", width="stretch") and ext_path.strip():
        imported = sync_runs_from_directory(ext_path.strip(), EXP_DIR, repo_root=_REPO_ROOT)
        if imported:
            st.session_state["sync_notice"] = ("success", f"Synced {len(imported)} run(s): {', '.join(imported)}")
            st.rerun()
        else:
            st.warning(
                f"No valid runs (`config.json` + `metrics.json`) found at `{ext_path.strip()}`. "
                "Check the path or drag-drop `colab_runs_export.zip` above."
            )
    st.divider()

ledger = load_ledger(EXP_DIR)
if ledger.empty:
    st.info(
        "No runs logged in `experiments/LEDGER.jsonl` yet. Run Baseline 0 (`python -m src.ml.trainer --baseline0`) "
        "or train on Google Colab via `notebooks/colab_baselines_training.ipynb`."
    )
    st.stop()

# Reference Baseline 0 floor if present
b0_rows = ledger[ledger["run_id"] == "baseline0_trivial_prior"]
b0_wll = float(b0_rows.iloc[0]["rsna_weighted_log_loss"]) if not b0_rows.empty else None

with st.sidebar:
    st.header("🧪 Select Run")
    run_labels = [
        f"{r.run_id} | {r.model_family} (WLL {r.rsna_weighted_log_loss:.4f}, {r.device})"
        for r in ledger.itertuples(index=False)
    ]
    sel_idx = st.selectbox("Experiment Run", range(len(run_labels)), format_func=lambda i: run_labels[i])
    active_run_id = str(ledger.iloc[sel_idx]["run_id"])
    active_row = ledger.iloc[sel_idx]

details = load_run_details(active_run_id, EXP_DIR)
cfg = details["config"]
met = details["metrics"]
hist = details["history"]

if not met:
    st.error(f"Metrics file missing for run `{active_run_id}`.")
    st.stop()

# Top KPI Strip
k1, k2, k3, k4, k5, k6 = st.columns(6)
wll_delta = (
    f"{met['rsna_weighted_log_loss'] - b0_wll:+.4f} vs Prior"
    if (b0_wll is not None and active_run_id != "baseline0_trivial_prior")
    else "Analytical Floor"
)
k1.metric("RSNA Weighted Log-Loss", f"{met['rsna_weighted_log_loss']:.4f}", wll_delta, delta_color="inverse")
k2.metric("Overall Accuracy", f"{100.0 * met['accuracy']:.1f}%")
k3.metric("Macro F1", f"{met['macro_f1']:.3f}")
k4.metric("Severe Recall", f"{100.0 * met['severe_recall']:.1f}%", f"Mod {100.0 * met['moderate_recall']:.1f}%")
k5.metric("Calibration (ECE)", f"{met['ece']:.4f}")
k6.metric("Inference Speed", f"{float(cfg.get('infer_ms_per_study', 0.0)):.1f} ms/study", f"{float(cfg.get('num_params_m', 0.0)):.2f}M params")

tab_curves, tab_targets, tab_cal, tab_worst = st.tabs(
    [
        "📉 Learning Curves & Throughput",
        "🎯 25-Target Breakdown (Conditions × Levels)",
        "⚖️ Confusion Matrix & Calibration",
        "🔍 Worst-K Failures & Run Config",
    ]
)

# ======================================================================================
# TAB 1: LEARNING CURVES
# ======================================================================================
with tab_curves:
    if hist.empty or len(hist) < 2:
        st.info(
            f"Run `{active_run_id}` has {len(hist)} logged epoch(s) (analytical baseline or 1-epoch smoke run). "
            "Multi-epoch training curves appear automatically as epochs complete."
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(x=hist["epoch"], y=hist["train_loss"], mode="lines+markers", name="Train Loss", line={"color": "#38BDF8", "width": 2.4})
            )
            fig_loss.add_trace(
                go.Scatter(x=hist["epoch"], y=hist["val_rsna_wll"], mode="lines+markers", name="Val RSNA Weighted Log-Loss", line={"color": "#F59E0B", "width": 2.6})
            )
            if b0_wll is not None:
                fig_loss.add_hline(y=b0_wll, line_dash="dash", line_color="#EF4444", annotation_text=f"Trivial Prior ({b0_wll:.3f})")
            fig_loss.update_layout(**DARK_PLOT_LAYOUT, title="Loss Convergence (Lower = Better)", xaxis_title="Epoch", yaxis_title="Loss", height=380)
            st.plotly_chart(fig_loss, width="stretch")

        with c2:
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_accuracy"], mode="lines+markers", name="Val Accuracy", line={"color": "#22C55E"}))
            fig_m.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_macro_f1"], mode="lines+markers", name="Val Macro F1", line={"color": "#A855F7"}))
            fig_m.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_severe_recall"], mode="lines+markers", name="Val Severe Recall", line={"color": "#EF4444"}))
            fig_m.update_layout(**DARK_PLOT_LAYOUT, title="Validation Clinical Metrics Over Epochs", xaxis_title="Epoch", yaxis_title="Score", yaxis_range=[0, 1.02], height=380)
            st.plotly_chart(fig_m, width="stretch")

        if "lr" in hist.columns and "epoch_sec" in hist.columns:
            c3, c4 = st.columns(2)
            fig_lr = px.line(hist, x="epoch", y="lr", markers=True, title="Learning Rate Schedule")
            fig_lr.update_layout(**DARK_PLOT_LAYOUT, height=260)
            c3.plotly_chart(fig_lr, width="stretch")

            fig_t = px.bar(hist, x="epoch", y="epoch_sec", title=f"Epoch Wall-Clock Time (Total {float(cfg.get('train_time_sec', 0)):.1f}s)")
            fig_t.update_layout(**DARK_PLOT_LAYOUT, height=260)
            c4.plotly_chart(fig_t, width="stretch")

    if not hist.empty:
        with st.expander("Epoch History Table"):
            st.dataframe(hist, width="stretch")

# ======================================================================================
# TAB 2: 25-TARGET HEATMAP + PER-CONDITION / PER-LEVEL CHARTS
# ======================================================================================
with tab_targets:
    pt_df = pd.DataFrame(met.get("per_target", []))
    if not pt_df.empty:

        @st.fragment
        def _target_heatmap_frag() -> None:
            choice = st.radio(
                "Target Metric",
                [
                    ("weighted_log_loss", "RSNA Weighted Log-Loss (Lower = Better)"),
                    ("accuracy", "Accuracy"),
                    ("macro_f1", "Macro F1"),
                    ("severe_recall", "Severe Recall (Sensitivity)"),
                ],
                format_func=lambda x: x[1],
                horizontal=True,
                key=f"hm_sel_{active_run_id}",
            )
            m_col, m_lbl = choice
            piv = pt_df.pivot(index="condition", columns="level", values=m_col).reindex(
                index=list(CONDITIONS), columns=list(LEVELS)
            )
            piv.index = [COND_SHORT[c] for c in piv.index]
            piv.columns = [LEVEL_SHORT[lvl] for lvl in piv.columns]
            scale = "RdYlGn_r" if m_col == "weighted_log_loss" else "RdYlGn"
            fig_hm = px.imshow(piv, text_auto=".3f", color_continuous_scale=scale, aspect="auto", title=f"{active_run_id} — {m_lbl}")
            fig_hm.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_hm, width="stretch")

        _target_heatmap_frag()

    b1, b2 = st.columns(2)
    with b1:
        pc = pd.DataFrame(met.get("per_condition", {})).T.reset_index().rename(columns={"index": "condition"})
        if not pc.empty:
            pc["Condition"] = pc["condition"].map(COND_SHORT)
            melt_c = pc.melt(id_vars="Condition", value_vars=["accuracy", "macro_f1", "severe_recall"], var_name="Metric", value_name="Score")
            fig_pc = px.bar(melt_c, x="Condition", y="Score", color="Metric", barmode="group", title="Performance by Pathology Condition")
            fig_pc.update_layout(**DARK_PLOT_LAYOUT, yaxis_range=[0, 1.05], height=350)
            st.plotly_chart(fig_pc, width="stretch")

    with b2:
        pl = pd.DataFrame(met.get("per_level", {})).T.reset_index().rename(columns={"index": "level"})
        if not pl.empty:
            pl["Level"] = pl["level"].map(LEVEL_SHORT)
            melt_l = pl.melt(id_vars="Level", value_vars=["accuracy", "macro_f1", "severe_recall"], var_name="Metric", value_name="Score")
            fig_pl = px.bar(melt_l, x="Level", y="Score", color="Metric", barmode="group", title="Performance by Lumbar Disc Level")
            fig_pl.update_layout(**DARK_PLOT_LAYOUT, yaxis_range=[0, 1.05], height=350)
            st.plotly_chart(fig_pl, width="stretch")

# ======================================================================================
# TAB 3: CONFUSION MATRIX & CALIBRATION
# ======================================================================================
with tab_cal:
    cm = np.asarray(met.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]), dtype=float)
    labels = ["Normal/Mild", "Moderate", "Severe"]

    cl, cr = st.columns(2)
    with cl:
        norm_cm = st.checkbox("Normalize Confusion Matrix by True Class (%)", value=True)
        if norm_cm:
            row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            disp_cm = 100.0 * cm / row_sums
            fmt = ".1f"
            title_cm = "Row-Normalized Confusion Matrix (%)"
        else:
            disp_cm = cm
            fmt = ".0f"
            title_cm = "Raw Confusion Matrix (Valid Target Predictions)"
        fig_cm = px.imshow(
            disp_cm,
            x=labels,
            y=labels,
            text_auto=fmt,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "True Radiologist Label"},
            title=title_cm,
        )
        fig_cm.update_layout(**DARK_PLOT_LAYOUT, height=390)
        st.plotly_chart(fig_cm, width="stretch")

    with cr:
        cal_df = pd.DataFrame(met.get("calibration_bins", []))
        cal_df = cal_df[cal_df["count"] > 0] if not cal_df.empty else cal_df
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#64748B"}, name="Perfect Calibration"))
        if not cal_df.empty:
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_df["avg_conf"],
                    y=cal_df["avg_acc"],
                    mode="lines+markers",
                    marker={"size": np.clip(np.sqrt(cal_df["count"]) * 1.4, 7, 22), "color": "#38BDF8"},
                    line={"color": "#38BDF8", "width": 2.4},
                    text=[f"n={int(c)}" for c in cal_df["count"]],
                    name=f"Model (ECE={met['ece']:.4f})",
                )
            )
        fig_cal.update_layout(
            **DARK_PLOT_LAYOUT,
            title="Probability Calibration Reliability Diagram",
            xaxis_title="Mean Predicted Confidence",
            yaxis_title="Empirical Accuracy",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1],
            height=390,
        )
        st.plotly_chart(fig_cal, width="stretch")

# ======================================================================================
# TAB 4: WORST-K FAILURES & RUN CONFIG
# ======================================================================================
with tab_worst:
    st.subheader("🚨 Top Worst-K Validation Studies (Highest Weighted Log-Loss)")
    st.caption("Copy any `study_id` below into **Dashboard 2: Single-Study Inspector** to diagnose why the model missed it.")
    worst_df = pd.DataFrame(met.get("worst_studies", []))
    if not worst_df.empty:
        st.dataframe(worst_df, width="stretch")

    st.subheader("⚙️ Run Configuration & Checkpointing Metadata")
    if cfg.get("wandb_url"):
        st.markdown(f"**Weights & Biases Run:** [{cfg['wandb_url']}]({cfg['wandb_url']})")
    st.json(cfg)
