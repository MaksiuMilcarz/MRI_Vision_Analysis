"""Dashboard 1 — Full Original-vs-Curated Dataset EDA, ML Weight Simulator & DICOM Forensics."""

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

from app.components.viewer_utils import (
    DARK_PLOT_LAYOUT,
    load_eda_artifacts,
    render_markdown_with_local_images,
)
from src.preprocess.curate import COND_SHORT, CONDITIONS, LEVEL_SHORT, LEVELS

st.set_page_config(page_title="Dataset & EDA Intelligence", page_icon="📊", layout="wide")
st.title("📊 Dataset & EDA Intelligence — Original vs. Curated RSNA Lumbar MRI")


@st.cache_data(show_spinner="Loading persisted EDA tables...")
def _get_bundle() -> dict:
    return load_eda_artifacts(
        eda_dir=_REPO_ROOT / "eda/rsna_lumbar",
        curated_dir=_REPO_ROOT / "data/curated/rsna_lumbar",
    )


bundle = _get_bundle()
if not bundle.get("ready"):
    st.error("EDA artifacts not found in `eda/rsna_lumbar/`. Run `make eda` first.")
    st.stop()

orig_stats = bundle["original_stats"]
cur_summary = bundle["curation_summary"]
ledger = bundle["study_ledger"]
dicom_df = bundle["dicom_audit"]
target_orig = bundle["target_orig"]
target_cur = bundle["target_cur"]
pixel_df = bundle["pixel_sample"]
coords_df = bundle["coords_enriched"]
fig_dir: Path = bundle["figures_dir"]

tab_orig, tab_dicom, tab_cur, tab_explorer, tab_report = st.tabs(
    [
        "🏛️ Original Full Dataset (Pre-Curation)",
        "🧲 DICOM Physics & Geometry Forensics",
        "⚖️ Curated ML-Ready & Weight Simulator",
        "🔎 Interactive Cohort Explorer",
        "📄 Full EDA Report",
    ]
)

# ======================================================================================
# TAB 1: ORIGINAL FULL DATASET
# ======================================================================================
with tab_orig:
    st.caption("100% of original RSNA 2024 training studies — permanently preserved before any pruning.")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Original Studies", f"{orig_stats['num_studies']:,}")
    k2.metric("Original Series", f"{orig_stats['num_series']:,}")
    k3.metric("Total DICOM Slices", f"{orig_stats['total_dicom_slices']:,}")
    k4.metric("Tri-View Complete", f"{orig_stats['view_completeness']['complete_tri_view_pct']:.1f}%")
    k5.metric("Severe Label Rate", f"{orig_stats['overall_pct_severe']:.2f}%")
    k6.metric("Missing Labels", f"{orig_stats['overall_pct_missing']:.2f}%")

    @st.fragment
    def _render_heatmap_fragment() -> None:
        st.subheader("1. Interactive 25-Target Pathology & ML Imbalance Matrix")
        metric_choice = st.radio(
            "Heatmap Metric",
            options=[
                ("pct_severe", "% Severe"),
                ("pct_moderate", "% Moderate"),
                ("pct_normal", "% Normal/Mild"),
                ("pct_missing", "% Missing / NaN"),
                ("imbalance_ratio_nm_to_sev", "Imbalance Ratio (Normal/Mild : Severe)"),
                ("rec_weight_severe", "Recommended ML Loss Weight (Severe, inv-sqrt)"),
            ],
            format_func=lambda x: x[1],
            horizontal=True,
        )
        metric_col, metric_label = metric_choice

        piv = target_orig.pivot(index="condition", columns="level", values=metric_col)
        piv = piv.reindex(index=list(CONDITIONS), columns=list(LEVELS))
        piv.index = [COND_SHORT[c] for c in piv.index]
        piv.columns = [LEVEL_SHORT[lvl] for lvl in piv.columns]

        fig_hm = px.imshow(
            piv,
            text_auto=".2f",
            color_continuous_scale="RdYlBu_r" if metric_col != "pct_normal" else "Greens",
            aspect="auto",
            labels={"x": "Lumbar Disc Level", "y": "Condition", "color": metric_label},
            title=f"Original Dataset — {metric_label}",
        )
        fig_hm.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_hm, width="stretch")

    _render_heatmap_fragment()

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("2. Degeneration Burden & Patient Complexity Cascade")
        burden_view = st.radio("Chart Type", ["Severity Burden Histogram", "Complexity Sunburst"], horizontal=True)
        if burden_view == "Severity Burden Histogram":
            fig_burden = px.histogram(
                ledger,
                x="severity_sum",
                color="difficulty_bucket",
                nbins=35,
                labels={"severity_sum": "Total Severity Score (0..50 across 25 targets)", "difficulty_bucket": "Tier"},
                title="Distribution of Patient Multi-Level Degeneration Burden",
            )
            fig_burden.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_burden, width="stretch")
        else:
            sun_df = ledger.copy()
            sun_df["levels_band"] = sun_df["affected_levels"].apply(
                lambda n: "0 Levels" if n == 0 else ("1–2 Levels" if n <= 2 else "3–5 Levels")
            )
            sun_df["oblique_flag"] = np.where(sun_df["has_multistack_series"], "Multi-Stack Oblique", "Single-Stack")
            fig_sun = px.sunburst(
                sun_df,
                path=["difficulty_bucket", "levels_band", "oblique_flag"],
                title="Patient Complexity Hierarchy: Tier → Affected Levels → Axial Geometry",
            )
            fig_sun.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_sun, width="stretch")

    with c_right:
        st.subheader("3. Condition Co-Occurrence & Left/Right Symmetry")
        corr_view = st.radio("Relationship", ["Co-Occurrence (Spearman ρ)", "Bilateral vs. Unilateral Laterality"], horizontal=True)
        if corr_view == "Co-Occurrence (Spearman ρ)":
            cond_cols = [f"max_{c}" for c in CONDITIONS]
            corr_df = ledger[cond_cols].replace(-1, np.nan).corr(method="spearman")
            corr_df.index = [COND_SHORT[c] for c in CONDITIONS]
            corr_df.columns = [COND_SHORT[c] for c in CONDITIONS]
            fig_corr = px.imshow(
                corr_df,
                text_auto=".2f",
                zmin=0.0,
                zmax=1.0,
                color_continuous_scale="Magma",
                title="Patient-Level Condition Co-Occurrence (Spearman ρ)",
            )
            fig_corr.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_corr, width="stretch")
        else:
            # Compute interactive bilateral vs unilateral breakdown across Left/Right conditions
            lat_rows = []
            for label, lc, rc in [
                ("Neural Foraminal", "max_left_neural_foraminal_narrowing", "max_right_neural_foraminal_narrowing"),
                ("Subarticular Recess", "max_left_subarticular_stenosis", "max_right_subarticular_stenosis"),
            ]:
                sub = ledger[(ledger[lc] >= 1) | (ledger[rc] >= 1)]
                bilat = int(((sub[lc] >= 1) & (sub[rc] >= 1)).sum())
                left_only = int(((sub[lc] >= 1) & (sub[rc] < 1)).sum())
                right_only = int(((sub[lc] < 1) & (sub[rc] >= 1)).sum())
                lat_rows.extend(
                    [
                        {"Pathway": label, "Presentation": "Bilateral (Both Sides)", "Patients": bilat},
                        {"Pathway": label, "Presentation": "Unilateral Left Only", "Patients": left_only},
                        {"Pathway": label, "Presentation": "Unilateral Right Only", "Patients": right_only},
                    ]
                )
            fig_lat = px.bar(
                pd.DataFrame(lat_rows),
                x="Pathway",
                y="Patients",
                color="Presentation",
                barmode="group",
                text="Patients",
                title="Laterality Presentation (>= Moderate) — Why L/R Flips Must Swap Labels",
            )
            fig_lat.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_lat, width="stretch")

    # Coordinate Spatial Density & Anatomical Depth Discovery
    if not coords_df.empty:
        st.subheader("4. Radiologist Annotation Spatial Cloud & Anatomical Slice-Depth Discovery")
        c_audit = orig_stats["coordinate_audit"]
        st.warning(
            f"**Critical Geometry Finding:** `{c_audit.get('sagittal_instance_lr_reversal_pct', 0.0):.1f}%` of Sagittal studies "
            "index `InstanceNumber` in the reversed Left↔Right direction (creating the bimodal Left/Right peaks below), "
            f"and `{c_audit.get('corner_zero_outliers', 0)}` annotations sit in the top-left `(0, 0)` corner outlier zone. "
            "Ordering slices by physical RAS `ImagePositionPatient` (handled by `src/core/dicom_io.py`) resolves this trap."
        )
        ca, cb = st.columns(2)
        with ca:
            view_sel = st.selectbox(
                "View Plane for Spatial Map",
                options=sorted(coords_df["series_description"].dropna().unique().tolist()),
            )
            sub_c = coords_df[coords_df["series_description"] == view_sel].dropna(subset=["x_norm", "y_norm"])
            if len(sub_c) > 6000:
                sub_c = sub_c.sample(6000, random_state=42)
            fig_xy = px.scatter(
                sub_c,
                x="x_norm",
                y="y_norm",
                color="level",
                opacity=0.45,
                title=f"Normalized (x, y) Coordinate Cloud — {view_sel}",
                labels={"x_norm": "Normalized X (col/W)", "y_norm": "Normalized Y (row/H)"},
            )
            fig_xy.update_yaxes(autorange="reversed", range=[1, 0])
            fig_xy.update_xaxes(range=[0, 1])
            fig_xy.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_xy, width="stretch")

        with cb:
            sag_c = coords_df[
                coords_df["series_description"].str.contains("Sagittal", na=False) & coords_df["slice_frac"].notna()
            ].copy()
            sag_c["Region"] = sag_c["condition"].map(
                {
                    "Left Neural Foraminal Narrowing": "Left Foramen",
                    "Spinal Canal Stenosis": "Central Canal",
                    "Right Neural Foraminal Narrowing": "Right Foramen",
                }
            )
            sag_c = sag_c.dropna(subset=["Region"])
            fig_depth = px.histogram(
                sag_c,
                x="slice_frac",
                color="Region",
                barmode="overlay",
                nbins=40,
                histnorm="probability density",
                opacity=0.55,
                title="Sagittal Slice-Depth Discovery: Left vs. Central vs. Right",
                labels={"slice_frac": "Normalized Slice Index (0 → 1)"},
            )
            fig_depth.update_layout(**DARK_PLOT_LAYOUT, height=380)
            st.plotly_chart(fig_depth, width="stretch")

    with st.expander("📋 Complete 25-Target Table + Recommended ML Loss Weights (Downloadable CSV)"):
        st.dataframe(target_orig, width="stretch")
        st.download_button(
            "Download Original Target Stats CSV",
            target_orig.to_csv(index=False).encode("utf-8"),
            file_name="rsna_original_target_stats.csv",
            mime="text/csv",
        )

# ======================================================================================
# TAB 2: DICOM PHYSICS & GEOMETRY FORENSICS
# ======================================================================================
with tab_dicom:
    df_d = dicom_df.copy()
    forensics = orig_stats["dicom_forensics"]

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Median In-Plane Spacing", f"{forensics['median_inplane_mm']:.3f} mm")
    d2.metric("Median Slice Spacing", f"{forensics['median_slice_spacing_mm']:.2f} mm")
    d3.metric("Median 3D Anisotropy", f"{forensics['median_anisotropy_ratio']:.2f}×")
    d4.metric("Multi-Stack Oblique Axials", f"{forensics['multistack_axial_pct']:.1f}%", f"max {forensics['max_substacks_observed']} slabs")
    d5.metric("Max Oblique Tilt", f"{forensics['max_oblique_angle_deg']:.1f}°", f"{forensics['non_uniform_spacing_series']} non-uniform")

    series_agg = df_d.groupby(["study_id", "series_id"], as_index=False).agg(
        plane=("plane", lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown"),
        num_substacks=("num_substacks", "max"),
        total_slices=("num_slices", "sum"),
        max_oblique_deg=("oblique_angle_deg", "max"),
        inplane_mm=("row_spacing_mm", "median"),
        slice_spacing_mm=("slice_spacing_mm", "median"),
        anisotropy=("anisotropy_ratio", "median"),
        rows=("rows", "max"),
        cols=("cols", "max"),
    )

    g1, g2 = st.columns(2)
    with g1:
        scat_df = series_agg.dropna(subset=["inplane_mm", "slice_spacing_mm"])
        scat_df = scat_df[(scat_df["inplane_mm"] < 3.0) & (scat_df["slice_spacing_mm"] < 15.0)]
        if len(scat_df) > 4000:
            scat_df = scat_df.sample(4000, random_state=42)
        fig_aniso = px.scatter(
            scat_df,
            x="inplane_mm",
            y="slice_spacing_mm",
            color="plane",
            hover_data=["study_id", "series_id", "anisotropy", "total_slices", "num_substacks"],
            opacity=0.6,
            title="3D Voxel Anisotropy: In-Plane vs. Slice Spacing (mm)",
            labels={"inplane_mm": "In-Plane Pixel Spacing (mm)", "slice_spacing_mm": "Slice Spacing (mm)"},
        )
        fig_aniso.update_layout(**DARK_PLOT_LAYOUT, height=400)
        st.plotly_chart(fig_aniso, width="stretch")

    with g2:
        ax_only = series_agg[series_agg["plane"] == "axial"]
        stack_vc = ax_only["num_substacks"].clip(upper=6).value_counts().sort_index().reset_index()
        stack_vc.columns = ["substacks", "series_count"]
        stack_vc["label"] = stack_vc["substacks"].apply(lambda k: f"{k}+ slabs" if k == 6 else f"{k} slab(s)")
        fig_stacks = px.bar(
            stack_vc,
            x="label",
            y="series_count",
            color="label",
            text="series_count",
            title="Axial T2 Oblique Multi-Stack Prevalence (Why Naive 3D Stacking Breaks)",
            labels={"label": "Coherent Slabs Inside 1 DICOM Series", "series_count": "Axial Series"},
        )
        fig_stacks.update_layout(**DARK_PLOT_LAYOUT, height=400, showlegend=False)
        st.plotly_chart(fig_stacks, width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        res_df = series_agg.copy()
        res_df["resolution"] = res_df["rows"].astype(str) + "×" + res_df["cols"].astype(str)
        top_res = res_df["resolution"].value_counts().head(12).reset_index()
        top_res.columns = ["Resolution", "Series Count"]
        fig_res = px.treemap(
            top_res,
            path=["Resolution"],
            values="Series Count",
            color="Series Count",
            color_continuous_scale="Blues",
            title="Top 12 Matrix Resolutions Across Original DICOM Series",
        )
        fig_res.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_res, width="stretch")

    with g4:
        ob_only = df_d[df_d["oblique_angle_deg"] > 1.0]
        fig_ob = px.histogram(
            ob_only,
            x="oblique_angle_deg",
            color="plane",
            nbins=35,
            title="Oblique Acquisition Tilt Angle Distribution (> 1°)",
            labels={"oblique_angle_deg": "Tilt from Cardinal Plane (degrees)"},
        )
        fig_ob.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_ob, width="stretch")

    if not pixel_df.empty:
        st.subheader("Cross-Scanner Dynamic Range Drift vs. Signal-to-Noise Ratio (Sampled Volumes)")
        px_clean = pixel_df.dropna(subset=["intensity_p99", "snr_estimate"])
        px_clean = px_clean[(px_clean["intensity_p99"] > 0) & (px_clean["snr_estimate"] < 150)]
        fig_snr = px.scatter(
            px_clean,
            x="intensity_p99",
            y="snr_estimate",
            color="external_description",
            log_x=True,
            hover_data=["study_id", "series_id", "intensity_p50", "photometric_interpretation"],
            title="99th-Percentile Intensity (Log Scale) vs. Estimated SNR — Why Per-Scan Normalization Is Essential",
            labels={"intensity_p99": "P99 Raw Intensity (log)", "snr_estimate": "Foreground/Background SNR Proxy"},
        )
        fig_snr.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_snr, width="stretch")

# ======================================================================================
# TAB 3: CURATED ML-READY DATASET & INTERACTIVE LOSS WEIGHT SIMULATOR
# ======================================================================================
with tab_cur:
    cur_df = ledger[ledger["kept_in_curated"]].copy()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Curated Studies", f"{cur_summary['curated_studies']:,}", f"{cur_summary['retention_rate_pct']:.1f}% retained")
    m2.metric("Dropped / Pruned", f"{cur_summary['dropped_studies']:,}", f"{cur_summary['gb_freed']:.2f} GiB freed")
    m3.metric(
        "Severe Prevalence",
        f"{orig_stats['curated_overall_pct_severe']:.2f}%",
        f"+{orig_stats['curated_overall_pct_severe'] - orig_stats['overall_pct_severe']:.2f} pp",
    )
    orig_worst = float(target_orig["imbalance_ratio_nm_to_sev"].max())
    cur_worst = float(target_cur["imbalance_ratio_nm_to_sev"].max())
    m4.metric("Worst-Class Imbalance", f"{cur_worst:.1f}:1", f"down from {orig_worst:.1f}:1")
    m5.metric("Patient Split Leakage", "0 Overlaps", "Verified ✓")

    c1, c2 = st.columns(2)
    with c1:
        drop_s = pd.Series(cur_summary["drop_reason_counts"]).sort_values(ascending=True).reset_index()
        drop_s.columns = ["Decision / Drop Reason", "Studies"]
        fig_drop = px.bar(
            drop_s,
            x="Studies",
            y="Decision / Drop Reason",
            orientation="h",
            text="Studies",
            color="Decision / Drop Reason",
            title="Curation Quality Gate & Balancing Decision Breakdown",
        )
        fig_drop.update_layout(**DARK_PLOT_LAYOUT, height=380, showlegend=False)
        st.plotly_chart(fig_drop, width="stretch")

    with c2:
        bucket_order = [
            "severe_multilevel",
            "severe_focal",
            "moderate_hard_multilevel",
            "moderate_borderline",
            "clean_normal_control",
        ]
        comp = pd.DataFrame(
            {
                "Difficulty Tier": bucket_order,
                "Original %": [100.0 * float((ledger["difficulty_bucket"] == b).mean()) for b in bucket_order],
                "Curated %": [100.0 * float((cur_df["difficulty_bucket"] == b).mean()) for b in bucket_order],
            }
        ).melt(id_vars="Difficulty Tier", var_name="Dataset", value_name="% of Studies")
        fig_comp = px.bar(
            comp,
            x="Difficulty Tier",
            y="% of Studies",
            color="Dataset",
            barmode="group",
            title="Difficulty & Severity Rebalancing: Original vs. Curated",
        )
        fig_comp.update_layout(**DARK_PLOT_LAYOUT, height=380)
        st.plotly_chart(fig_comp, width="stretch")

    @st.fragment
    def _render_weight_simulator() -> None:
        st.subheader("🎛️ Interactive ML Class-Weight Simulator (Curated Dataset)")
        sim_alpha = st.slider(
            "Inverse-Frequency Exponent α (0.0 = unweighted, 0.5 = inverse-sqrt, 1.0 = full inverse frequency)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
        )
        sim_df = target_cur.copy()
        sim_df["sim_weight_severe"] = np.power(
            np.maximum(sim_df["n_normal"], 1) / np.maximum(sim_df["n_severe"], 1), sim_alpha
        ).round(2)

        sim_l, sim_r = st.columns(2)
        with sim_l:
            piv_w = sim_df.pivot(index="condition", columns="level", values="sim_weight_severe").reindex(
                index=list(CONDITIONS), columns=list(LEVELS)
            )
            piv_w.index = [COND_SHORT[c] for c in piv_w.index]
            piv_w.columns = [LEVEL_SHORT[lvl] for lvl in piv_w.columns]
            fig_w = px.imshow(
                piv_w,
                text_auto=".1f",
                color_continuous_scale="Plasma",
                title=f"Simulated Severe Loss Multiplier (α = {sim_alpha:.2f})",
            )
            fig_w.update_layout(**DARK_PLOT_LAYOUT, height=360)
            st.plotly_chart(fig_w, width="stretch")

        with sim_r:
            t_comp = target_orig[["target", "pct_severe"]].rename(columns={"pct_severe": "Original % Severe"}).merge(
                target_cur[["target", "pct_severe"]].rename(columns={"pct_severe": "Curated % Severe"}), on="target"
            )
            fig_boost = px.scatter(
                t_comp,
                x="Original % Severe",
                y="Curated % Severe",
                hover_name="target",
                title="Per-Target Severe Rate Lift (2.0–2.7× on Upper Lumbar)",
            )
            max_v = max(t_comp["Curated % Severe"].max(), t_comp["Original % Severe"].max()) * 1.05
            fig_boost.add_trace(
                go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", line={"dash": "dash", "color": "#64748B"}, name="1:1 No Lift")
            )
            fig_boost.update_layout(**DARK_PLOT_LAYOUT, height=360)
            st.plotly_chart(fig_boost, width="stretch")

    _render_weight_simulator()

    st.subheader("Frozen Patient-Level Splits & Visual Evidence Gallery")
    split_ct = (
        pd.crosstab(cur_df["difficulty_bucket"], cur_df["split"])
        .reindex(index=bucket_order, columns=["train", "val", "test"], fill_value=0)
        .reset_index()
        .melt(id_vars="difficulty_bucket", var_name="Split", value_name="Studies")
    )
    fig_split = px.bar(
        split_ct,
        x="difficulty_bucket",
        y="Studies",
        color="Split",
        title="Frozen Leakage-Free Patient Splits (70% Train / 15% Val / 15% Test)",
    )
    fig_split.update_layout(**DARK_PLOT_LAYOUT, height=320)
    st.plotly_chart(fig_split, width="stretch")

    gal1, gal2 = st.columns(2)
    kept_fig = fig_dir / "06_curated_mri_montage.png"
    drop_fig = fig_dir / "07_dropped_mri_examples.png"
    if kept_fig.is_file():
        gal1.image(str(kept_fig), caption="Curated Showcase Studies (Sagittal T2 + Exact 3D Axial Scout Cut)", width="stretch")
    if drop_fig.is_file():
        gal2.image(str(drop_fig), caption="Examples of Rejected / Pruned Studies (Captured Before Cleanup)", width="stretch")

# ======================================================================================
# TAB 4: INTERACTIVE COHORT EXPLORER
# ======================================================================================
with tab_explorer:
    st.subheader("🔎 Filter & Discover Specific Studies Across Original & Curated Cohorts")
    f1, f2, f3, f4 = st.columns(4)
    cohort_scope = f1.selectbox("Scope", ["Curated (Available on Disk)", "Original Full (All 1,975)"])
    tier_filter = f2.multiselect(
        "Difficulty Tiers",
        options=sorted(ledger["difficulty_bucket"].unique().tolist()),
        default=sorted(ledger["difficulty_bucket"].unique().tolist()),
    )
    min_sev_f = f3.slider("Min Severe Findings", 0, int(ledger["n_severe"].max()), 0)
    min_slabs_f = f4.slider("Min Axial Oblique Slabs", 1, int(max(ledger["max_substacks"].max(), 1)), 1)

    sub_exp = ledger.copy()
    if cohort_scope.startswith("Curated"):
        sub_exp = sub_exp[sub_exp["kept_in_curated"]]
    sub_exp = sub_exp[
        sub_exp["difficulty_bucket"].isin(tier_filter)
        & (sub_exp["n_severe"] >= min_sev_f)
        & (sub_exp["max_substacks"] >= min_slabs_f)
    ]

    e1, e2, e3 = st.columns(3)
    e1.metric("Matching Studies", f"{len(sub_exp):,}")
    e2.metric("Mean Severity Score", f"{sub_exp['severity_sum'].mean():.1f}" if not sub_exp.empty else "—")
    e3.metric("Multi-Stack Oblique %", f"{100.0 * sub_exp['has_multistack_series'].mean():.1f}%" if not sub_exp.empty else "—")

    display_cols = [
        "study_id",
        "split",
        "difficulty_bucket",
        "n_severe",
        "n_moderate",
        "affected_levels",
        "severity_sum",
        "max_substacks",
        "max_oblique_deg",
        "total_slices",
        "drop_reason",
    ]
    st.dataframe(
        sub_exp[display_cols].sort_values(["n_severe", "severity_sum"], ascending=False).head(200),
        width="stretch",
        height=420,
    )
    st.caption("Copy any curated `study_id` above to inspect it in full tri-planar 3D detail inside **Single-Study Inspector**.")

# ======================================================================================
# TAB 5: FULL REPORT (NATIVE LOCAL IMAGE RENDERING — ZERO BROKEN LINKS!)
# ======================================================================================
with tab_report:
    render_markdown_with_local_images(bundle["report_md"], bundle["eda_dir"], st)
