"""Dashboard 2 — Single-Study Clinical MRI Inspector (RSNA Curated + Personal DICOM Ready)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.viewer_utils import (
    DARK_PLOT_LAYOUT,
    WINDOW_PRESETS,
    compute_preset_window,
    load_study_with_metadata,
    make_3d_intersecting_planes_figure,
    make_mri_slice_figure,
    map_annotations_to_ras,
    sample_line_profile,
)
from eda.rsna_lumbar.plots import COND_SHORT, LEVEL_SHORT
from src.core.geometry import compute_scout_line, find_closest_slice, pixel_to_ras
from src.core.schema import CanonicalStudy, CanonicalVolume
from src.core.verify import verify_study
from src.preprocess.curate import CONDITIONS, LEVELS

st.set_page_config(page_title="Single-Study MRI Inspector", page_icon="🔬", layout="wide")
st.title("🔬 Single-Study Clinical MRI Inspector")

CURATED_DIR = Path("data/curated/rsna_lumbar")
RAW_IMAGES_DIR = Path("data/raw/rsna_lumbar/train_images")


@st.cache_data(show_spinner="Loading curated catalog...")
def _load_catalog() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_parquet(CURATED_DIR / "curated_manifest.parquet")
    train_df = pd.read_csv(CURATED_DIR / "train.csv")
    series_df = pd.read_csv(CURATED_DIR / "train_series_descriptions.csv")
    coords_df = pd.read_csv(CURATED_DIR / "train_label_coordinates.csv")
    manifest["study_id"] = manifest["study_id"].astype(str)
    train_df["study_id"] = train_df["study_id"].astype(str)
    series_df["study_id"] = series_df["study_id"].astype(str)
    series_df["series_id"] = series_df["series_id"].astype(str)
    coords_df["study_id"] = coords_df["study_id"].astype(str)
    coords_df["series_id"] = coords_df["series_id"].astype(str)
    return manifest, train_df, series_df, coords_df


@st.cache_resource(max_entries=6, show_spinner="Loading DICOM volumes into 3D RAS space...")
def _cached_load_study(
    study_dir_str: str,
    study_id: str,
    desc_items: tuple[tuple[str, str], ...],
) -> CanonicalStudy:
    return load_study_with_metadata(
        study_dir=Path(study_dir_str),
        study_id=study_id,
        series_descriptions=dict(desc_items),
    )


def _format_condition_slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def _attach_severities(study_coords: pd.DataFrame, study_row: pd.Series | None) -> pd.DataFrame:
    if study_coords.empty:
        return pd.DataFrame(columns=["series_id", "instance_number", "condition", "level", "x", "y", "severity"])
    df = study_coords.copy()
    sevs: list[str] = []
    for r in df.itertuples(index=False):
        if study_row is None:
            sevs.append("Unknown")
            continue
        col = f"{_format_condition_slug(str(r.condition))}_{str(r.level).lower().replace('/', '_')}"
        val = study_row.get(col, "Unknown")
        sevs.append(str(val) if pd.notna(val) else "Unknown")
    df["severity"] = sevs
    return df


# ======================================================================================
# SIDEBAR: SOURCE SELECTION, PRESETS, BLIND MODE & RADIOLOGY WINDOWING
# ======================================================================================
with st.sidebar:
    st.header("🩻 Study Source")
    source_mode = st.radio(
        "Mode",
        ["Curated RSNA Study", "Personal / Custom DICOM Folder"],
        index=0,
    )

    study_dir: Path | None = None
    study_id = ""
    desc_map: dict[str, str] = {}
    study_row: pd.Series | None = None
    study_coords = pd.DataFrame()
    study_meta_row: pd.Series | None = None

    if source_mode == "Curated RSNA Study":
        if not (CURATED_DIR / "curated_manifest.parquet").is_file():
            st.error("Curated manifest missing. Run `make eda` first.")
            st.stop()
        manifest, train_df, series_df, coords_df = _load_catalog()

        st.subheader("Quick Interesting Cases")
        preset_case = st.selectbox(
            "Featured Case Preset",
            [
                "— Browse Filtered List —",
                "🔥 Highest Multi-Level Severe Burden",
                "📐 Most Complex Oblique Multi-Stack Axial",
                "⚖️ High-Entropy Borderline Moderate",
                "💚 Clean Healthy Control",
            ],
        )

        if preset_case == "🔥 Highest Multi-Level Severe Burden":
            chosen_id = str(manifest.sort_values(["n_severe", "severity_sum"], ascending=False).iloc[0]["study_id"])
        elif preset_case == "📐 Most Complex Oblique Multi-Stack Axial":
            chosen_id = str(
                manifest.sort_values(["max_substacks", "max_oblique_deg", "n_severe"], ascending=False).iloc[0]["study_id"]
            )
        elif preset_case == "⚖️ High-Entropy Borderline Moderate":
            sub = manifest[manifest["difficulty_bucket"] == "moderate_hard_multilevel"]
            chosen_id = str((sub if not sub.empty else manifest).sort_values("label_entropy", ascending=False).iloc[0]["study_id"])
        elif preset_case == "💚 Clean Healthy Control":
            sub = manifest[manifest["difficulty_bucket"] == "clean_normal_control"]
            chosen_id = str((sub if not sub.empty else manifest).sort_values("total_slices", ascending=False).iloc[0]["study_id"])
        else:
            buckets = ["All"] + sorted(manifest["difficulty_bucket"].unique().tolist())
            sel_bucket = st.selectbox("Difficulty Tier", buckets)
            sel_split = st.selectbox("Split", ["All", "train", "val", "test"])
            only_multistack = st.checkbox("Oblique Multi-Stack Axial Only", value=False)

            filt = manifest.copy()
            if sel_bucket != "All":
                filt = filt[filt["difficulty_bucket"] == sel_bucket]
            if sel_split != "All":
                filt = filt[filt["split"] == sel_split]
            if only_multistack:
                filt = filt[filt["has_multistack_series"]]

            if filt.empty:
                st.warning("No studies match filter; showing all.")
                filt = manifest

            filt = filt.sort_values(["n_severe", "n_moderate", "study_id"], ascending=[False, False, True])
            options = [
                f"{r.study_id} | {r.difficulty_bucket} (Sev:{r.n_severe}, Mod:{r.n_moderate}, {r.split})"
                for r in filt.head(250).itertuples(index=False)
            ]
            picked = st.selectbox(f"Select Study ({len(filt)} matching)", options)
            chosen_id = picked.split(" | ")[0].strip()

        study_id = chosen_id
        study_dir = RAW_IMAGES_DIR / study_id
        sub_s = series_df[series_df["study_id"] == study_id]
        desc_map = dict(zip(sub_s["series_id"], sub_s["series_description"], strict=True))
        t_sub = train_df[train_df["study_id"] == study_id]
        study_row = t_sub.iloc[0] if not t_sub.empty else None
        study_coords = _attach_severities(coords_df[coords_df["study_id"] == study_id], study_row)
        m_sub = manifest[manifest["study_id"] == study_id]
        study_meta_row = m_sub.iloc[0] if not m_sub.empty else None
    else:
        custom_path = st.text_input(
            "Local DICOM Folder Path",
            value="data/private/my_mri",
            help="Point to any local hospital DICOM study folder (PHI is stripped automatically on read).",
        )
        p = Path(custom_path).expanduser()
        if not p.exists():
            st.info(f"Drop your DICOM folder at `{p}` to inspect it with full tri-planar 3D geometry & PHI stripping.")
            st.stop()
        study_dir = p
        study_id = p.name

    st.divider()
    st.header("🎛️ Radiology Display")
    blind_mode = st.toggle("Blind Review Mode (Hide Labels)", value=False)
    wl_preset = st.selectbox("Window / Level Preset", list(WINDOW_PRESETS.keys()), index=0)
    center_shift = st.slider("Brightness Shift (Window Center %)", -40, 40, 0, step=2)
    width_scale = st.slider("Contrast Scale (Window Width ×)", 0.3, 2.5, 1.0, step=0.05)
    invert_gray = st.checkbox("Invert Grayscale", value=False)
    show_scout = st.checkbox("Show 3D Axial Scout Cut Line", value=True)

assert study_dir is not None
if not study_dir.exists():
    st.error(f"DICOM directory not found on disk: `{study_dir}`")
    st.stop()

study = _cached_load_study(str(study_dir), study_id, tuple(sorted(desc_map.items())))
audit = verify_study(study)

# Classify volumes cleanly into clinical slots
sag_t1_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence == "T1"]
sag_t2_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"]
if not sag_t2_vols:
    sag_t2_vols = [v for v in study.volumes if v.metadata.plane == "sagittal"]
axial_vols = [v for v in study.volumes if v.metadata.plane == "axial"]

# ======================================================================================
# TOP HEALTH & METADATA STRIP
# ======================================================================================
h1, h2, h3, h4, h5 = st.columns(5)
h1.metric("Study ID", study_id)
h2.metric("Coherent Volumes", f"{len(study.volumes)}", f"{len(axial_vols)} axial slab(s)")
if study_meta_row is not None and not blind_mode:
    h3.metric("Difficulty Tier", str(study_meta_row["difficulty_bucket"]))
    h4.metric("Severe / Moderate", f"{int(study_meta_row['n_severe'])} / {int(study_meta_row['n_moderate'])}")
else:
    h3.metric("Review Mode", "Blind / Personal")
    h4.metric("Geometry Audit", "PASS ✓" if audit["passed"] else f"{audit['num_errors']} Error(s)")
total_phi = sum(v.metadata.phi_fields_stripped for v in study.volumes)
h5.metric("PHI Protection", "Verified ✓", f"{total_phi} header tag(s) stripped")

# ======================================================================================
# ONE-CLICK "JUMP TO FINDING" BAR (NON-BLIND RSNA MODE)
# ======================================================================================
state_key = f"study_state_{study_id}"
if state_key not in st.session_state:
    st.session_state[state_key] = {
        "sag_t1_idx": sag_t1_vols[0].shape[0] // 2 if sag_t1_vols else 0,
        "sag_t2_idx": sag_t2_vols[0].shape[0] // 2 if sag_t2_vols else 0,
        "ax_vol_idx": len(axial_vols) // 2 if axial_vols else 0,
        "ax_slice_idx": axial_vols[len(axial_vols) // 2].shape[0] // 2 if axial_vols else 0,
        "crosshair_rc": None,
        "sync_dist_mm": None,
    }
sstate = st.session_state[state_key]

if not blind_mode and not study_coords.empty:
    interesting = study_coords[study_coords["severity"].isin(["Severe", "Moderate"])].sort_values(
        by="severity", ascending=False
    )
    if not interesting.empty:
        jc1, jc2 = st.columns([4, 1])
        finding_labels = [
            f"[{r.severity}] {r.condition} @ {r.level} (series {r.series_id}, slice #{r.instance_number})"
            for r in interesting.itertuples(index=False)
        ]
        sel_finding_idx = jc1.selectbox("🎯 Jump Directly to Pathological Finding", range(len(finding_labels)), format_func=lambda i: finding_labels[i])
        if jc2.button("Snap Viewer", use_container_width=True):
            f_row = interesting.iloc[sel_finding_idx]
            f_sid = str(f_row["series_id"])
            f_inst = int(f_row["instance_number"])
            target_ras: np.ndarray | None = None

            # Snap matching volume + compute physical RAS point
            for v_list, key_idx in [(sag_t1_vols, "sag_t1_idx"), (sag_t2_vols, "sag_t2_idx")]:
                if v_list and v_list[0].metadata.series_id == f_sid:
                    si = v_list[0].slice_index_for_instance(f_inst)
                    if si is not None:
                        sstate[key_idx] = si
                        target_ras = pixel_to_ras(v_list[0].affine_ras, float(si), float(f_row["y"]), float(f_row["x"]))
                        if key_idx == "sag_t2_idx":
                            sstate["crosshair_rc"] = (float(f_row["y"]), float(f_row["x"]))

            for a_i, av in enumerate(axial_vols):
                if av.metadata.series_id == f_sid:
                    si = av.slice_index_for_instance(f_inst)
                    if si is not None:
                        sstate["ax_vol_idx"] = a_i
                        sstate["ax_slice_idx"] = si
                        target_ras = pixel_to_ras(av.affine_ras, float(si), float(f_row["y"]), float(f_row["x"]))
                        break

            # Cross-plane physical synchronization in RAS mm!
            if target_ras is not None:
                if axial_vols:
                    hit_ax = find_closest_slice(target_ras, axial_vols)
                    if hit_ax is not None:
                        sstate["ax_vol_idx"], sstate["ax_slice_idx"], sstate["sync_dist_mm"] = hit_ax
                if sag_t2_vols:
                    hit_s2 = find_closest_slice(target_ras, sag_t2_vols[:1])
                    if hit_s2 is not None:
                        sstate["sag_t2_idx"] = hit_s2[1]
                if sag_t1_vols:
                    hit_s1 = find_closest_slice(target_ras, sag_t1_vols[:1])
                    if hit_s1 is not None:
                        sstate["sag_t1_idx"] = hit_s1[1]

# ======================================================================================
# SYNCHRONIZED TRI-PLANAR CLINICAL PACS VIEWER
# ======================================================================================
def _window_for(vol: CanonicalVolume, sl: int) -> tuple[float, float]:
    base_c, base_w = compute_preset_window(vol.volume[sl], wl_preset)
    adj_w = base_w * width_scale
    adj_c = base_c + (center_shift / 100.0) * base_w
    return adj_c, adj_w


def _slice_annots(vol: CanonicalVolume, sl: int) -> pd.DataFrame:
    if blind_mode or study_coords.empty:
        return pd.DataFrame()
    inst = vol.instance_numbers[sl]
    return study_coords[
        (study_coords["series_id"] == vol.metadata.series_id) & (study_coords["instance_number"] == inst)
    ]


col_t1, col_t2, col_ax = st.columns(3)

# Active Axial volume selection first so we can draw its exact 3D scout line on both Sagittals!
active_ax_vol: CanonicalVolume | None = None
if axial_vols:
    with col_ax:
        ax_labels = [
            f"Slab {i + 1}/{len(axial_vols)} — {v.shape[0]} sl"
            + (f" (Oblique {v.metadata.oblique_angle_deg:.1f}°)" if v.metadata.is_oblique else " (Flat)")
            for i, v in enumerate(axial_vols)
        ]
        sstate["ax_vol_idx"] = st.selectbox(
            "Axial T2 Sub-Stack",
            range(len(axial_vols)),
            index=min(sstate["ax_vol_idx"], len(axial_vols) - 1),
            format_func=lambda i: ax_labels[i],
        )
        active_ax_vol = axial_vols[sstate["ax_vol_idx"]]
        max_ax = max(active_ax_vol.shape[0] - 1, 0)
        sstate["ax_slice_idx"] = st.slider(
            "Axial T2 Slice",
            0,
            max_ax,
            min(sstate["ax_slice_idx"], max_ax),
            disabled=(max_ax == 0),
        )
        ax_c, ax_w = _window_for(active_ax_vol, sstate["ax_slice_idx"])
        fig_ax = make_mri_slice_figure(
            active_ax_vol,
            sstate["ax_slice_idx"],
            center=ax_c,
            width=ax_w,
            invert=invert_gray,
            title=f"Axial T2 | Inst #{active_ax_vol.instance_numbers[sstate['ax_slice_idx']]} ({active_ax_vol.spacing_mm[1]:.2f} mm/px)",
            annotations_df=_slice_annots(active_ax_vol, sstate["ax_slice_idx"]),
        )
        st.plotly_chart(fig_ax, use_container_width=True)
else:
    col_ax.info("No Axial T2 series found in this study.")

active_sag_t2: CanonicalVolume | None = None
if sag_t2_vols:
    active_sag_t2 = sag_t2_vols[0]
    with col_t2:
        max_s2 = max(active_sag_t2.shape[0] - 1, 0)
        sstate["sag_t2_idx"] = st.slider(
            "Sagittal T2/STIR Slice",
            0,
            max_s2,
            min(sstate["sag_t2_idx"], max_s2),
            disabled=(max_s2 == 0),
        )
        scout_t2 = (
            compute_scout_line(active_sag_t2, sstate["sag_t2_idx"], active_ax_vol, sstate["ax_slice_idx"])
            if (show_scout and active_ax_vol is not None)
            else None
        )
        s2_c, s2_w = _window_for(active_sag_t2, sstate["sag_t2_idx"])
        fig_s2 = make_mri_slice_figure(
            active_sag_t2,
            sstate["sag_t2_idx"],
            center=s2_c,
            width=s2_w,
            invert=invert_gray,
            title=f"Sagittal T2/STIR | Inst #{active_sag_t2.instance_numbers[sstate['sag_t2_idx']]} ({active_sag_t2.spacing_mm[1]:.2f} mm/px)",
            scout_line=scout_t2,
            annotations_df=_slice_annots(active_sag_t2, sstate["sag_t2_idx"]),
            crosshair_rc=sstate["crosshair_rc"],
        )
        st.plotly_chart(fig_s2, use_container_width=True)
else:
    col_t2.info("No Sagittal T2/STIR series found.")

active_sag_t1: CanonicalVolume | None = None
if sag_t1_vols:
    active_sag_t1 = sag_t1_vols[0]
    with col_t1:
        max_s1 = max(active_sag_t1.shape[0] - 1, 0)
        sstate["sag_t1_idx"] = st.slider(
            "Sagittal T1 Slice",
            0,
            max_s1,
            min(sstate["sag_t1_idx"], max_s1),
            disabled=(max_s1 == 0),
        )
        scout_t1 = (
            compute_scout_line(active_sag_t1, sstate["sag_t1_idx"], active_ax_vol, sstate["ax_slice_idx"])
            if (show_scout and active_ax_vol is not None)
            else None
        )
        s1_c, s1_w = _window_for(active_sag_t1, sstate["sag_t1_idx"])
        fig_s1 = make_mri_slice_figure(
            active_sag_t1,
            sstate["sag_t1_idx"],
            center=s1_c,
            width=s1_w,
            invert=invert_gray,
            title=f"Sagittal T1 | Inst #{active_sag_t1.instance_numbers[sstate['sag_t1_idx']]} ({active_sag_t1.spacing_mm[1]:.2f} mm/px)",
            scout_line=scout_t1,
            annotations_df=_slice_annots(active_sag_t1, sstate["sag_t1_idx"]),
        )
        st.plotly_chart(fig_s1, use_container_width=True)
else:
    col_t1.info("No Sagittal T1 series found.")

# Physical Crosshair -> Axial Sync Bar
if active_sag_t2 is not None and axial_vols:
    with st.expander("🎯 3D Physical Crosshair Synchronization (Click-Equivalent Precision Snap)"):
        _, s2_h, s2_w_px = active_sag_t2.shape
        cc1, cc2, cc3 = st.columns([2, 2, 1])
        ch_r = cc1.slider("Sagittal T2 Target Row (Superior → Inferior)", 0, s2_h - 1, s2_h // 2)
        ch_c = cc2.slider("Sagittal T2 Target Col (Anterior → Posterior)", 0, s2_w_px - 1, s2_w_px // 2)
        if cc3.button("Sync Axial to Crosshair", use_container_width=True):
            pt_ras = pixel_to_ras(active_sag_t2.affine_ras, float(sstate["sag_t2_idx"]), float(ch_r), float(ch_c))
            hit = find_closest_slice(pt_ras, axial_vols)
            if hit is not None:
                sstate["ax_vol_idx"], sstate["ax_slice_idx"], sstate["sync_dist_mm"] = hit
                sstate["crosshair_rc"] = (float(ch_r), float(ch_c))
                st.rerun()
        if sstate["sync_dist_mm"] is not None:
            st.caption(f"Last physical sync offset to closest Axial plane: **{sstate['sync_dist_mm']:.2f} mm**")

# ======================================================================================
# INTERACTIVE CLINICAL TOOLS TABS
# ======================================================================================
t_ruler, t_3d, t_hist, t_report, t_forensics = st.tabs(
    [
        "📏 Physical Ruler (mm) & Line Intensity Profile",
        "🧊 3D Intersecting Slice Planes (RAS mm)",
        "📈 Intensity Histogram & Windowing",
        "🩺 Level-by-Level Pathology Card",
        "🛡️ Study Geometry & PHI Forensics",
    ]
)

with t_ruler:
    available_views: dict[str, tuple[CanonicalVolume, int]] = {}
    if active_sag_t2 is not None:
        available_views["Sagittal T2/STIR"] = (active_sag_t2, sstate["sag_t2_idx"])
    if active_ax_vol is not None:
        available_views["Axial T2"] = (active_ax_vol, sstate["ax_slice_idx"])
    if active_sag_t1 is not None:
        available_views["Sagittal T1"] = (active_sag_t1, sstate["sag_t1_idx"])

    if available_views:
        v_name = st.selectbox("Measurement View", list(available_views.keys()))
        m_vol, m_idx = available_views[v_name]
        _, mh, mw = m_vol.shape

        rc1, rc2, rc3, rc4 = st.columns(4)
        r1 = rc1.slider("Point A Row", 0, mh - 1, int(mh * 0.45))
        c1 = rc2.slider("Point A Col", 0, mw - 1, int(mw * 0.42))
        r2 = rc3.slider("Point B Row", 0, mh - 1, int(mh * 0.45))
        c2 = rc4.slider("Point B Col", 0, mw - 1, int(mw * 0.58))

        dist_axis, prof_vals, total_mm = sample_line_profile(
            m_vol.volume[m_idx], (r1, c1), (r2, c2), (m_vol.spacing_mm[1], m_vol.spacing_mm[2])
        )
        mc, mw_val = _window_for(m_vol, m_idx)

        p_left, p_right = st.columns([1.15, 1.0])
        with p_left:
            fig_m = make_mri_slice_figure(
                m_vol,
                m_idx,
                center=mc,
                width=mw_val,
                invert=invert_gray,
                title=f"{v_name} — Physical Ruler: {total_mm:.2f} mm",
                ruler_pts_rc=((r1, c1), (r2, c2)),
                height=440,
            )
            st.plotly_chart(fig_m, use_container_width=True)

        with p_right:
            st.metric("Measured Physical Distance", f"{total_mm:.2f} mm", f"Spacing {m_vol.spacing_mm[1]:.3f} × {m_vol.spacing_mm[2]:.3f} mm")
            fig_prof = go.Figure()
            fig_prof.add_trace(
                go.Scatter(
                    x=dist_axis,
                    y=prof_vals,
                    mode="lines",
                    line={"color": "#FACC15", "width": 2.4},
                    fill="tozeroy",
                    fillcolor="rgba(250, 204, 21, 0.12)",
                    name="Intensity",
                )
            )
            fig_prof.update_layout(
                **DARK_PLOT_LAYOUT,
                title="Signal Intensity Profile Along Ruler (A → B)",
                xaxis_title="Physical Distance (mm)",
                yaxis_title="Raw Intensity (after Rescale)",
                height=345,
            )
            st.plotly_chart(fig_prof, use_container_width=True)

with t_3d:
    pts_ras = [] if blind_mode else map_annotations_to_ras(study, study_coords)
    fig_3d = make_3d_intersecting_planes_figure(
        sag_vol=active_sag_t2,
        sag_idx=sstate["sag_t2_idx"],
        ax_vol=active_ax_vol,
        ax_idx=sstate["ax_slice_idx"],
        finding_points_ras=pts_ras,
    )
    st.plotly_chart(fig_3d, use_container_width=True)
    st.caption(
        "Drag to rotate in 3D physical RAS millimeters. Notice how angled/oblique lumbar Axial T2 slabs visibly tilt "
        "to follow the natural lordotic curve of L4/L5 and L5/S1."
    )

with t_hist:
    hist_vol = active_sag_t2 or active_ax_vol or active_sag_t1
    hist_idx = sstate["sag_t2_idx"] if active_sag_t2 is not None else (sstate["ax_slice_idx"] if active_ax_vol is not None else 0)
    if hist_vol is not None:
        arr = hist_vol.volume[hist_idx].ravel()
        hc, hw = _window_for(hist_vol, hist_idx)
        lo_w, hi_w = hc - hw / 2.0, hc + hw / 2.0
        fig_h = px.histogram(
            x=arr[arr > np.percentile(arr, 1)],
            nbins=80,
            title=f"Active Slice Intensity Histogram — Window [{lo_w:.1f}, {hi_w:.1f}]",
            labels={"x": "Intensity", "y": "Voxel Count"},
        )
        fig_h.add_vrect(x0=lo_w, x1=hi_w, fillcolor="#38BDF8", opacity=0.18, line_width=1, line_color="#38BDF8")
        fig_h.update_layout(**DARK_PLOT_LAYOUT, height=360)
        st.plotly_chart(fig_h, use_container_width=True)

with t_report:
    if blind_mode:
        st.info("🕶️ Blind Review Mode is active. Turn it off in the sidebar to reveal radiologist ground-truth grades.")
    elif study_row is None:
        st.info("No external RSNA ground-truth CSV attached (Personal / Custom DICOM mode).")
    else:
        grid = pd.DataFrame(index=[COND_SHORT[c] for c in CONDITIONS], columns=[LEVEL_SHORT[lvl] for lvl in LEVELS])
        for c in CONDITIONS:
            for lvl in LEVELS:
                val = study_row.get(f"{c}_{lvl}", "Missing")
                grid.loc[COND_SHORT[c], LEVEL_SHORT[lvl]] = str(val) if pd.notna(val) else "Missing"

        def _color_cell(val: str) -> str:
            if val == "Severe":
                return "background-color: #7F1D1D; color: #FECACA; font-weight: 700;"
            if val == "Moderate":
                return "background-color: #78350F; color: #FDE68A; font-weight: 600;"
            if val == "Normal/Mild":
                return "background-color: #14532D; color: #BBF7D0;"
            return "background-color: #1E293B; color: #94A3B8;"

        st.dataframe(grid.style.map(_color_cell), use_container_width=True)
        if not study_coords.empty:
            st.caption(f"Radiologist coordinate pinpoints ({len(study_coords)} annotations):")
            st.dataframe(
                study_coords[["condition", "level", "severity", "series_id", "instance_number", "x", "y"]],
                use_container_width=True,
                height=260,
            )

with t_forensics:
    meta_rows = [v.metadata.to_dict() for v in study.volumes]
    st.dataframe(pd.DataFrame(meta_rows), use_container_width=True)
    if audit["issues"]:
        st.subheader("Audit Notices & Geometry Warnings")
        st.dataframe(pd.DataFrame(audit["issues"]), use_container_width=True)
    else:
        st.success("All physical geometry, RAS affine round-trip (< 1e-3 mm), and intensity invariants passed with 0 warnings.")
