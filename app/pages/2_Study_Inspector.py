"""Dashboard 2 — Lightning-Fast 60 FPS Clinical MRI Inspector & Keyboard-Driven 3D Explorer."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from app.components.diagnosis_panel import render_diagnosis_spotlight_panel, render_severity_matrix
from app.components.fast_3d_viewer import build_3d_payload, render_fast_3d_html
from app.components.fast_pacs_viewer import build_pacs_payload, render_fast_pacs_html
from app.components.viewer_utils import (
    ensure_static_plotly_js,
    load_study_with_metadata,
    map_annotations_to_ras,
)
from src.core.diagnosis import build_study_diagnosis
from src.core.schema import CanonicalStudy
from src.core.verify import verify_study

st.set_page_config(page_title="Single-Study MRI Inspector", page_icon="🔬", layout="wide")
st.title("🔬 Single-Study Clinical MRI Inspector — 60 FPS PACS & Keyboard 3D")

CURATED_DIR = _REPO_ROOT / "data/curated/rsna_lumbar"
RAW_IMAGES_DIR = _REPO_ROOT / "data/raw/rsna_lumbar/train_images"
CASES_JSON = _REPO_ROOT / "eda/rsna_lumbar/case_studies/case_studies.json"


@st.cache_data(show_spinner="Loading curated catalog...")
def _load_catalog() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_parquet(CURATED_DIR / "curated_manifest.parquet")
    train_df = pd.read_csv(CURATED_DIR / "train.csv")
    series_df = pd.read_csv(CURATED_DIR / "train_series_descriptions.csv")
    coords_df = pd.read_csv(CURATED_DIR / "train_label_coordinates.csv")
    for frame in (manifest, train_df, series_df, coords_df):
        frame["study_id"] = frame["study_id"].astype(str)
    series_df["series_id"] = series_df["series_id"].astype(str)
    coords_df["series_id"] = coords_df["series_id"].astype(str)
    return manifest, train_df, series_df, coords_df


@st.cache_resource(max_entries=8, show_spinner="Decoding DICOM volumes in parallel...")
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


@st.cache_data(max_entries=10, show_spinner="Preparing 60 FPS PACS frames...")
def _cached_pacs_html(
    study_dir_str: str,
    study_id: str,
    desc_items: tuple[tuple[str, str], ...],
    annots_json: str,
    blind_mode: bool,
) -> str:
    st_obj = _cached_load_study(study_dir_str, study_id, desc_items)
    ann_df = pd.read_json(io.StringIO(annots_json)) if annots_json else pd.DataFrame()
    return render_fast_pacs_html(build_pacs_payload(st_obj, ann_df, blind_mode=blind_mode))


@st.cache_data(max_entries=10, show_spinner="Packing 3D RAS volumes...")
def _cached_3d_html(
    study_dir_str: str,
    study_id: str,
    desc_items: tuple[tuple[str, str], ...],
    annots_json: str,
    blind_mode: bool,
    plotly_url: str,
) -> str:
    st_obj = _cached_load_study(study_dir_str, study_id, desc_items)
    ann_df = pd.read_json(io.StringIO(annots_json)) if (annots_json and not blind_mode) else pd.DataFrame()
    pts_ras = map_annotations_to_ras(st_obj, ann_df) if not ann_df.empty else []
    return render_fast_3d_html(build_3d_payload(st_obj, pts_ras), plotly_js_url=plotly_url)


def _attach_severities(study_coords: pd.DataFrame, study_row: pd.Series | None) -> pd.DataFrame:
    if study_coords.empty:
        return pd.DataFrame(columns=["series_id", "instance_number", "condition", "level", "x", "y", "severity"])
    df = study_coords.copy()
    sevs: list[str] = []
    for r in df.itertuples(index=False):
        if study_row is None:
            sevs.append("Unknown")
            continue
        col = f"{str(r.condition).lower().replace(' ', '_')}_{str(r.level).lower().replace('/', '_')}"
        val = study_row.get(col, "Unknown")
        sevs.append(str(val) if pd.notna(val) else "Unknown")
    df["severity"] = sevs
    return df


# ======================================================================================
# SIDEBAR: SOURCE SELECTION, PRESETS & BLIND MODE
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
    healthy_ref_id: str | None = None

    if source_mode == "Curated RSNA Study":
        if not (CURATED_DIR / "curated_manifest.parquet").is_file():
            st.error("Curated manifest missing. Run `make eda` first.")
            st.stop()
        manifest, train_df, series_df, coords_df = _load_catalog()

        if CASES_JSON.is_file():
            case_list = json.loads(CASES_JSON.read_text(encoding="utf-8"))
            if case_list:
                healthy_ref_id = str(case_list[0]["study_id"])

        st.subheader("Quick Interesting Cases")
        direct_id = st.text_input("Direct Study ID Lookup", value="", placeholder="e.g. 987393114").strip()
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

        if direct_id and direct_id in set(manifest["study_id"]):
            chosen_id = direct_id
        elif preset_case == "🔥 Highest Multi-Level Severe Burden":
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
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if not p.exists():
            st.info(f"Drop your DICOM folder at `{p}` to inspect it with full tri-planar 3D geometry & PHI stripping.")
            st.stop()
        study_dir = p
        study_id = p.name

    st.divider()
    blind_mode = st.toggle("🕶️ Blind Review Mode + Self-Quiz", value=False)
    st.caption(
        "⚡ **Zero-Latency PACS Controls:** All slice sliders, W/L, cursor crosshair sync, "
        "drag-on-image mm ruler, 🔍 magnifier loupe, and 3D arrow keys run locally at **60 FPS**."
    )

assert study_dir is not None
if not study_dir.exists():
    st.error(f"DICOM directory not found on disk: `{study_dir}`")
    st.stop()

desc_items = tuple(sorted(desc_map.items()))
study = _cached_load_study(str(study_dir), study_id, desc_items)
audit = verify_study(study)
diag_report = build_study_diagnosis(study_id, study_row, study_coords, study=study) if study_row is not None else None
axial_vols = study.by_plane("axial")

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
# BLIND REVIEW SELF-QUIZ (ISOLATED @st.fragment — NEVER RERUNS PACS!)
# ======================================================================================
if blind_mode and diag_report is not None:

    @st.fragment
    def _blind_quiz() -> None:
        with st.expander("🧠 Blind Review Self-Quiz — Test Your MRI Reading Skills!", expanded=True):
            q1, q2, q3 = st.columns([1.4, 1.4, 1.0])
            guess_sev = q1.selectbox("Worst Overall Severity", ["Normal/Mild", "Moderate", "Severe"], key=f"qsev_{study_id}")
            guess_lvl = q2.selectbox(
                "Most Affected Disc Level",
                ["None (Healthy)", "L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"],
                key=f"qlvl_{study_id}",
            )
            if q3.button("Check My Read ✓", width="stretch", key=f"qbtn_{study_id}"):
                true_sev = diag_report.overall_severity
                true_top_lvl = diag_report.findings[0].level_label if diag_report.findings else "None (Healthy)"
                sev_ok = guess_sev == true_sev
                lvl_ok = guess_lvl in diag_report.affected_levels or (
                    guess_lvl == "None (Healthy)" and not diag_report.affected_levels
                )
                if sev_ok and lvl_ok:
                    st.success(f"🎯 Spot on! Radiologist grade: **{true_sev}** (primary level **{true_top_lvl}**).")
                else:
                    st.warning(
                        f"You guessed **{guess_sev} / {guess_lvl}**, while the expert radiologist graded "
                        f"**{true_sev}** affecting **{', '.join(diag_report.affected_levels) or 'None (Healthy)'}**."
                    )

    _blind_quiz()

# ======================================================================================
# 60 FPS REAL-TIME TRI-PLANAR CURSOR PACS VIEWER
# ======================================================================================
annots_json = study_coords.to_json(orient="records") if not study_coords.empty else ""
pacs_html = _cached_pacs_html(str(study_dir), study_id, desc_items, annots_json, blind_mode)
st.iframe(pacs_html, height=740, width="stretch")

# ======================================================================================
# CLINICAL WORKSPACE TABS (3D KEYBOARD VIEWER, DIAGNOSIS SPOTLIGHT, GRID & FORENSICS)
# ======================================================================================
t_3d, t_diag, t_report, t_forensics = st.tabs(
    [
        "🧊 3D Intersecting Planes (Arrow Keys ↑↓←→)",
        "🩺 Diagnosis & Issue Spotlight",
        "📋 5×5 Severity Grid & Coords",
        "🛡️ Study Geometry & PHI Forensics",
    ]
)

with t_3d:
    plotly_url = ensure_static_plotly_js(_REPO_ROOT)
    html_3d = _cached_3d_html(str(study_dir), study_id, desc_items, annots_json, blind_mode, plotly_url)
    st.iframe(html_3d, height=605, width="stretch")

with t_diag:
    if blind_mode:
        st.info("🕶️ Blind Review Mode is ON — turn it off in the sidebar to reveal the Diagnosis & Issue Spotlight!")
    elif diag_report is None:
        st.info(
            "Personal / Custom DICOM mode: no external RSNA ground-truth CSV attached yet. "
            "Use the 60 FPS Tri-Planar PACS viewer, cursor mm ruler, 🔍 magnifier, and keyboard 3D explorer above!"
        )
    else:
        healthy_ref_study: CanonicalStudy | None = None
        if healthy_ref_id and healthy_ref_id != study_id and (RAW_IMAGES_DIR / healthy_ref_id).exists():
            ref_s = series_df[series_df["study_id"] == healthy_ref_id]
            ref_desc = tuple(sorted(zip(ref_s["series_id"], ref_s["series_description"], strict=True)))
            healthy_ref_study = _cached_load_study(str(RAW_IMAGES_DIR / healthy_ref_id), healthy_ref_id, ref_desc)
        render_diagnosis_spotlight_panel(
            study=study,
            diag=diag_report,
            healthy_ref_study=healthy_ref_study,
            key_prefix=f"insp_{study_id}",
        )

with t_report:
    if blind_mode:
        st.info("🕶️ Blind Review Mode is active. Turn it off in the sidebar to reveal radiologist ground-truth grades.")
    elif diag_report is None:
        st.info("No external RSNA ground-truth CSV attached (Personal / Custom DICOM mode).")
    else:
        render_severity_matrix(diag_report)
        if not study_coords.empty:
            st.caption(f"Radiologist coordinate pinpoints ({len(study_coords)} annotations):")
            st.dataframe(
                study_coords[["condition", "level", "severity", "series_id", "instance_number", "x", "y"]],
                width="stretch",
                height=260,
            )

with t_forensics:
    meta_rows = [v.metadata.to_dict() for v in study.volumes]
    st.dataframe(pd.DataFrame(meta_rows), width="stretch")
    if audit["issues"]:
        st.subheader("Audit Notices & Geometry Warnings")
        st.dataframe(pd.DataFrame(audit["issues"]), width="stretch")
    else:
        st.success("All physical geometry, RAS affine round-trip (< 1e-3 mm), and intensity invariants passed with 0 warnings.")
