"""Dashboard 3 — 10 Pre-Prepared Clinical Case Studies & Plain-English Diagnosis Workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from app.components.diagnosis_panel import render_diagnosis_spotlight_panel
from app.components.viewer_utils import load_study_with_metadata
from src.core.diagnosis import FindingDiagnosis, StudyDiagnosisReport
from src.core.schema import CanonicalStudy

st.set_page_config(page_title="10 Case Studies & Diagnosis", page_icon="🩺", layout="wide")
st.title("🩺 10 Pre-Prepared Clinical Case Studies — Highlighted Diagnosis Workbench")
st.caption(
    "Ten hand-curated lumbar MRI case studies spanning Healthy Normal, Focal Severe Canal, Multi-Level Cascade, "
    "Left/Right Radicular Foraminal Narrowing, Bilateral Subarticular Stenosis, Rare Upper-Lumbar, Borderline Moderate, "
    "Widespread Moderate, and Extreme 8-Slab Oblique 3D Geometry — each with exact issue highlighting & plain-English diagnosis."
)

CASES_JSON = _REPO_ROOT / "eda/rsna_lumbar/case_studies/case_studies.json"
CURATED_DIR = _REPO_ROOT / "data/curated/rsna_lumbar"
RAW_IMAGES_DIR = _REPO_ROOT / "data/raw/rsna_lumbar/train_images"

if not CASES_JSON.is_file():
    st.error("Pre-prepared case studies not found. Run `make cases` first.")
    st.stop()


@st.cache_data(show_spinner="Loading 10 pre-prepared case studies...")
def _load_cases() -> tuple[list[dict], pd.DataFrame]:
    cases = json.loads(CASES_JSON.read_text(encoding="utf-8"))
    series_df = pd.read_csv(CURATED_DIR / "train_series_descriptions.csv")
    series_df["study_id"] = series_df["study_id"].astype(str)
    series_df["series_id"] = series_df["series_id"].astype(str)
    return cases, series_df


@st.cache_resource(max_entries=11, show_spinner="Loading case study DICOM volumes...")
def _load_case_study_volumes(
    study_id: str,
    desc_items: tuple[tuple[str, str], ...],
) -> CanonicalStudy:
    return load_study_with_metadata(
        study_dir=RAW_IMAGES_DIR / study_id,
        study_id=study_id,
        series_descriptions=dict(desc_items),
    )


def _rehydrate_diagnosis(raw: dict) -> StudyDiagnosisReport:
    findings = [FindingDiagnosis(**f) for f in raw.get("findings", [])]
    return StudyDiagnosisReport(
        study_id=raw["study_id"],
        overall_severity=raw["overall_severity"],
        severity_score=int(raw["severity_score"]),
        n_severe=int(raw["n_severe"]),
        n_moderate=int(raw["n_moderate"]),
        n_normal=int(raw["n_normal"]),
        n_missing=int(raw["n_missing"]),
        headline=raw["headline"],
        plain_english_summary=raw["plain_english_summary"],
        normal_levels=list(raw["normal_levels"]),
        affected_levels=list(raw["affected_levels"]),
        findings=findings,
        severity_grid=raw["severity_grid"],
        disclaimer=raw.get("disclaimer", ""),
    )


cases, series_df = _load_cases()

# Sidebar Case Selector & Overview Filter
with st.sidebar:
    st.header("📚 Case Library (10 Cases)")
    sev_filter = st.radio("Filter by Overall Severity", ["All (10)", "Severe", "Moderate", "Normal/Mild"], index=0)
    filtered = [
        c for c in cases if sev_filter == "All (10)" or c["diagnosis"]["overall_severity"] == sev_filter
    ]
    if not filtered:
        filtered = cases

    case_labels = [
        f"{'🔴' if c['diagnosis']['overall_severity'] == 'Severe' else ('🟠' if c['diagnosis']['overall_severity'] == 'Moderate' else '🟢')} "
        f"Case {c['case_number']}: {c['category']} (Sev:{c['diagnosis']['n_severe']}, Mod:{c['diagnosis']['n_moderate']})"
        for c in filtered
    ]
    picked_i = st.selectbox("Select Case Study", range(len(filtered)), format_func=lambda i: case_labels[i])
    active_case = filtered[picked_i]

    st.divider()
    st.markdown(f"**Study ID:** `{active_case['study_id']}`")
    st.markdown(f"**Dataset Split:** `{active_case['split']}`")
    st.markdown(f"**Axial Oblique Slabs:** `{active_case['max_substacks']}` (max `{active_case['max_oblique_deg']}°`)")
    st.markdown(f"**Clinical Focus:** {active_case['clinical_focus']}")

# Quick Case Switcher Table at Top (Collapsible)
with st.expander("📋 Overview of All 10 Pre-Prepared Case Studies", expanded=False):
    overview_rows = [
        {
            "Case": f"Case {c['case_number']}",
            "Title": c["title"],
            "Category": c["category"],
            "Study ID": c["study_id"],
            "Severity": c["diagnosis"]["overall_severity"],
            "Severe": c["diagnosis"]["n_severe"],
            "Moderate": c["diagnosis"]["n_moderate"],
            "Axial Slabs": c["max_substacks"],
            "Clinical Focus": c["clinical_focus"],
        }
        for c in cases
    ]
    st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

# Active Case Header & Pre-Rendered Diagnostic Spotlight Card
st.subheader(f"Case {active_case['case_number']} — {active_case['title']}")
st.caption(f"Study `{active_case['study_id']}` • {active_case['clinical_focus']}")

tab_interactive, tab_snapshot = st.tabs(
    ["🔬 Interactive Issue Spotlight & Plain-English Diagnosis", "🖼️ Pre-Rendered 3-Panel Diagnostic Snapshot"]
)

# Load DICOM volumes for active case (+ Case 01 Healthy Baseline for side-by-side comparison)
stid = str(active_case["study_id"])
sub_s = series_df[series_df["study_id"] == stid]
desc_items = tuple(sorted(zip(sub_s["series_id"], sub_s["series_description"], strict=True)))
active_study = _load_case_study_volumes(stid, desc_items)

healthy_study: CanonicalStudy | None = None
healthy_id = str(cases[0]["study_id"])
if healthy_id != stid and (RAW_IMAGES_DIR / healthy_id).exists():
    hs = series_df[series_df["study_id"] == healthy_id]
    h_desc = tuple(sorted(zip(hs["series_id"], hs["series_description"], strict=True)))
    healthy_study = _load_case_study_volumes(healthy_id, h_desc)

diag_obj = _rehydrate_diagnosis(active_case["diagnosis"])

with tab_interactive:
    render_diagnosis_spotlight_panel(
        study=active_study,
        diag=diag_obj,
        healthy_ref_study=healthy_study,
        default_finding_idx=int(active_case.get("primary_finding_index", 0)),
        key_prefix=f"case_{active_case['case_number']}",
    )

with tab_snapshot:
    fig_path = _REPO_ROOT / active_case["spotlight_figure"]
    if fig_path.is_file():
        st.image(
            str(fig_path),
            caption=f"Pre-prepared 3-Panel Spotlight Card for Case {active_case['case_number']} (Full Highlighted View | Magnified Issue Lens | Synced Cross-Plane)",
            width="stretch",
        )
    else:
        st.warning(f"Spotlight figure missing at `{fig_path}`.")
