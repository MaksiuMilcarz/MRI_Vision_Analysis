"""MRIanalysis — Clinical Lumbar MRI Data Core, Case Studies & Dual Diagnostic Dashboards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from src.core.diagnosis import CONDITION_INFO, LEVEL_INFO

st.set_page_config(
    page_title="MRIanalysis — Lumbar MRI Core & Dashboards",
    page_icon="🩻",
    layout="wide",
)

st.title("🩻 MRIanalysis — Clinical Lumbar MRI Core & Diagnostic Dashboards")
st.caption(
    "Format-pure DICOM ingestion • Exact 3D RAS geometry • PHI-redacted by design • "
    "RSNA 2024 Full EDA + 10 Pre-Prepared Clinical Case Studies + Personal MRI Drop-In Ready"
)

summary_path = _REPO_ROOT / "eda/rsna_lumbar/summary.json"
if summary_path.is_file():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    orig = summary["original"]
    cur = summary["curated"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Original Studies Audited", f"{orig['studies']:,}", f"{orig['slices']:,} DICOM slices")
    c2.metric("Curated ML-Ready Studies", f"{cur['studies']:,}", f"-{cur['dropped']:,} pruned")
    c3.metric("Severe Target Boost", f"{cur['pct_severe']:.2f}%", f"+{cur['pct_severe'] - orig['pct_severe']:.2f} pp vs orig")
    c4.metric("Oblique Multi-Stack Axials", f"{orig['multistack_axial_pct']:.1f}%", f"anisotropy {orig['median_anisotropy']:.1f}×")
    c5.metric("Disk Footprint (DICOM)", f"{cur['gb_after']:.2f} GiB", f"from {cur['gb_before']:.2f} GiB")
else:
    st.warning("EDA artifacts not generated yet. Run `make eda` after dataset download completes.")

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("📊 1. Dataset & EDA Intelligence")
    st.markdown(
        """
        - **Original Full Dataset Tab (100% preserved):** 25-target imbalance heatmaps, interactive ML loss-weight simulator, co-occurrence, bilateral vs. unilateral asymmetry, and slice-depth forensics.
        - **DICOM Physics Forensics:** 3D anisotropy, `66.9%` multi-stack oblique axial slabs, resolution treemap, and scanner gain drift vs. SNR.
        - **Curated ML-Ready & Cohort Finder:** Before-vs-after balancing lift, zero-leakage splits, and interactive study filter.
        """
    )
    st.page_link("pages/1_Dataset_EDA.py", label="Open Dataset & EDA Dashboard →", icon="📊")

with col2:
    st.subheader("🔬 2. Single-Study MRI Inspector")
    st.markdown(
        """
        - **60 FPS Cursor PACS Viewer:** Continuous real-time sliders, click-to-sync 3D crosshair, drag-on-image physical **`mm` ruler + live intensity profile**, and floating **🔍 magnifier loupe**.
        - **Full-Res WebGL 3D Model:** 100% native DICOM resolution with `↑↓←→` arrow-key slice navigation & locked camera orbit.
        - **Personal MRI Ready:** Drop your own DICOM folder into `data/private/my_mri/`.
        """
    )
    st.page_link("pages/2_Study_Inspector.py", label="Open Single-Study Inspector →", icon="🔬")

with col3:
    st.subheader("🩺 3. 10 Case Studies & Diagnosis")
    st.markdown(
        """
        - **10 Pre-Prepared Clinical Cases:** Healthy Normal, Focal Severe Canal, Multi-Level Cascade, Left & Right Radicular Foraminal, Bilateral Subarticular, Rare Upper Lumbar, Borderline Moderate, Multi-Level Moderate, and 8-Slab Oblique 3D!
        - **Exact Issue Highlighting:** Glowing spotlight zones + **Magnified Zoom Lens** + synchronized cross-plane + **Side-by-Side Healthy Spine Comparator** + plain-English explanations!
        """
    )
    st.page_link("pages/3_Case_Study_Diagnosis.py", label="Explore 10 Case Studies & Diagnosis →", icon="🩺")

st.divider()
mcol1, mcol2 = st.columns(2)
with mcol1:
    st.subheader("📈 4. Training Runs & Metrics")
    st.markdown(
        """
        - Live epoch-by-epoch **Train vs. Val RSNA Weighted Log-Loss**, Macro F1, Severe Recall, and LR schedules.
        - **25-Target Performance Heatmaps**, row-normalized Confusion Matrix, **Calibration Reliability Curve (ECE)**, Worst-K Validation Failures, and 1-click **Colab Google Drive Run Sync**.
        """
    )
    st.page_link("pages/4_Training_Runs.py", label="Open Training Runs Inspector →", icon="📈")

with mcol2:
    st.subheader("🏆 5. Cross-Model Comparison Arena")
    st.markdown(
        """
        - **Master Leaderboard** comparing Trivial Prior → Simple 2.5D CNN → Fine-Tuned Pretrained → RSNA 2-Stage SOTA → Foundation Backbones on the exact same frozen `val` split.
        - **Accuracy-vs-Latency Pareto Frontier**, Multi-Run Curve Overlay, **25-Target Head-to-Head Diff Heatmap**, and **1,000-resample Paired Bootstrap Statistical Significance**!
        """
    )
    st.page_link("pages/5_Model_Comparison.py", label="Open Model Comparison Arena →", icon="🏆")

st.divider()

# Interactive Plain-English Spine Anatomy Quick-Guide
st.subheader("🧭 Interactive Lumbar MRI Anatomy Quick-Guide (Plain English)")
g_tabs = st.tabs(
    ["Central Spinal Canal", "Neural Foramina (L / R)", "Subarticular Recesses (L / R)", "Disc Levels (L1/L2 → L5/S1)"]
)
with g_tabs[0]:
    info = CONDITION_INFO["spinal_canal_stenosis"]
    st.markdown(f"**What it is:** {info['anatomy'].capitalize()}.")
    st.markdown(f"**How to spot it on MRI:** {info['mri_cue']}")
    st.markdown(f"**Clinical context:** {info['symptom_context']}")
with g_tabs[1]:
    info = CONDITION_INFO["left_neural_foraminal_narrowing"]
    st.markdown("**What it is:** The left and right side nerve exit tunnels where spinal nerve roots leave the vertebral column.")
    st.markdown(f"**How to spot it on MRI:** {info['mri_cue']}")
    st.markdown(f"**Clinical context:** {info['symptom_context']}")
with g_tabs[2]:
    info = CONDITION_INFO["left_subarticular_stenosis"]
    st.markdown("**What it is:** The left and right lateral pockets inside the spinal canal right before each nerve root exits.")
    st.markdown(f"**How to spot it on MRI:** {info['mri_cue']}")
    st.markdown(f"**Clinical context:** {info['symptom_context']}")
with g_tabs[3]:
    for l_info in LEVEL_INFO.values():
        st.markdown(f"- **{l_info['label']} ({l_info['region']}):** {l_info['nerve_context']}")

# Visual Preview of the 10 Pre-Prepared Case Studies
cases_path = _REPO_ROOT / "eda/rsna_lumbar/case_studies/case_studies.json"
if cases_path.is_file():
    st.divider()
    st.subheader("🗂️ 10 Pre-Prepared Diagnostic Case Studies Ready to Inspect")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    cols = st.columns(5)
    for idx, case in enumerate(cases):
        d = case["diagnosis"]
        badge = "🔴" if d["overall_severity"] == "Severe" else ("🟠" if d["overall_severity"] == "Moderate" else "🟢")
        with cols[idx % 5]:
            st.markdown(
                f"**{badge} Case {case['case_number']} — {case['category']}**  \n"
                f"Study `{case['study_id']}` · Sev `{d['n_severe']}` / Mod `{d['n_moderate']}`  \n"
                f"*{case['clinical_focus']}*"
            )

st.divider()
st.info(
    "🔒 **Privacy & Architecture Guarantee:** `src/core/dicom_io.py` enforces an allow-list of technical/geometric "
    "DICOM tags and strips all patient identifiers at read time. Personal MRI folders placed in `data/private/` "
    "are strictly gitignored and never written to EDA logs or reports."
)
