"""MRIanalysis — Clinical Lumbar MRI Data Core & Dual Diagnostic Dashboards."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="MRIanalysis — Lumbar MRI Core & Dashboards",
    page_icon="🩻",
    layout="wide",
)

st.title("🩻 MRIanalysis — Clinical Lumbar MRI Data Core & Dashboards")
st.caption(
    "Format-pure DICOM ingestion • Exact 3D RAS geometry • PHI-redacted by design • "
    "RSNA 2024 Full EDA + ML Curation + Personal MRI Drop-In Ready"
)

summary_path = Path("eda/rsna_lumbar/summary.json")
if summary_path.is_file():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    orig = summary["original"]
    cur = summary["curated"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Original Studies Audited", f"{orig['studies']:,}", f"{orig['slices']:,} DICOM slices")
    c2.metric("Curated ML-Ready Studies", f"{cur['studies']:,}", f"-{cur['dropped']:,} pruned")
    c3.metric("Severe Target Boost", f"{cur['pct_severe']:.2f}%", f"+{cur['pct_severe'] - orig['pct_severe']:.2f} pp vs orig")
    c4.metric("Oblique Multi-Stack Axials", f"{orig['multistack_axial_pct']:.1f}%", f"anisotropy {orig['median_anisotropy']:.1f}x")
    c5.metric("Disk Footprint (DICOM)", f"{cur['gb_after']:.2f} GiB", f"from {cur['gb_before']:.2f} GiB")
else:
    st.warning("EDA artifacts not generated yet. Run `make eda` after dataset download completes.")

st.divider()

col_l, col_r = st.columns(2)
with col_l:
    st.subheader("📊 Dashboard 1 — Dataset & EDA Intelligence")
    st.markdown(
        """
        - **Original Full Dataset Tab (100% preserved pre-curation):** 25-target imbalance heatmaps, ML class weights, co-occurrence & Left/Right laterality, spatial annotation clouds, and anatomical slice-depth proof.
        - **DICOM Physics & Hardware Forensics:** 3D voxel anisotropy, multi-stack oblique axial slab breakdown, resolution treemap, `MONOCHROME1` / transfer syntax audit, and cross-scanner SNR vs. gain drift.
        - **Curated ML-Ready & Rejection Funnel Tab:** Before-vs-after balancing gain, exact drop reasons, zero-leakage `train/val/test` verification, and visual galleries of kept & dropped studies.
        """
    )
    st.page_link("pages/1_Dataset_EDA.py", label="Open Dataset & EDA Dashboard →", icon="📊")

with col_r:
    st.subheader("🔬 Dashboard 2 — Single-Study Clinical MRI Inspector")
    st.markdown(
        """
        - **Synchronized Tri-Planar Viewer:** Sagittal T1, Sagittal T2/STIR, and Axial T2 with **oblique sub-stack switcher** and exact **3D scout reference cut lines**.
        - **Radiology Controls & Physical Measurement:** 1-click clinical Window/Level presets, live histogram, **2-point physical ruler (`mm`)**, and **line intensity profile**.
        - **3D Intersecting Slice Planes & Blind Review Mode:** Rotate live sagittal + angled axial slices in true RAS `mm`, test yourself in Blind Mode, or **point at your own local DICOM folder** (`data/private/my_mri/`).
        """
    )
    st.page_link("pages/2_Study_Inspector.py", label="Open Single-Study Inspector →", icon="🔬")

st.divider()
st.info(
    "🔒 **Privacy & Architecture Guarantee:** `src/core/dicom_io.py` enforces an allow-list of technical/geometric "
    "DICOM tags and strips all patient identifiers at read time. Personal MRI folders placed in `data/private/` "
    "are strictly gitignored and never written to EDA logs or reports."
)
