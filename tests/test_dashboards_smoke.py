"""End-to-end headless Streamlit AppTest verification for Home, Dashboard 1, and Dashboard 2."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
EDA_READY = (REPO_ROOT / "eda/rsna_lumbar/summary.json").is_file()
CURATED_READY = (REPO_ROOT / "data/curated/rsna_lumbar/curated_manifest.parquet").is_file()


def test_home_page_renders_cleanly() -> None:
    at = AppTest.from_file(REPO_ROOT / "app/Home.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Home.py raised exception: {at.exception}"
    assert len(at.title) >= 1


@pytest.mark.skipif(not EDA_READY, reason="Requires generated EDA artifacts")
def test_dataset_eda_dashboard_renders_real_data() -> None:
    at = AppTest.from_file(REPO_ROOT / "app/pages/1_Dataset_EDA.py", default_timeout=60)
    at.run()
    assert not at.exception, f"1_Dataset_EDA.py raised exception: {at.exception}"
    assert len(at.tabs) == 4
    assert len(at.metric) >= 10


@pytest.mark.skipif(not CURATED_READY, reason="Requires curated RSNA DICOM studies")
def test_study_inspector_renders_real_study_and_presets() -> None:
    at = AppTest.from_file(REPO_ROOT / "app/pages/2_Study_Inspector.py", default_timeout=60)
    at.run()
    assert not at.exception, f"2_Study_Inspector.py raised exception: {at.exception}"
    assert len(at.metric) >= 5

    # Switch to Most Complex Oblique Multi-Stack Axial preset & toggle Blind Review Mode
    preset_sb = next(sb for sb in at.sidebar.selectbox if sb.label == "Featured Case Preset")
    preset_sb.select("📐 Most Complex Oblique Multi-Stack Axial")
    at.run()
    assert not at.exception, f"Oblique preset raised exception: {at.exception}"

    blind_toggle = next(t for t in at.sidebar.toggle if "Blind" in t.label)
    blind_toggle.set_value(True)
    at.run()
    assert not at.exception, f"Blind Review Mode raised exception: {at.exception}"
