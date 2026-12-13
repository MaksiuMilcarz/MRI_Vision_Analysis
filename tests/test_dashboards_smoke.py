"""End-to-end multipage Streamlit AppTest, fast PACS/3D payload, runtime & notebook verification."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest
from streamlit.testing.v1 import AppTest

from src.core.runtime import detect_runtime

REPO_ROOT = Path(__file__).resolve().parent.parent
EDA_READY = (REPO_ROOT / "eda/rsna_lumbar/summary.json").is_file()
CURATED_READY = (REPO_ROOT / "data/curated/rsna_lumbar/curated_manifest.parquet").is_file()
CASES_JSON = REPO_ROOT / "eda/rsna_lumbar/case_studies/case_studies.json"


def test_multipage_navigation_from_home() -> None:
    """Verify exact multipage switching from Home -> all 3 pages without import errors."""
    at = AppTest.from_file(REPO_ROOT / "app/Home.py", default_timeout=60)
    at.run()
    assert not at.exception, f"Home.py raised exception: {at.exception}"
    assert len(at.title) >= 1

    if EDA_READY:
        at.switch_page(str(REPO_ROOT / "app/pages/1_Dataset_EDA.py")).run()
        assert not at.exception, f"Switch to 1_Dataset_EDA.py failed: {at.exception}"
        assert len(at.tabs) == 5

    if CURATED_READY:
        at.switch_page(str(REPO_ROOT / "app/pages/2_Study_Inspector.py")).run()
        assert not at.exception, f"Switch to 2_Study_Inspector.py failed: {at.exception}"
        assert len(at.tabs) == 4

    if CASES_JSON.is_file():
        at.switch_page(str(REPO_ROOT / "app/pages/3_Case_Study_Diagnosis.py")).run()
        assert not at.exception, f"Switch to 3_Case_Study_Diagnosis.py failed: {at.exception}"

    if (REPO_ROOT / "experiments/LEDGER.jsonl").is_file():
        at.switch_page(str(REPO_ROOT / "app/pages/4_Training_Runs.py")).run()
        assert not at.exception, f"Switch to 4_Training_Runs.py failed: {at.exception}"
        at.switch_page(str(REPO_ROOT / "app/pages/5_Model_Comparison.py")).run()
        assert not at.exception, f"Switch to 5_Model_Comparison.py failed: {at.exception}"


@pytest.mark.skipif(not CURATED_READY, reason="Requires curated RSNA DICOM studies")
def test_study_inspector_fast_pacs_3d_and_blind_quiz() -> None:
    at = AppTest.from_file(REPO_ROOT / "app/pages/2_Study_Inspector.py", default_timeout=60)
    at.run()
    assert not at.exception, f"2_Study_Inspector.py raised exception: {at.exception}"

    # Switch to Oblique multi-stack preset
    preset_sb = next(sb for sb in at.sidebar.selectbox if sb.label == "Featured Case Preset")
    preset_sb.select("📐 Most Complex Oblique Multi-Stack Axial")
    at.run()
    assert not at.exception, f"Oblique preset failed: {at.exception}"

    # Enable Blind Review Mode + Self-Quiz
    blind_toggle = next(t for t in at.sidebar.toggle if "Blind" in t.label)
    blind_toggle.set_value(True)
    at.run()
    assert not at.exception, f"Blind Review Mode failed: {at.exception}"


@pytest.mark.skipif(not CASES_JSON.is_file(), reason="Requires 10 pre-prepared case studies")
def test_10_case_studies_integrity_and_diagnosis_page() -> None:
    cases = json.loads(CASES_JSON.read_text(encoding="utf-8"))
    assert len(cases) == 10
    assert len({c["study_id"] for c in cases}) == 10

    for c in cases:
        fig_p = REPO_ROOT / c["spotlight_figure"]
        assert fig_p.is_file() and fig_p.stat().st_size > 10_000
        d = c["diagnosis"]
        assert d["headline"] and d["plain_english_summary"]
        if d["overall_severity"] != "Normal/Mild":
            assert any(f["slice_idx"] is not None for f in d["findings"])

    at = AppTest.from_file(REPO_ROOT / "app/pages/3_Case_Study_Diagnosis.py", default_timeout=60)
    at.run()
    assert not at.exception, f"3_Case_Study_Diagnosis.py raised exception: {at.exception}"

    # Switch to Case 02 & toggle Compare vs. Healthy Spine
    case_sb = next(sb for sb in at.sidebar.selectbox if sb.label == "Select Case Study")
    case_sb.select_index(1)
    at.run()
    assert not at.exception, f"Case 02 selection failed: {at.exception}"

    cmp_cb = next(cb for cb in at.checkbox if "Healthy Spine" in cb.label)
    cmp_cb.set_value(True)
    at.run()
    assert not at.exception, f"Healthy Spine comparison toggle failed: {at.exception}"


def test_runtime_detector_and_colab_mock_notebook() -> None:
    rt = detect_runtime()
    assert rt.device in ("cuda", "mps", "cpu")
    assert rt.cpu_cores >= 1

    for nb_name in (
        "colab_and_local_m4_training_setup.ipynb",
        "colab_baselines_training.ipynb",
        "colab_final_models_training.ipynb",
    ):
        nb_path = REPO_ROOT / "notebooks" / nb_name
        assert nb_path.is_file()
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        assert len(nb.cells) >= 6


def test_3d_viewer_enables_slice_locked_landmarks_by_default() -> None:
    from app.components.fast_3d_viewer import render_fast_3d_html

    html = render_fast_3d_html({"study_id": "test", "sag": None, "axials": [], "landmarks": []})
    assert "lmSliceOnly: true" in html
    assert "function landmarkOnSlice(" in html
    assert "function isLandmarkRelevant(" in html
