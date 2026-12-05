"""Unit tests for difficulty curation, leakage-free splits, target stats, and viewer helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.components.viewer_utils import (
    apply_window_level,
    compute_preset_window,
    make_3d_intersecting_planes_figure,
    make_mri_slice_figure,
    sample_line_profile,
)
from eda.rsna_lumbar.run_eda import compute_target_stats
from src.core.dicom_io import load_dicom_study
from src.core.verify import build_synthetic_phantom_study
from src.preprocess.curate import (
    TARGET_COLUMNS,
    CurationConfig,
    curate_rsna_dataset,
)


def _make_synthetic_rsna_tables(n_studies: int = 80) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    train_rows = []
    series_rows = []
    coord_rows = []

    for i in range(n_studies):
        stid = str(1000 + i)
        row: dict[str, object] = {"study_id": stid}
        if i < 15:
            # Severe multi-level
            labels = ["Severe"] * 3 + ["Moderate"] * 4 + ["Normal/Mild"] * (len(TARGET_COLUMNS) - 7)
        elif i < 30:
            # Severe focal
            labels = ["Severe"] + ["Normal/Mild"] * (len(TARGET_COLUMNS) - 1)
        elif i < 45:
            # Moderate hard multi-level
            labels = ["Moderate"] * 4 + ["Normal/Mild"] * (len(TARGET_COLUMNS) - 4)
        elif i < 60:
            # Moderate borderline
            labels = ["Moderate"] * 2 + ["Normal/Mild"] * (len(TARGET_COLUMNS) - 2)
        else:
            # Clean normal
            labels = ["Normal/Mild"] * len(TARGET_COLUMNS)

        rng.shuffle(labels)
        for col, val in zip(TARGET_COLUMNS, labels, strict=True):
            row[col] = val
        # Make study 0 missing half its labels to verify quality gate
        if i == 0:
            for col in TARGET_COLUMNS[:10]:
                row[col] = np.nan
        train_rows.append(row)

        # Make study 1 incomplete tri-view (missing Axial T2)
        views = ["Sagittal T1", "Sagittal T2/STIR"] if i == 1 else ["Sagittal T1", "Sagittal T2/STIR", "Axial T2"]
        for v_idx, v in enumerate(views):
            sid = f"{stid}{v_idx}"
            series_rows.append({"study_id": stid, "series_id": sid, "series_description": v})
        coord_rows.append(
            {
                "study_id": stid,
                "series_id": f"{stid}1",
                "instance_number": 5,
                "condition": "Spinal Canal Stenosis",
                "level": "L4/L5",
                "x": 160.0,
                "y": 180.0,
            }
        )

    return pd.DataFrame(train_rows), pd.DataFrame(series_rows), pd.DataFrame(coord_rows)


def test_curation_quality_gate_balancing_and_zero_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cur_dir = tmp_path / "curated"
    eda_dir = tmp_path / "eda"
    raw_dir.mkdir()

    train_df, series_df, coords_df = _make_synthetic_rsna_tables(n_studies=80)
    train_df.to_csv(raw_dir / "train.csv", index=False)
    series_df.to_csv(raw_dir / "train_series_descriptions.csv", index=False)
    coords_df.to_csv(raw_dir / "train_label_coordinates.csv", index=False)

    cfg = CurationConfig(
        keep_all_severe=True,
        max_moderate_hard=12,
        max_moderate_borderline=10,
        max_clean_normal=8,
    )
    summary = curate_rsna_dataset(raw_dir=raw_dir, curated_dir=cur_dir, eda_dir=eda_dir, cfg=cfg, prune_raw=False)

    assert summary["original_studies"] == 80
    assert summary["drop_reason_counts"]["excessive_missing_labels"] == 1
    assert summary["drop_reason_counts"]["incomplete_tri_view"] == 1
    assert summary["patient_leakage_verified"] is True

    manifest = pd.read_parquet(cur_dir / "curated_manifest.parquet")
    # All 13 clean severe_multilevel (study 0 & 1 were gated out) + all 15 severe_focal retained!
    assert (manifest["difficulty_bucket"] == "severe_multilevel").sum() == 13
    assert (manifest["difficulty_bucket"] == "severe_focal").sum() == 15
    assert (manifest["difficulty_bucket"] == "clean_normal_control").sum() == 8

    # Verify target stats compute sensible imbalance ratio and weights
    tstats = compute_target_stats(train_df)
    assert len(tstats) == 25
    assert (tstats["rec_weight_severe"] >= 1.0).all()


def test_viewer_components_render_on_phantom(tmp_path: Path) -> None:
    phantom = build_synthetic_phantom_study(tmp_path)
    study = load_dicom_study(Path(str(phantom["study_dir"])))
    sag = study.by_plane("sagittal")[0]
    ax = study.by_plane("axial")[0]

    c, w = compute_preset_window(sag.volume[7], "Auto (P1–P99)")
    disp = apply_window_level(sag.volume[7], c, w)
    assert disp.min() >= 0.0 and disp.max() <= 1.0

    dist_axis, prof, total_mm = sample_line_profile(sag.volume[7], (30, 10), (30, 40), (1.0, 1.0))
    assert total_mm == pytest.approx(30.0, abs=1e-6)
    assert len(dist_axis) == len(prof) == 120

    fig_2d = make_mri_slice_figure(sag, 7, c, w, title="Test Slice", ruler_pts_rc=((30, 10), (30, 40)))
    assert len(fig_2d.data) >= 2

    fig_3d = make_3d_intersecting_planes_figure(sag, 7, ax, 2)
    assert len(fig_3d.data) == 2
