"""Verifier-first invariant test suite for the PHI-safe DICOM MRI core.

Tests prove (on a synthetic 3D lumbar phantom with known analytical ground truth):
1. Exact physical RAS world coordinates (< 1e-3 mm) with zero silent Left/Right flips.
2. Canonical RAS reorientation invariance (argmax landmark lands at exact same mm point).
3. Multi-stack oblique axial series detection & clean splitting (0 deg + 25 deg slabs).
4. Exact 3D scout-line projection & cross-plane closest-slice lookup across oblique stacks.
5. Physical mm ruler accuracy and MONOCHROME1 / RescaleSlope intensity handling.
6. Zero PHI leakage into any metadata object or JSON serialization.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.core.dicom_io import load_dicom_series, load_dicom_study
from src.core.geometry import (
    as_canonical_ras,
    compute_scout_line,
    find_closest_slice,
    pixel_distance_mm,
    pixel_to_ras,
)
from src.core.verify import _write_synthetic_dcm, build_synthetic_phantom_study, verify_study


@pytest.fixture(scope="module")
def phantom(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("dicom_phantom")
    return build_synthetic_phantom_study(root)


def test_study_loads_and_passes_all_invariants(phantom: dict[str, object]) -> None:
    study = load_dicom_study(Path(str(phantom["study_dir"])))
    audit = verify_study(study)

    assert audit["passed"] is True
    assert audit["num_errors"] == 0
    # 1 sagittal + 2 axial sub-stacks (flat + 25 deg tilted)
    assert len(study.volumes) == 3


def test_exact_ras_coordinates_and_no_lr_flip(phantom: dict[str, object]) -> None:
    study = load_dicom_study(Path(str(phantom["study_dir"])))
    sag = study.by_plane("sagittal")[0]
    expected_ras = np.asarray(phantom["bead_ras_mm"], dtype=np.float64)

    # Locate the unique bright bead directly in voxel space
    s, r, c = np.unravel_index(int(np.argmax(sag.volume)), sag.volume.shape)
    assert (s, r, c) == phantom["bead_sag_index"]

    computed_ras = pixel_to_ras(sag.affine_ras, s, r, c)
    assert np.linalg.norm(computed_ras - expected_ras) < 1e-6

    # Canonical RAS reorientation must keep the exact same physical mm landmark & +R/+A/+S axes
    ras_vol, ras_aff = as_canonical_ras(sag.volume, sag.affine_ras)
    assert ras_aff[0, 0] > 0 and ras_aff[1, 1] > 0 and ras_aff[2, 2] > 0
    rs, rr, rc = np.unravel_index(int(np.argmax(ras_vol)), ras_vol.shape)
    reoriented_ras = pixel_to_ras(ras_aff, rs, rr, rc)
    assert np.linalg.norm(reoriented_ras - expected_ras) < 1e-6


def test_multistack_oblique_axial_split_and_scout_sync(phantom: dict[str, object]) -> None:
    study = load_dicom_study(Path(str(phantom["study_dir"])))
    sag = study.by_plane("sagittal")[0]
    axials = study.by_plane("axial")

    assert len(axials) == 2
    angles = sorted(v.metadata.oblique_angle_deg for v in axials)
    assert angles[0] == pytest.approx(0.0, abs=0.1)
    assert angles[1] == pytest.approx(25.0, abs=0.2)
    assert any(v.metadata.is_oblique for v in axials)

    # Clicking the landmark on sagittal must jump to the exact flat axial slice containing it
    expected_ras = np.asarray(phantom["bead_ras_mm"], dtype=np.float64)
    hit = find_closest_slice(expected_ras, axials)
    assert hit is not None
    vol_idx, slice_idx, dist_mm = hit
    assert dist_mm < 1e-6
    assert slice_idx == 2

    # Scout line of flat axial slice k=2 (S=+20 mm) on sagittal must be horizontal at row r=30
    flat_line = compute_scout_line(sag, 7, axials[vol_idx], slice_idx)
    assert flat_line is not None
    (_, y1), (_, y2) = flat_line
    assert y1 == pytest.approx(30.0, abs=1e-3)
    assert y2 == pytest.approx(30.0, abs=1e-3)

    # Scout line of the 25-degree tilted axial slab must actually be tilted at ~25 degrees!
    tilted_vol = [v for v in axials if v.metadata.is_oblique][0]
    tilted_line = compute_scout_line(sag, 7, tilted_vol, 2)
    assert tilted_line is not None
    (x1, ty1), (x2, ty2) = tilted_line
    line_angle = abs(np.degrees(np.arctan2(ty2 - ty1, x2 - x1)))
    assert line_angle == pytest.approx(25.0, abs=0.5)


def test_physical_mm_distance_and_polarity_rescale(tmp_path: Path) -> None:
    # Anisotropic pixel spacing check: 0.5 mm row, 2.0 mm col -> (0,0) to (6, 2) = hypot(3, 4) = 5.0 mm
    assert pixel_distance_mm((0, 0), (6, 2), (0.5, 2.0)) == pytest.approx(5.0, abs=1e-6)

    # MONOCHROME1 polarity inversion + RescaleSlope/Intercept check
    sdir = tmp_path / "mono1"
    sdir.mkdir()
    arr = np.full((16, 16), 100, dtype=np.uint16)
    arr[4, 4] = 10  # Darkest raw pixel -> should become BRIGHTEST after MONOCHROME1 inversion!
    _write_synthetic_dcm(
        out_path=sdir / "1.dcm",
        pixel_array=arr,
        ipp_lps=[0.0, 0.0, 0.0],
        iop_lps=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        pixel_spacing=[0.5, 0.5],
        slice_thickness=3.0,
        instance_number=1,
        series_uid="1.2.3.4",
        study_uid="1.2.3",
        series_description="Axial T2",
        photometric="MONOCHROME1",
        rescale_slope=2.0,
        rescale_intercept=-10.0,
    )
    vols = load_dicom_series(sdir)
    assert len(vols) == 1
    v = vols[0]
    assert np.unravel_index(int(np.argmax(v.volume[0])), v.volume[0].shape) == (4, 4)
    assert any(w.code == "MONOCHROME1_INVERTED" for w in v.warnings)


def test_zero_phi_leakage_in_serialized_outputs(phantom: dict[str, object]) -> None:
    study = load_dicom_study(Path(str(phantom["study_dir"])))
    serialized = json.dumps(study.summary_dict())

    for vol in study.volumes:
        assert vol.metadata.phi_fields_stripped >= 4

    for secret in phantom["phi_secrets"]:  # type: ignore[union-attr]
        assert secret not in serialized
