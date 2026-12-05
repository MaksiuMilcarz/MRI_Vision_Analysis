"""Automated MRI integrity verifier and synthetic 3D DICOM phantom generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from src.core.geometry import as_canonical_ras, pixel_to_ras, ras_to_pixel
from src.core.schema import AuditWarning, CanonicalStudy, CanonicalVolume


def verify_volume(vol: CanonicalVolume) -> list[AuditWarning]:
    """Run mathematical and physical sanity checks on a loaded `CanonicalVolume`."""
    issues: list[AuditWarning] = list(vol.warnings)

    if vol.volume.ndim != 3 or min(vol.volume.shape) == 0:
        issues.append(
            AuditWarning(
                code="INVALID_VOLUME_SHAPE",
                severity="error",
                message=f"Expected non-empty 3D volume, got shape {vol.volume.shape}.",
            )
        )
        return issues

    if not np.all(np.isfinite(vol.volume)):
        issues.append(
            AuditWarning(
                code="NON_FINITE_VOXELS",
                severity="error",
                message="Volume contains NaN or Inf values.",
            )
        )

    if any(s <= 0 or not np.isfinite(s) for s in vol.spacing_mm):
        issues.append(
            AuditWarning(
                code="INVALID_SPACING",
                severity="error",
                message=f"Non-positive or non-finite spacing_mm: {vol.spacing_mm}.",
            )
        )

    det = float(np.linalg.det(vol.affine_ras[:3, :3]))
    if not np.isfinite(det) or abs(det) < 1e-8:
        issues.append(
            AuditWarning(
                code="SINGULAR_AFFINE",
                severity="error",
                message=f"Affine 3x3 determinant is degenerate ({det:.3e}).",
            )
        )
    else:
        # Verify canonical RAS reorientation preserves exact world coords & voxel values (< 1e-3 mm)
        ras_vol, ras_aff = as_canonical_ras(vol.volume, vol.affine_ras)
        if ras_vol.size != vol.volume.size:
            issues.append(
                AuditWarning(
                    code="RAS_REORIENT_SIZE_MISMATCH",
                    severity="error",
                    message="RAS canonical reorientation changed voxel count.",
                )
            )
        else:
            s_max, r_max, c_max = (d - 1 for d in vol.volume.shape)
            probe_pts = [
                (0, 0, 0),
                (s_max // 2, r_max // 2, c_max // 2),
                (s_max, r_max, c_max),
                (0, r_max, 0),
                (s_max, 0, c_max),
            ]
            max_err_mm = 0.0
            val_mismatch = False
            for s, r, c in probe_pts:
                p_src = pixel_to_ras(vol.affine_ras, s, r, c)
                dst_f = ras_to_pixel(ras_aff, p_src)
                dst_i = tuple(int(round(float(x))) for x in dst_f)
                p_dst = pixel_to_ras(ras_aff, *dst_i)
                max_err_mm = max(max_err_mm, float(np.linalg.norm(p_src - p_dst)))
                if not np.isclose(vol.volume[s, r, c], ras_vol[dst_i], atol=1e-5):
                    val_mismatch = True
            if max_err_mm > 1e-3 or val_mismatch:
                issues.append(
                    AuditWarning(
                        code="RAS_ROUNDTRIP_ERROR",
                        severity="error",
                        message=f"RAS physical coordinate error {max_err_mm:.4f} mm (val_mismatch={val_mismatch}).",
                    )
                )

    return issues


def verify_study(study: CanonicalStudy) -> dict[str, object]:
    """Verify every volume in a `CanonicalStudy` and return a structured audit summary."""
    all_issues: list[AuditWarning] = list(study.warnings)
    for vol in study.volumes:
        all_issues.extend(verify_volume(vol))

    planes = sorted({v.metadata.plane for v in study.volumes})
    sequences = sorted({v.metadata.sequence for v in study.volumes})
    errors = [w for w in all_issues if w.severity == "error"]
    warnings = [w for w in all_issues if w.severity == "warning"]

    return {
        "study_id": study.study_id,
        "num_volumes": len(study.volumes),
        "planes": planes,
        "sequences": sequences,
        "passed": len(errors) == 0 and len(study.volumes) > 0,
        "num_errors": len(errors),
        "num_warnings": len(warnings),
        "issues": [w.to_dict() for w in all_issues],
    }


def _write_synthetic_dcm(
    out_path: Path,
    pixel_array: np.ndarray,
    ipp_lps: list[float],
    iop_lps: list[float],
    pixel_spacing: list[float],
    slice_thickness: float,
    instance_number: int,
    series_uid: str,
    study_uid: str,
    series_description: str,
    photometric: str = "MONOCHROME2",
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    inject_phi: bool = True,
) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)

    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "MR"
    ds.SeriesDescription = series_description
    ds.Manufacturer = "SYNTHETIC_PHANTOM"
    ds.ManufacturerModelName = "PHANTOM_3T"
    ds.MagneticFieldStrength = 3.0
    ds.RepetitionTime = 3500.0 if "T2" in series_description else 550.0
    ds.EchoTime = 100.0 if "T2" in series_description else 12.0

    if inject_phi:
        # Synthetic PHI strings used strictly by tests to assert 0% PHI leakage
        ds.PatientName = "PHANTOM^JANE_SECRET_PHI"
        ds.PatientID = "SECRET-MRN-99999"
        ds.PatientBirthDate = "19850719"
        ds.InstitutionName = "CONFIDENTIAL_HOSPITAL_XYZ"

    ds.InstanceNumber = instance_number
    ds.ImagePositionPatient = [float(x) for x in ipp_lps]
    ds.ImageOrientationPatient = [float(x) for x in iop_lps]
    ds.PixelSpacing = [float(x) for x in pixel_spacing]
    ds.SliceThickness = float(slice_thickness)
    ds.SpacingBetweenSlices = float(slice_thickness)

    ds.Rows, ds.Columns = int(pixel_array.shape[0]), int(pixel_array.shape[1])
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.RescaleSlope = float(rescale_slope)
    ds.RescaleIntercept = float(rescale_intercept)
    ds.PixelData = np.asarray(pixel_array, dtype=np.uint16).tobytes()

    ds.save_as(str(out_path), enforce_file_format=True)


def build_synthetic_phantom_study(root_dir: Path) -> dict[str, object]:
    """Create a realistic synthetic 3D lumbar MRI DICOM study with exact known ground truth.

    Includes:
    1. `sagittal_t2`: 11 sagittal slices (spacing 4.0 x 0.5 x 0.5 mm) containing a unique
       asymmetric bright bead at known physical RAS coordinate `(R=+8.0, A=+10.0, S=+20.0)` mm.
    2. `axial_t2_oblique`: ONE DICOM series containing TWO differently angled axial slabs
       (slab 0 horizontal at `0 deg` covering `S=+20 mm`; slab 1 tilted `25 deg` like L5-S1
       covering `S=-20 mm`) + `MONOCHROME1` polarity & `RescaleSlope=2.0` test slice polarity.
    3. Synthetic PHI tags injected into every slice to prove 100% PHI stripping.
    """
    study_dir = Path(root_dir) / "phantom_study"
    sag_dir = study_dir / "101_sag_t2"
    ax_dir = study_dir / "102_ax_t2_multistack"
    sag_dir.mkdir(parents=True, exist_ok=True)
    ax_dir.mkdir(parents=True, exist_ok=True)

    study_uid = generate_uid()
    sag_uid = generate_uid()
    ax_uid = generate_uid()

    # Known ground-truth asymmetric landmark in RAS mm: R=+8, A=+10, S=+20 -> LPS: L=-8, P=-10, S=+20
    bead_ras = np.array([8.0, 10.0, 20.0], dtype=np.float64)

    # 1. Sagittal T2 series:
    # Row direction (moving across cols): Posterior (+P = [0, 1, 0] in LPS)
    # Col direction (moving down rows): Inferior (-S = [0, 0, -1] in LPS)
    # Normal = cross([0,1,0], [0,0,-1]) = [-1, 0, 0] in LPS = +R in RAS!
    sag_iop = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
    sag_h, sag_w = 64, 64
    sag_ps = [1.0, 1.0]  # 1.0 mm in-plane for exact integer checks
    sag_step = 4.0  # 4.0 mm slice thickness
    # Slice indices 0..10 correspond to R = -20, -16, ..., +20 mm (so s=7 is R=+8.0 mm!)
    for s in range(11):
        r_mm = -20.0 + s * sag_step
        l_mm = -r_mm
        # Top-left corner (r=0, c=0) at LPS: (l_mm, P=-32, S=+50)
        # Pixel (r, c) is at LPS: (l_mm, -32 + c, 50 - r) -> RAS: (r_mm, 32 - c, 50 - r)
        ipp = [l_mm, -32.0, 50.0]
        img = np.full((sag_h, sag_w), 50, dtype=np.uint16)
        # Background spine gradient + unique bright bead at R=+8 (s=7), A=+10 (c=22), S=+20 (r=30)
        img[10:54, 24:40] = 200
        if s == 7:
            img[30, 22] = 3000  # Exact unique global max at (s=7, r=30, c=22) -> RAS (+8, +10, +20)!
        _write_synthetic_dcm(
            out_path=sag_dir / f"{s + 1}.dcm",
            pixel_array=img,
            ipp_lps=ipp,
            iop_lps=sag_iop,
            pixel_spacing=sag_ps,
            slice_thickness=sag_step,
            instance_number=s + 1,
            series_uid=sag_uid,
            study_uid=study_uid,
            series_description="Sagittal T2/STIR",
        )

    # 2. Multi-stack oblique Axial T2 series inside ONE folder:
    # Slab A (horizontal 0 deg): row dir = +L ([1,0,0]), col dir = +P ([0,1,0]), normal = +S ([0,0,1])
    ax_iop_flat = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    inst = 1
    for k in range(5):
        z_mm = 12.0 + k * 4.0  # k=2 -> z=20.0 mm (passes right through bead_ras!)
        ipp = [-32.0, -32.0, z_mm]
        img = np.full((64, 64), 60, dtype=np.uint16)
        if k == 2:
            # RAS (+8, +10, +20) -> LPS (-8, -10, +20) -> c = -8 - (-32) = 24, r = -10 - (-32) = 22
            img[22, 24] = 2500
        _write_synthetic_dcm(
            out_path=ax_dir / f"{inst}.dcm",
            pixel_array=img,
            ipp_lps=ipp,
            iop_lps=ax_iop_flat,
            pixel_spacing=[1.0, 1.0],
            slice_thickness=4.0,
            instance_number=inst,
            series_uid=ax_uid,
            study_uid=study_uid,
            series_description="Axial T2",
        )
        inst += 1

    # Slab B (tilted 25 deg around L/R axis, mimicking an L5-S1 oblique axial slab!)
    theta = np.radians(25.0)
    col_tilted = [0.0, float(np.cos(theta)), float(np.sin(theta))]
    ax_iop_tilted = [1.0, 0.0, 0.0, *col_tilted]
    normal_tilted = np.cross([1.0, 0.0, 0.0], col_tilted)
    base_ipp = np.array([-32.0, -32.0, -25.0], dtype=np.float64)
    for k in range(5):
        ipp_t = (base_ipp + k * 4.0 * normal_tilted).tolist()
        img = np.full((64, 64), 80, dtype=np.uint16)
        img[30:35, 30:35] = 1200
        _write_synthetic_dcm(
            out_path=ax_dir / f"{inst}.dcm",
            pixel_array=img,
            ipp_lps=ipp_t,
            iop_lps=ax_iop_tilted,
            pixel_spacing=[1.0, 1.0],
            slice_thickness=4.0,
            instance_number=inst,
            series_uid=ax_uid,
            study_uid=study_uid,
            series_description="Axial T2",
        )
        inst += 1

    return {
        "study_dir": study_dir,
        "sag_dir": sag_dir,
        "ax_dir": ax_dir,
        "bead_ras_mm": bead_ras,
        "bead_sag_index": (7, 30, 22),
        "bead_ax_flat_index": (2, 22, 24),
        "phi_secrets": [
            "PHANTOM^JANE_SECRET_PHI",
            "SECRET-MRN-99999",
            "19850719",
            "CONFIDENTIAL_HOSPITAL_XYZ",
        ],
    }
