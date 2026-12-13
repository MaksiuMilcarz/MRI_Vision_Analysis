"""PHI-safe clinical DICOM reader, oblique multi-stack splitter, and fast header auditor."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom.dataset import Dataset

from src.core.geometry import build_affine_ras, classify_orientation, lps_to_ras_point
from src.core.schema import (
    AuditWarning,
    CanonicalStudy,
    CanonicalVolume,
    SequenceName,
    SeriesMetadata,
)

# Known PHI tags checked ONLY to count & confirm they are stripped — values are NEVER retained.
PHI_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientWeight",
    "PatientAddress",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "AccessionNumber",
)

DICOM_EXTENSIONS = {".dcm", ".ima"}


def is_dicom_file(path: Path) -> bool:
    """Fast check for DICOM files (.dcm, .ima, or extensionless files with DICM preamble)."""
    if not path.is_file() or path.name.startswith("."):
        return False
    if path.suffix.lower() in DICOM_EXTENSIONS:
        return True
    if path.suffix == "":
        try:
            with path.open("rb") as fh:
                fh.seek(128)
                return fh.read(4) == b"DICM"
        except OSError:
            return False
    return False


def list_dicom_files(series_dir: Path) -> list[Path]:
    """Return deterministically sorted DICOM files directly inside `series_dir`."""
    files = [p for p in series_dir.iterdir() if is_dicom_file(p)]
    return sorted(files, key=lambda p: (len(p.name), p.name))


def _safe_float(ds: Dataset, tag: str) -> float | None:
    val = ds.get(tag)
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(ds: Dataset, tag: str, default: int | None = None) -> int | None:
    val = ds.get(tag)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_str(ds: Dataset, tag: str) -> str:
    val = ds.get(tag)
    if val is None:
        return ""
    return str(val).strip()


def _safe_vec(ds: Dataset, tag: str, expected_len: int) -> np.ndarray | None:
    val = ds.get(tag)
    if val is None:
        return None
    try:
        arr = np.array([float(x) for x in val], dtype=np.float64)
        if arr.shape == (expected_len,) and np.all(np.isfinite(arr)):
            return arr
    except (TypeError, ValueError):
        return None
    return None


def _count_phi_tags(ds: Dataset) -> int:
    count = 0
    for tag in PHI_TAGS:
        val = ds.get(tag)
        if val is not None and str(val).strip() != "":
            count += 1
    return count


def infer_sequence(
    series_description: str,
    tr_ms: float | None = None,
    te_ms: float | None = None,
) -> SequenceName:
    """Infer MRI contrast sequence from description with TR/TE physics fallback."""
    desc = series_description.upper()
    if "SPACE" in desc or "3D_T2" in desc or "VISTA" in desc or "CUBE" in desc:
        return "T2-SPACE"
    if "STIR" in desc or "FAT" in desc or "FS" in desc or "SPAIR" in desc or "DIXON" in desc:
        return "STIR/T2-FS"
    if "T1" in desc:
        return "T1"
    if "T2" in desc:
        return "T2"
    if tr_ms is not None and te_ms is not None:
        if tr_ms < 950.0 and te_ms < 35.0:
            return "T1"
        if tr_ms > 1500.0 and te_ms > 55.0:
            return "T2"
    return "unknown"


def _fast_sample_1d(arr: np.ndarray, max_samples: int = 65536) -> np.ndarray:
    """Stride-subsample large 3D volumes for sub-millisecond percentile & SNR stats."""
    flat = arr.ravel()
    step = max(1, flat.size // max_samples)
    return flat[::step]


def _estimate_snr(volume: np.ndarray) -> float | None:
    """Robust foreground-to-background SNR proxy using border noise & upper-quartile tissue."""
    if volume.size == 0:
        return None
    sample = _fast_sample_1d(volume)
    finite = sample[np.isfinite(sample)]
    if finite.size < 64:
        return None
    p10, p50, p95 = [float(x) for x in np.percentile(finite, [10, 50, 95])]
    bg = finite[finite <= p10]
    fg = finite[(finite >= p50) & (finite <= p95)]
    if bg.size < 16 or fg.size < 16:
        return None
    noise_std = float(np.std(bg))
    if noise_std < 1e-6:
        p20 = float(np.percentile(finite, 20))
        low = finite[finite <= p20]
        mad = float(np.median(np.abs(low - np.median(low)))) * 1.4826
        noise_std = mad if mad > 1e-6 else float(np.std(finite)) * 0.05
    if noise_std < 1e-6:
        return None
    return float(np.mean(fg) / noise_std)


@dataclass
class _SliceRecord:
    path: Path
    instance_number: int
    rows: int
    cols: int
    ipp_lps: np.ndarray | None
    iop_lps: np.ndarray | None
    pixel_spacing_mm: tuple[float, float]
    slice_thickness_mm: float | None
    spacing_between_slices_mm: float | None
    series_description: str
    field_strength_t: float | None
    manufacturer: str
    model_name: str
    tr_ms: float | None
    te_ms: float | None
    photometric: str
    transfer_syntax: str
    bits_stored: int | None
    rescale_slope: float
    rescale_intercept: float
    phi_count: int
    pixel_array: np.ndarray | None = None


def read_dicom_slice(path: Path, load_pixels: bool = True) -> _SliceRecord:
    """Read a single DICOM slice into a PHI-free `_SliceRecord`."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=not load_pixels, force=True)

    ps_vec = _safe_vec(ds, "PixelSpacing", 2)
    pixel_spacing = (float(ps_vec[0]), float(ps_vec[1])) if ps_vec is not None else (1.0, 1.0)
    ipp = _safe_vec(ds, "ImagePositionPatient", 3)
    iop = _safe_vec(ds, "ImageOrientationPatient", 6)

    inst = _safe_int(ds, "InstanceNumber")
    if inst is None:
        # Fallback to numeric filename stem (standard in RSNA: 1.dcm, 2.dcm, ...)
        try:
            inst = int(path.stem)
        except ValueError:
            inst = 0

    rows = _safe_int(ds, "Rows", 0) or 0
    cols = _safe_int(ds, "Columns", 0) or 0
    slope = _safe_float(ds, "RescaleSlope")
    intercept = _safe_float(ds, "RescaleIntercept")
    slope_f = slope if slope is not None else 1.0
    intercept_f = intercept if intercept is not None else 0.0

    transfer_syntax = ""
    if hasattr(ds, "file_meta") and ds.file_meta is not None:
        transfer_syntax = str(ds.file_meta.get("TransferSyntaxUID", ""))

    photometric = _safe_str(ds, "PhotometricInterpretation")

    pixels: np.ndarray | None = None
    if load_pixels:
        raw = ds.pixel_array
        if raw.ndim == 3:
            # Handle multi-frame or RGB grayscale cleanly
            raw = raw[..., 0] if raw.shape[-1] in (3, 4) else raw[0]
        arr = raw.astype(np.float32) * np.float32(slope_f) + np.float32(intercept_f)
        if photometric.upper() == "MONOCHROME1":
            arr = float(np.max(arr)) - arr
        pixels = arr
        rows, cols = int(arr.shape[0]), int(arr.shape[1])

    return _SliceRecord(
        path=path,
        instance_number=inst,
        rows=rows,
        cols=cols,
        ipp_lps=ipp,
        iop_lps=iop,
        pixel_spacing_mm=pixel_spacing,
        slice_thickness_mm=_safe_float(ds, "SliceThickness"),
        spacing_between_slices_mm=_safe_float(ds, "SpacingBetweenSlices"),
        series_description=_safe_str(ds, "SeriesDescription"),
        field_strength_t=_safe_float(ds, "MagneticFieldStrength"),
        manufacturer=_safe_str(ds, "Manufacturer"),
        model_name=_safe_str(ds, "ManufacturerModelName"),
        tr_ms=_safe_float(ds, "RepetitionTime"),
        te_ms=_safe_float(ds, "EchoTime"),
        photometric=photometric,
        transfer_syntax=transfer_syntax,
        bits_stored=_safe_int(ds, "BitsStored"),
        rescale_slope=slope_f,
        rescale_intercept=intercept_f,
        phi_count=_count_phi_tags(ds),
        pixel_array=pixels,
    )


def _orientation_matches(iop_a: np.ndarray | None, iop_b: np.ndarray | None, tol_deg: float) -> bool:
    if iop_a is None or iop_b is None:
        return iop_a is None and iop_b is None
    cos_thresh = math.cos(math.radians(tol_deg))
    r1 = iop_a[:3] / max(float(np.linalg.norm(iop_a[:3])), 1e-12)
    c1 = iop_a[3:6] / max(float(np.linalg.norm(iop_a[3:6])), 1e-12)
    r2 = iop_b[:3] / max(float(np.linalg.norm(iop_b[:3])), 1e-12)
    c2 = iop_b[3:6] / max(float(np.linalg.norm(iop_b[3:6])), 1e-12)
    return float(np.dot(r1, r2)) >= cos_thresh and float(np.dot(c1, c2)) >= cos_thresh


def _cluster_into_substacks(
    records: list[_SliceRecord],
    angle_tol_deg: float = 2.5,
) -> list[list[_SliceRecord]]:
    """Split a DICOM series into geometrically coherent sub-stacks.

    Clinical lumbar axial series frequently bundle 3-5 angled disc slabs inside a single
    DICOM series. Grouping by `(rows, cols)` and `ImageOrientationPatient` angle keeps
    each oblique slab geometrically pure with its own exact 4x4 affine.
    """
    clusters: list[list[_SliceRecord]] = []
    for rec in records:
        placed = False
        for group in clusters:
            ref = group[0]
            if (
                rec.rows == ref.rows
                and rec.cols == ref.cols
                and _orientation_matches(rec.iop_lps, ref.iop_lps, angle_tol_deg)
            ):
                group.append(rec)
                placed = True
                break
        if not placed:
            clusters.append([rec])

    # Sort slices within each cluster monotonically along its slice normal
    ordered_clusters: list[list[_SliceRecord]] = []
    for group in clusters:
        if all(r.ipp_lps is not None and r.iop_lps is not None for r in group):
            iop = group[0].iop_lps
            assert iop is not None
            normal = np.cross(iop[:3], iop[3:6])
            n_norm = float(np.linalg.norm(normal))
            if n_norm > 1e-6:
                normal = normal / n_norm
                group.sort(key=lambda r: (float(np.dot(r.ipp_lps, normal)), r.instance_number))  # type: ignore[arg-type]
            else:
                group.sort(key=lambda r: r.instance_number)
        else:
            group.sort(key=lambda r: r.instance_number)
        ordered_clusters.append(group)

    # Order sub-stacks anatomically (Superior -> Inferior along RAS Z if available)
    def _cluster_sort_key(group: list[_SliceRecord]) -> tuple[float, int]:
        ipps = [r.ipp_lps for r in group if r.ipp_lps is not None]
        if not ipps:
            return (0.0, group[0].instance_number)
        mean_ras = lps_to_ras_point(np.mean(ipps, axis=0))
        # Descending Z (Superior -> Inferior) for axial stacks, ascending X for sagittal
        return (-float(mean_ras[2]), group[0].instance_number)

    ordered_clusters.sort(key=_cluster_sort_key)
    return ordered_clusters


def _build_volume_from_cluster(
    study_id: str,
    series_id: str,
    cluster: list[_SliceRecord],
    substack_index: int,
    num_substacks: int,
    external_description: str | None = None,
    load_pixels: bool = True,
) -> CanonicalVolume:
    warnings: list[AuditWarning] = []
    rep = cluster[0]

    if num_substacks > 1:
        warnings.append(
            AuditWarning(
                code="MULTI_STACK_SERIES",
                severity="info",
                message=f"Series split into {num_substacks} coherent sub-stacks (viewing #{substack_index + 1}).",
            )
        )

    if any(r.photometric.upper() == "MONOCHROME1" for r in cluster):
        warnings.append(
            AuditWarning(
                code="MONOCHROME1_INVERTED",
                severity="info",
                message="MONOCHROME1 polarity inverted to match standard bright-CSF grayscale.",
            )
        )

    # Spatial geometry & spacing verification
    has_spatial = all(r.ipp_lps is not None and r.iop_lps is not None for r in cluster)
    if has_spatial:
        iop = rep.iop_lps
        assert iop is not None
        plane, is_oblique, oblique_deg = classify_orientation(iop)
        normal = np.cross(iop[:3], iop[3:6])
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        ipps_lps = np.stack([r.ipp_lps for r in cluster], axis=0)  # type: ignore[arg-type]
        slice_positions_ras = lps_to_ras_point(ipps_lps)

        if len(cluster) > 1:
            projs = ipps_lps @ normal
            diffs = np.diff(projs)
            if np.any(diffs < 1e-3):
                warnings.append(
                    AuditWarning(
                        code="DUPLICATE_OR_ZERO_SLICE_GAP",
                        severity="warning",
                        message=f"Min slice projection step is {float(np.min(diffs)):.4f} mm.",
                    )
                )
            pos_diffs = diffs[diffs > 1e-3]
            median_gap = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (rep.slice_thickness_mm or 1.0)
            max_gap = float(np.max(diffs))
            if max_gap > max(1.5 * median_gap, median_gap + 1.0):
                warnings.append(
                    AuditWarning(
                        code="NON_UNIFORM_SLICE_SPACING",
                        severity="warning",
                        message=f"Slice spacing varies (median {median_gap:.2f} mm, max {max_gap:.2f} mm).",
                    )
                )
            slice_step_lps = (ipps_lps[-1] - ipps_lps[0]) / float(len(cluster) - 1)
            slice_spacing = float(np.linalg.norm(slice_step_lps))
            if slice_spacing < 1e-4:
                slice_spacing = rep.slice_spacing_mm if hasattr(rep, "slice_spacing_mm") else (rep.slice_thickness_mm or 1.0)
                slice_step_lps = normal * slice_spacing
        else:
            slice_spacing = rep.spacing_between_slices_mm or rep.slice_thickness_mm or 1.0
            slice_step_lps = normal * slice_spacing

        affine_ras = build_affine_ras(
            first_ipp_lps=ipps_lps[0],
            iop_lps=iop,
            pixel_spacing_mm=rep.pixel_spacing_mm,
            slice_step_lps=slice_step_lps,
        )
    else:
        plane, is_oblique, oblique_deg = "unknown", False, 0.0
        slice_spacing = rep.spacing_between_slices_mm or rep.slice_thickness_mm or 1.0
        affine_ras = np.diag([slice_spacing, rep.pixel_spacing_mm[0], rep.pixel_spacing_mm[1], 1.0])
        slice_positions_ras = np.zeros((len(cluster), 3), dtype=np.float64)
        warnings.append(
            AuditWarning(
                code="MISSING_SPATIAL_TAGS",
                severity="warning",
                message="Missing ImagePositionPatient or ImageOrientationPatient; used fallback spacing.",
            )
        )

    # Description fallback: prefer DICOM tag, enrich with external catalog label if empty
    desc = rep.series_description or (external_description or "")
    if plane == "unknown" and external_description:
        ext_up = external_description.upper()
        if "SAGITTAL" in ext_up:
            plane = "sagittal"
        elif "AXIAL" in ext_up:
            plane = "axial"
        elif "CORONAL" in ext_up:
            plane = "coronal"

    sequence = infer_sequence(desc, rep.tr_ms, rep.te_ms)
    if sequence == "unknown" and external_description:
        sequence = infer_sequence(external_description, rep.tr_ms, rep.te_ms)

    inplane_min = max(min(rep.pixel_spacing_mm), 1e-6)
    anisotropy = float(slice_spacing / inplane_min)

    if load_pixels:
        vol_arr = np.stack([r.pixel_array for r in cluster], axis=0).astype(np.float32)  # type: ignore[arg-type]
        if not np.all(np.isfinite(vol_arr)):
            warnings.append(
                AuditWarning(
                    code="NON_FINITE_PIXELS",
                    severity="error",
                    message="Volume contains NaN or Inf pixel values.",
                )
            )
            vol_arr = np.nan_to_num(vol_arr, nan=0.0, posinf=0.0, neginf=0.0)
        v_min = float(np.min(vol_arr))
        v_max = float(np.max(vol_arr))
        if v_max - v_min < 1e-6:
            warnings.append(
                AuditWarning(
                    code="CONSTANT_VOLUME",
                    severity="error",
                    message="All voxel intensities are constant (blank/corrupted scan).",
                )
            )
        p01, p50, p99 = [float(x) for x in np.percentile(_fast_sample_1d(vol_arr), [1, 50, 99])]
        snr = _estimate_snr(vol_arr)
    else:
        vol_arr = np.empty((0, rep.rows, rep.cols), dtype=np.float32)
        v_min = v_max = p01 = p50 = p99 = snr = None

    meta = SeriesMetadata(
        study_id=str(study_id),
        series_id=str(series_id),
        substack_index=substack_index,
        num_substacks=num_substacks,
        series_description=desc,
        plane=plane,
        sequence=sequence,
        field_strength_t=rep.field_strength_t,
        manufacturer=rep.manufacturer,
        model_name=rep.model_name,
        tr_ms=rep.tr_ms,
        te_ms=rep.te_ms,
        rows=rep.rows,
        cols=rep.cols,
        num_slices=len(cluster),
        pixel_spacing_mm=rep.pixel_spacing_mm,
        slice_thickness_mm=rep.slice_thickness_mm,
        slice_spacing_mm=float(slice_spacing),
        anisotropy_ratio=anisotropy,
        is_oblique=is_oblique,
        oblique_angle_deg=oblique_deg,
        photometric_interpretation=rep.photometric,
        transfer_syntax_uid=rep.transfer_syntax,
        bits_stored=rep.bits_stored,
        rescale_slope=rep.rescale_slope,
        rescale_intercept=rep.rescale_intercept,
        intensity_min=v_min,
        intensity_max=v_max,
        intensity_p01=p01,
        intensity_p50=p50,
        intensity_p99=p99,
        snr_estimate=snr,
        phi_fields_stripped=max(r.phi_count for r in cluster),
    )

    return CanonicalVolume(
        volume=vol_arr,
        affine_ras=affine_ras,
        spacing_mm=(float(slice_spacing), float(rep.pixel_spacing_mm[0]), float(rep.pixel_spacing_mm[1])),
        instance_numbers=[r.instance_number for r in cluster],
        slice_positions_ras=slice_positions_ras,
        metadata=meta,
        warnings=warnings,
    )


def load_dicom_series(
    series_dir: Path,
    study_id: str | None = None,
    series_id: str | None = None,
    external_description: str | None = None,
    load_pixels: bool = True,
    angle_tol_deg: float = 2.5,
) -> list[CanonicalVolume]:
    """Load a DICOM series directory into one or more geometrically coherent `CanonicalVolume`s."""
    series_path = Path(series_dir)
    sid = series_id or series_path.name
    stid = study_id or series_path.parent.name

    files = list_dicom_files(series_path)
    if not files:
        return []

    records: list[_SliceRecord] = []
    decode_errors: list[str] = []

    def _read_one(fpath: Path) -> tuple[_SliceRecord | None, str | None]:
        try:
            return read_dicom_slice(fpath, load_pixels=load_pixels), None
        except Exception as exc:  # noqa: BLE001
            return None, f"{fpath.name}: {type(exc).__name__}"

    if load_pixels and len(files) >= 6:
        with ThreadPoolExecutor(max_workers=min(8, len(files))) as pool:
            for rec, err in pool.map(_read_one, files):
                if rec is not None:
                    records.append(rec)
                elif err is not None:
                    decode_errors.append(err)
    else:
        for fpath in files:
            rec, err = _read_one(fpath)
            if rec is not None:
                records.append(rec)
            elif err is not None:
                decode_errors.append(err)

    if not records:
        return []

    clusters = _cluster_into_substacks(records, angle_tol_deg=angle_tol_deg)
    volumes: list[CanonicalVolume] = []
    for idx, cluster in enumerate(clusters):
        vol = _build_volume_from_cluster(
            study_id=stid,
            series_id=sid,
            cluster=cluster,
            substack_index=idx,
            num_substacks=len(clusters),
            external_description=external_description,
            load_pixels=load_pixels,
        )
        if decode_errors and idx == 0:
            vol.warnings.append(
                AuditWarning(
                    code="SLICE_DECODE_ERRORS",
                    severity="error",
                    message=f"{len(decode_errors)} slice(s) failed decode (e.g., {decode_errors[0]}).",
                )
            )
        volumes.append(vol)
    return volumes


def inspect_dicom_headers_fast(
    series_dir: Path,
    study_id: str | None = None,
    series_id: str | None = None,
    external_description: str | None = None,
) -> list[dict[str, Any]]:
    """Header-only (`stop_before_pixels=True`) fast series audit for dataset-scale EDA."""
    volumes = load_dicom_series(
        series_dir=series_dir,
        study_id=study_id,
        series_id=series_id,
        external_description=external_description,
        load_pixels=False,
    )
    rows: list[dict[str, Any]] = []
    for vol in volumes:
        d = vol.metadata.to_dict()
        d["warning_codes"] = "|".join(w.code for w in vol.warnings)
        d["has_error"] = any(w.severity == "error" for w in vol.warnings)
        d["has_warning"] = any(w.severity == "warning" for w in vol.warnings)
        rows.append(d)
    return rows


def load_dicom_study(
    study_dir: Path,
    study_id: str | None = None,
    series_descriptions: dict[str, str] | None = None,
    load_pixels: bool = True,
) -> CanonicalStudy:
    """Load an entire multi-series clinical MRI DICOM study folder (RSNA or personal export).

    Supports both nested `study_dir/<series_id>/*.dcm` (RSNA layout) and flat hospital exports
    where DICOMs sit directly inside `study_dir` grouped by `SeriesInstanceUID`.
    """
    study_path = Path(study_dir)
    stid = study_id or study_path.name
    desc_map = {str(k): str(v) for k, v in (series_descriptions or {}).items()}
    study = CanonicalStudy(study_id=stid)

    subdirs = sorted([p for p in study_path.iterdir() if p.is_dir() and not p.name.startswith(".")])
    series_dirs = [d for d in subdirs if list_dicom_files(d)]

    if series_dirs:
        if load_pixels and len(series_dirs) > 1:
            def _load_one_dir(sdir: Path) -> list[CanonicalVolume]:
                sid = sdir.name
                return load_dicom_series(
                    series_dir=sdir,
                    study_id=stid,
                    series_id=sid,
                    external_description=desc_map.get(sid),
                    load_pixels=load_pixels,
                )

            with ThreadPoolExecutor(max_workers=min(4, len(series_dirs))) as pool:
                for vols in pool.map(_load_one_dir, series_dirs):
                    study.volumes.extend(vols)
        else:
            for sdir in series_dirs:
                sid = sdir.name
                vols = load_dicom_series(
                    series_dir=sdir,
                    study_id=stid,
                    series_id=sid,
                    external_description=desc_map.get(sid),
                    load_pixels=load_pixels,
                )
                study.volumes.extend(vols)
    else:
        # Handle arbitrary nested/flat personal hospital DICOM exports grouped by SeriesInstanceUID
        all_dicoms = [p for p in sorted(study_path.rglob("*")) if is_dicom_file(p)]
        if not all_dicoms:
            study.warnings.append(
                AuditWarning(
                    code="NO_DICOM_FILES",
                    severity="error",
                    message=f"No readable DICOM files found under {study_path.name}.",
                )
            )
            return study

        by_uid: dict[str, list[Path]] = {}
        for fpath in all_dicoms:
            try:
                ds = pydicom.dcmread(str(fpath), stop_before_pixels=True, force=True)
                uid = str(ds.get("SeriesInstanceUID", fpath.parent.name))
            except Exception:  # noqa: BLE001
                uid = fpath.parent.name
            by_uid.setdefault(uid, []).append(fpath)

        for idx, (uid, files) in enumerate(sorted(by_uid.items())):
            records: list[_SliceRecord] = []
            for fpath in files:
                try:
                    records.append(read_dicom_slice(fpath, load_pixels=load_pixels))
                except Exception:  # noqa: BLE001
                    continue
            if not records:
                continue
            clusters = _cluster_into_substacks(records)
            short_sid = uid[-12:] if len(uid) > 16 else uid or f"series_{idx + 1}"
            for c_idx, cluster in enumerate(clusters):
                study.volumes.append(
                    _build_volume_from_cluster(
                        study_id=stid,
                        series_id=short_sid,
                        cluster=cluster,
                        substack_index=c_idx,
                        num_substacks=len(clusters),
                        external_description=desc_map.get(short_sid),
                        load_pixels=load_pixels,
                    )
                )

    return study
