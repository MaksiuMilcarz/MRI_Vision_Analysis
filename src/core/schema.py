"""Typed data contracts for PHI-safe clinical MRI studies and audit diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

PlaneName = Literal["sagittal", "axial", "coronal", "oblique", "unknown"]
SequenceName = Literal["T1", "T2", "STIR/T2-FS", "T2-SPACE", "unknown"]
WarningSeverity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class AuditWarning:
    """Structured geometry, intensity, or metadata audit finding."""

    code: str
    severity: WarningSeverity
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass(frozen=True)
class SeriesMetadata:
    """Strictly PHI-free technical and geometric metadata for a DICOM series/sub-stack."""

    study_id: str
    series_id: str
    substack_index: int = 0
    num_substacks: int = 1
    series_description: str = ""
    plane: PlaneName = "unknown"
    sequence: SequenceName = "unknown"
    field_strength_t: float | None = None
    manufacturer: str = ""
    model_name: str = ""
    tr_ms: float | None = None
    te_ms: float | None = None
    rows: int = 0
    cols: int = 0
    num_slices: int = 0
    pixel_spacing_mm: tuple[float, float] = (1.0, 1.0)
    slice_thickness_mm: float | None = None
    slice_spacing_mm: float = 1.0
    anisotropy_ratio: float = 1.0
    is_oblique: bool = False
    oblique_angle_deg: float = 0.0
    photometric_interpretation: str = ""
    transfer_syntax_uid: str = ""
    bits_stored: int | None = None
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    intensity_min: float | None = None
    intensity_max: float | None = None
    intensity_p01: float | None = None
    intensity_p50: float | None = None
    intensity_p99: float | None = None
    snr_estimate: float | None = None
    phi_fields_stripped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CanonicalVolume:
    """A geometrically coherent 3D MRI sub-stack in native slice order with exact RAS affine.

    Array layout: `(num_slices, rows, cols)` of `float32`.
    Affine `affine_ras` (`4x4`, `float64`) maps `(slice_idx, row, col, 1)` -> `(R, A, S, 1)` in mm.
    """

    volume: np.ndarray
    affine_ras: np.ndarray
    spacing_mm: tuple[float, float, float]  # (slice_spacing, row_spacing, col_spacing)
    instance_numbers: list[int]
    slice_positions_ras: np.ndarray  # shape (num_slices, 3)
    metadata: SeriesMetadata
    warnings: list[AuditWarning] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(d) for d in self.volume.shape)  # type: ignore[return-value]

    def slice_index_for_instance(self, instance_number: int) -> int | None:
        """Map a DICOM InstanceNumber to its 0-based index along axis 0."""
        try:
            return self.instance_numbers.index(int(instance_number))
        except ValueError:
            return None


@dataclass
class CanonicalStudy:
    """Multi-series clinical MRI study containing one or more coherent 3D volumes."""

    study_id: str
    volumes: list[CanonicalVolume] = field(default_factory=list)
    warnings: list[AuditWarning] = field(default_factory=list)

    def by_plane(self, plane: PlaneName) -> list[CanonicalVolume]:
        return [v for v in self.volumes if v.metadata.plane == plane]

    def by_series_id(self, series_id: str) -> list[CanonicalVolume]:
        return [v for v in self.volumes if v.metadata.series_id == str(series_id)]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "num_volumes": len(self.volumes),
            "series": [v.metadata.to_dict() for v in self.volumes],
            "warnings": [w.to_dict() for w in self.warnings]
            + [w.to_dict() for v in self.volumes for w in v.warnings],
        }
