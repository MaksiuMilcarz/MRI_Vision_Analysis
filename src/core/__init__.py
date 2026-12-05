"""Core PHI-safe clinical DICOM ingestion, 3D geometry, and verification primitives."""

from src.core.dicom_io import (
    inspect_dicom_headers_fast,
    load_dicom_series,
    load_dicom_study,
    read_dicom_slice,
)
from src.core.geometry import (
    as_canonical_ras,
    compute_scout_line,
    find_closest_slice,
    lps_to_ras_point,
    pixel_distance_mm,
    pixel_to_ras,
    ras_to_pixel,
)
from src.core.schema import (
    AuditWarning,
    CanonicalStudy,
    CanonicalVolume,
    SeriesMetadata,
)
from src.core.verify import (
    build_synthetic_phantom_study,
    verify_study,
    verify_volume,
)

__all__ = [
    "AuditWarning",
    "CanonicalStudy",
    "CanonicalVolume",
    "SeriesMetadata",
    "as_canonical_ras",
    "build_synthetic_phantom_study",
    "compute_scout_line",
    "find_closest_slice",
    "inspect_dicom_headers_fast",
    "load_dicom_series",
    "load_dicom_study",
    "lps_to_ras_point",
    "pixel_distance_mm",
    "pixel_to_ras",
    "ras_to_pixel",
    "read_dicom_slice",
    "verify_study",
    "verify_volume",
]
