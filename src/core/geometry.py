"""Exact 3D MRI physical geometry in RAS millimeter coordinates.

Conventions:
- DICOM patient space is LPS (+Left, +Posterior, +Superior) in millimeters.
- Canonical physical space here is RAS (+Right, +Anterior, +Superior) in millimeters.
- Volume array index order is `(s, r, c)` = `(slice, row, col)`.
- A `4x4` `affine_ras` maps `[s, r, c, 1]^T` -> `[R, A, S, 1]^T` in mm.
"""

from __future__ import annotations

import numpy as np

from src.core.schema import CanonicalVolume, PlaneName

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])
LPS_TO_RAS_4X4 = np.diag([-1.0, -1.0, 1.0, 1.0])


def lps_to_ras_point(point_lps: np.ndarray) -> np.ndarray:
    """Convert 3D point(s) from DICOM LPS to canonical RAS coordinates (mm)."""
    pts = np.asarray(point_lps, dtype=np.float64)
    return pts @ LPS_TO_RAS.T


def classify_orientation(iop: np.ndarray) -> tuple[PlaneName, bool, float]:
    """Classify anatomical acquisition plane and obliquity from ImageOrientationPatient.

    Args:
        iop: 6-element array `[Rx, Ry, Rz, Cx, Cy, Cz]` in LPS coordinates.

    Returns:
        `(plane, is_oblique, angle_from_cardinal_deg)`.
    """
    row_dir = np.asarray(iop[:3], dtype=np.float64)
    col_dir = np.asarray(iop[3:6], dtype=np.float64)
    r_norm = np.linalg.norm(row_dir)
    c_norm = np.linalg.norm(col_dir)
    if r_norm < 1e-6 or c_norm < 1e-6:
        return "unknown", False, 0.0

    normal = np.cross(row_dir / r_norm, col_dir / c_norm)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-6:
        return "unknown", False, 0.0
    normal /= n_norm

    abs_n = np.abs(normal)
    dominant = int(np.argmax(abs_n))
    cos_angle = float(np.clip(abs_n[dominant], 0.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_angle)))

    # Standard anatomical plane defined by slice normal axis in LPS:
    # X (L/R) -> sagittal, Y (A/P) -> coronal, Z (I/S) -> axial
    plane_map: dict[int, PlaneName] = {0: "sagittal", 1: "coronal", 2: "axial"}
    plane = plane_map[dominant]
    is_oblique = angle_deg > 5.0
    if angle_deg > 45.0:
        return "oblique", True, angle_deg
    return plane, is_oblique, angle_deg


def build_affine_ras(
    first_ipp_lps: np.ndarray,
    iop_lps: np.ndarray,
    pixel_spacing_mm: tuple[float, float],
    slice_step_lps: np.ndarray,
) -> np.ndarray:
    """Build exact 4x4 affine mapping `(slice, row, col, 1)` -> `(R, A, S, 1)` in mm."""
    row_cos = np.asarray(iop_lps[:3], dtype=np.float64)
    col_cos = np.asarray(iop_lps[3:6], dtype=np.float64)
    row_cos = row_cos / max(float(np.linalg.norm(row_cos)), 1e-12)
    col_cos = col_cos / max(float(np.linalg.norm(col_cos)), 1e-12)

    delta_r, delta_c = float(pixel_spacing_mm[0]), float(pixel_spacing_mm[1])

    # Axis 0: slice step, Axis 1: row (down image along col_cos), Axis 2: col (across along row_cos)
    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = np.asarray(slice_step_lps, dtype=np.float64)
    affine_lps[:3, 1] = delta_r * col_cos
    affine_lps[:3, 2] = delta_c * row_cos
    affine_lps[:3, 3] = np.asarray(first_ipp_lps, dtype=np.float64)
    return LPS_TO_RAS_4X4 @ affine_lps


def pixel_to_ras(affine_ras: np.ndarray, s: float, r: float, c: float) -> np.ndarray:
    """Map continuous voxel index `(s, r, c)` to physical RAS coordinates `(R, A, S)` in mm."""
    vec = np.array([float(s), float(r), float(c), 1.0], dtype=np.float64)
    return (affine_ras @ vec)[:3]


def ras_to_pixel(affine_ras: np.ndarray, point_ras: np.ndarray) -> np.ndarray:
    """Map physical RAS coordinates `(R, A, S)` in mm to continuous voxel index `(s, r, c)`."""
    inv = np.linalg.inv(affine_ras)
    vec = np.array([float(point_ras[0]), float(point_ras[1]), float(point_ras[2]), 1.0])
    return (inv @ vec)[:3]


def as_canonical_ras(
    volume: np.ndarray,
    affine_ras: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reorient a 3D array so axes are ordered (R+, A+, S+) while preserving exact world mm coords.

    Every voxel's physical RAS coordinate under the returned affine matches its original
    RAS coordinate within floating-point precision (< 1e-6 mm).
    """
    linear = affine_ras[:3, :3]
    norms = np.linalg.norm(linear, axis=0)
    unit_cols = linear / np.maximum(norms, 1e-12)

    # Greedy assignment of each array axis to its dominant RAS world axis (0=R, 1=A, 2=S)
    abs_mat = np.abs(unit_cols)
    perm = [-1, -1, -1]  # perm[world_axis] = source_array_axis
    used_src: set[int] = set()
    used_world: set[int] = set()
    for _ in range(3):
        best_val = -1.0
        best_pair = (0, 0)
        for world_ax in range(3):
            if world_ax in used_world:
                continue
            for src_ax in range(3):
                if src_ax in used_src:
                    continue
                if abs_mat[world_ax, src_ax] > best_val:
                    best_val = float(abs_mat[world_ax, src_ax])
                    best_pair = (world_ax, src_ax)
        w_ax, s_ax = best_pair
        perm[w_ax] = s_ax
        used_world.add(w_ax)
        used_src.add(s_ax)

    out_vol = np.transpose(volume, perm)
    out_affine = affine_ras.copy()
    out_affine[:, :3] = affine_ras[:, perm]

    # Ensure positive direction along each canonical axis (+R, +A, +S)
    for ax in range(3):
        if out_affine[ax, ax] < 0:
            n = out_vol.shape[ax]
            out_vol = np.flip(out_vol, axis=ax)
            # Flipping index i -> (n - 1 - i) shifts origin by +(n - 1) * col and negates col
            out_affine[:3, 3] = out_affine[:3, 3] + (n - 1) * out_affine[:3, ax]
            out_affine[:3, ax] = -out_affine[:3, ax]

    return np.ascontiguousarray(out_vol), out_affine


def pixel_distance_mm(
    p1_rc: tuple[float, float],
    p2_rc: tuple[float, float],
    pixel_spacing_mm: tuple[float, float],
) -> float:
    """Exact physical Euclidean distance in mm between two `(row, col)` points on a slice."""
    dr = (float(p2_rc[0]) - float(p1_rc[0])) * float(pixel_spacing_mm[0])
    dc = (float(p2_rc[1]) - float(p1_rc[1])) * float(pixel_spacing_mm[1])
    return float(np.hypot(dr, dc))


def slice_plane_ras(vol: CanonicalVolume, slice_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(origin_ras, unit_normal_ras)` of slice `slice_idx` in RAS mm."""
    origin = pixel_to_ras(vol.affine_ras, slice_idx, 0.0, 0.0)
    row_vec = vol.affine_ras[:3, 1]
    col_vec = vol.affine_ras[:3, 2]
    normal = np.cross(col_vec, row_vec)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return origin, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return origin, normal / norm


def compute_scout_line(
    target_vol: CanonicalVolume,
    target_slice_idx: int,
    ref_vol: CanonicalVolume,
    ref_slice_idx: int,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Intersect `ref_vol[ref_slice_idx]` plane onto `target_vol[target_slice_idx]` 2D pixel grid.

    Returns two `(col, row)` endpoints clipped to `[0, cols-1] x [0, rows-1]` suitable for
    overlaying an exact clinical scout reference line (e.g., oblique axial cut on sagittal).
    """
    _, rows, cols = target_vol.shape
    ref_origin, ref_normal = slice_plane_ras(ref_vol, ref_slice_idx)

    # Signed distance of a point (r, c) on target slice from ref plane:
    # f(r, c) = dot(P0 + r*v_r + c*v_c - ref_origin, ref_normal) = a*r + b*c + d = 0
    p0 = pixel_to_ras(target_vol.affine_ras, target_slice_idx, 0.0, 0.0)
    v_r = target_vol.affine_ras[:3, 1]
    v_c = target_vol.affine_ras[:3, 2]

    a = float(np.dot(v_r, ref_normal))
    b = float(np.dot(v_c, ref_normal))
    d = float(np.dot(p0 - ref_origin, ref_normal))

    if np.hypot(a, b) < 1e-6:
        return None  # Nearly parallel planes

    pts: list[tuple[float, float]] = []
    max_r, max_c = float(rows - 1), float(cols - 1)

    # Intersect line a*r + b*c + d = 0 with all 4 image boundaries
    if abs(a) > 1e-8:
        for c_edge in (0.0, max_c):
            r_val = -(b * c_edge + d) / a
            if -1e-4 <= r_val <= max_r + 1e-4:
                pts.append((c_edge, float(np.clip(r_val, 0.0, max_r))))
    if abs(b) > 1e-8:
        for r_edge in (0.0, max_r):
            c_val = -(a * r_edge + d) / b
            if -1e-4 <= c_val <= max_c + 1e-4:
                pts.append((float(np.clip(c_val, 0.0, max_c)), r_edge))

    # Deduplicate corner hits
    unique: list[tuple[float, float]] = []
    for p in pts:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 1e-2 for q in unique):
            unique.append(p)

    if len(unique) < 2:
        return None
    unique.sort(key=lambda pt: (pt[0], pt[1]))
    return unique[0], unique[-1]


def find_closest_slice(
    point_ras: np.ndarray,
    candidate_volumes: list[CanonicalVolume],
) -> tuple[int, int, float] | None:
    """Find the physically closest `(volume_idx, slice_idx, dist_mm)` to a 3D RAS point.

    Works seamlessly across multi-stack oblique axial lumbar series by evaluating exact
    3D point-to-slice-plane distance (preferring slices whose in-plane FOV contains the point).
    """
    best: tuple[float, int, int, float] | None = None
    for vol_idx, vol in enumerate(candidate_volumes):
        n_slices, rows, cols = vol.shape
        if n_slices == 0:
            continue
        try:
            src_idx = ras_to_pixel(vol.affine_ras, point_ras)
        except np.linalg.LinAlgError:
            continue

        s_clamped = int(np.clip(round(float(src_idx[0])), 0, n_slices - 1))
        origin, normal = slice_plane_ras(vol, s_clamped)
        plane_dist = abs(float(np.dot(point_ras - origin, normal)))

        # Penalize if point projects far outside the in-plane slice FOV
        r_out = max(0.0, -float(src_idx[1]), float(src_idx[1]) - (rows - 1)) * vol.spacing_mm[1]
        c_out = max(0.0, -float(src_idx[2]), float(src_idx[2]) - (cols - 1)) * vol.spacing_mm[2]
        score = plane_dist + 0.5 * float(np.hypot(r_out, c_out))

        if best is None or score < best[0]:
            best = (score, vol_idx, s_clamped, plane_dist)

    if best is None:
        return None
    return best[1], best[2], best[3]


def slice_corner_grid_ras(
    vol: CanonicalVolume,
    slice_idx: int,
    downsample: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(X_ras, Y_ras, Z_ras, img_2d)` grids for Plotly 3D surface rendering in mm."""
    img = vol.volume[slice_idx][::downsample, ::downsample]
    h, w = img.shape
    rows = np.arange(h, dtype=np.float64) * downsample
    cols = np.arange(w, dtype=np.float64) * downsample
    rr, cc = np.meshgrid(rows, cols, indexing="ij")

    p0 = pixel_to_ras(vol.affine_ras, slice_idx, 0.0, 0.0)
    v_r = vol.affine_ras[:3, 1]
    v_c = vol.affine_ras[:3, 2]

    x = p0[0] + rr * v_r[0] + cc * v_c[0]
    y = p0[1] + rr * v_r[1] + cc * v_c[1]
    z = p0[2] + rr * v_r[2] + cc * v_c[2]
    return x, y, z, img
