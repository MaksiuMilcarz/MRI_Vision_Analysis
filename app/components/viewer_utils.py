"""Radiology windowing, mm-scaled Plotly slice plots, 3D planes, and line intensity profiling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import map_coordinates

from src.core.dicom_io import load_dicom_study
from src.core.geometry import pixel_distance_mm, pixel_to_ras, slice_corner_grid_ras
from src.core.schema import CanonicalStudy, CanonicalVolume

WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "Auto (P1–P99)": (1.0, 99.0),
    "CSF / Canal Boost": (15.0, 96.0),
    "Disc Hydration": (5.0, 88.0),
    "Bone / Endplate": (2.0, 75.0),
    "High Contrast": (20.0, 92.0),
    "Full Dynamic Range": (0.0, 100.0),
}

SEVERITY_COLORS: dict[str, str] = {
    "Normal/Mild": "#22C55E",
    "Moderate": "#F59E0B",
    "Severe": "#EF4444",
}

DARK_PLOT_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "#0E1117",
    "plot_bgcolor": "#0E1117",
    "font": {"color": "#E2E8F0"},
}


def compute_preset_window(img: np.ndarray, preset: str) -> tuple[float, float]:
    """Compute `(center, width)` in native intensity units for a named radiology preset."""
    p_lo, p_hi = WINDOW_PRESETS.get(preset, (1.0, 99.0))
    lo, hi = np.percentile(img, [p_lo, p_hi])
    width = max(float(hi - lo), 1e-3)
    center = float((lo + hi) / 2.0)
    return center, width


def apply_window_level(
    img: np.ndarray,
    center: float,
    width: float,
    invert: bool = False,
) -> np.ndarray:
    """Apply clinical Window/Level transform producing `[0, 1]` float32 image."""
    w = max(float(width), 1e-3)
    lo = float(center) - w / 2.0
    hi = float(center) + w / 2.0
    norm = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return 1.0 - norm if invert else norm


def sample_line_profile(
    img: np.ndarray,
    p1_rc: tuple[float, float],
    p2_rc: tuple[float, float],
    pixel_spacing_mm: tuple[float, float],
    num_samples: int = 120,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample signal intensity along the segment `p1_rc -> p2_rc` in real physical mm."""
    r_vals = np.linspace(p1_rc[0], p2_rc[0], num_samples)
    c_vals = np.linspace(p1_rc[1], p2_rc[1], num_samples)
    intensities = map_coordinates(img.astype(np.float64), [r_vals, c_vals], order=1, mode="nearest")
    total_mm = pixel_distance_mm(p1_rc, p2_rc, pixel_spacing_mm)
    dist_axis = np.linspace(0.0, total_mm, num_samples)
    return dist_axis, intensities, total_mm


def make_mri_slice_figure(
    vol: CanonicalVolume,
    slice_idx: int,
    center: float,
    width: float,
    invert: bool = False,
    title: str = "",
    scout_line: tuple[tuple[float, float], tuple[float, float]] | None = None,
    annotations_df: pd.DataFrame | None = None,
    crosshair_rc: tuple[float, float] | None = None,
    ruler_pts_rc: tuple[tuple[float, float], tuple[float, float]] | None = None,
    height: int = 440,
) -> go.Figure:
    """Render an interactive physical-mm-scaled 2D MRI slice with clinical overlays."""
    img_raw = vol.volume[slice_idx]
    img_disp = apply_window_level(img_raw, center=center, width=width, invert=invert)
    rows, cols = img_disp.shape
    dy, dx = vol.spacing_mm[1], vol.spacing_mm[2]

    x_mm = np.arange(cols, dtype=np.float64) * dx
    y_mm = np.arange(rows, dtype=np.float64) * dy

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=img_disp,
            x=x_mm,
            y=y_mm,
            colorscale="Gray",
            zmin=0.0,
            zmax=1.0,
            showscale=False,
            hovertemplate="X: %{x:.1f} mm<br>Y: %{y:.1f} mm<br>Norm: %{z:.2f}<extra></extra>",
        )
    )

    # 3D Scout Reference Line (shows exact oblique intersection of Axial slice)
    if scout_line is not None:
        (c1, r1), (c2, r2) = scout_line
        fig.add_trace(
            go.Scatter(
                x=[c1 * dx, c2 * dx],
                y=[r1 * dy, r2 * dy],
                mode="lines",
                line={"color": "#38BDF8", "width": 2.2, "dash": "dash"},
                name="Axial Scout Cut",
                hoverinfo="name",
            )
        )

    # Physical 2-Point Ruler Overlay
    if ruler_pts_rc is not None:
        (r1, c1), (r2, c2) = ruler_pts_rc
        dist_mm = pixel_distance_mm((r1, c1), (r2, c2), (dy, dx))
        fig.add_trace(
            go.Scatter(
                x=[c1 * dx, c2 * dx],
                y=[r1 * dy, r2 * dy],
                mode="lines+markers+text",
                line={"color": "#FACC15", "width": 2.5},
                marker={"size": 8, "color": "#FACC15", "symbol": "circle-open-dot"},
                text=["A", f"B ({dist_mm:.1f} mm)"],
                textposition="top center",
                textfont={"color": "#FEF08A", "size": 12},
                name=f"Ruler: {dist_mm:.1f} mm",
            )
        )

    # Synchronized Physical Crosshair
    if crosshair_rc is not None:
        cr, cc = crosshair_rc
        fig.add_trace(
            go.Scatter(
                x=[cc * dx],
                y=[cr * dy],
                mode="markers",
                marker={"size": 14, "color": "#A855F7", "symbol": "cross-thin", "line": {"width": 2.5, "color": "#A855F7"}},
                name="3D Crosshair",
            )
        )

    # Radiologist Ground-Truth Pinpoints (when Blind Review Mode is OFF)
    if annotations_df is not None and not annotations_df.empty:
        for sev, color in SEVERITY_COLORS.items():
            sub = annotations_df[annotations_df["severity"] == sev]
            if sub.empty:
                continue
            hover_txt = [
                f"<b>{r.condition}</b><br>Level: {r.level}<br>Severity: {r.severity}<br>"
                f"Slice Inst: {r.instance_number} (px {r.x:.1f}, {r.y:.1f})"
                for r in sub.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scatter(
                    x=sub["x"].to_numpy() * dx,
                    y=sub["y"].to_numpy() * dy,
                    mode="markers+text",
                    marker={
                        "size": 12,
                        "color": "rgba(0,0,0,0)",
                        "line": {"color": color, "width": 2.6},
                        "symbol": "circle",
                    },
                    text=sub["level"].tolist(),
                    textposition="top right",
                    textfont={"color": color, "size": 10},
                    hovertext=hover_txt,
                    hoverinfo="text",
                    name=sev,
                )
            )

    fig.update_layout(
        **DARK_PLOT_LAYOUT,
        title={"text": title, "font": {"size": 13}},
        height=height,
        margin={"l": 36, "r": 12, "t": 36, "b": 34},
        xaxis={"title": "mm", "showgrid": False, "zeroline": False},
        yaxis={
            "title": "mm",
            "autorange": "reversed",
            "scaleanchor": "x",
            "scaleratio": 1,
            "showgrid": False,
            "zeroline": False,
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "x": 0.0, "font": {"size": 10}},
    )
    return fig


def make_3d_intersecting_planes_figure(
    sag_vol: CanonicalVolume | None,
    sag_idx: int,
    ax_vol: CanonicalVolume | None,
    ax_idx: int,
    finding_points_ras: list[tuple[np.ndarray, str, str]] | None = None,
) -> go.Figure:
    """Render live intersecting Sagittal + (oblique) Axial planes in true RAS mm 3D space."""
    fig = go.Figure()

    for vol, idx, name, opacity in [
        (sag_vol, sag_idx, "Sagittal Plane", 0.92),
        (ax_vol, ax_idx, "Axial Plane", 0.88),
    ]:
        if vol is None or vol.shape[0] == 0:
            continue
        ds = max(2, max(vol.shape[1], vol.shape[2]) // 96)
        x, y, z, img = slice_corner_grid_ras(vol, idx, downsample=ds)
        c, w = compute_preset_window(img, "Auto (P1–P99)")
        norm = apply_window_level(img, c, w)
        fig.add_trace(
            go.Surface(
                x=x,
                y=y,
                z=z,
                surfacecolor=norm,
                colorscale="Gray",
                cmin=0.0,
                cmax=1.0,
                showscale=False,
                opacity=opacity,
                name=name,
                hovertemplate=f"{name}<br>R: %{{x:.1f}} mm<br>A: %{{y:.1f}} mm<br>S: %{{z:.1f}} mm<extra></extra>",
            )
        )

    if finding_points_ras:
        xs = [float(p[0][0]) for p in finding_points_ras]
        ys = [float(p[0][1]) for p in finding_points_ras]
        zs = [float(p[0][2]) for p in finding_points_ras]
        labels = [p[1] for p in finding_points_ras]
        colors = [SEVERITY_COLORS.get(p[2], "#38BDF8") for p in finding_points_ras]
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers+text",
                marker={"size": 6, "color": colors, "line": {"color": "#FFFFFF", "width": 1}},
                text=labels,
                textfont={"size": 9, "color": "#F8FAFC"},
                name="Pathology Landmarks (RAS mm)",
            )
        )

    fig.update_layout(
        **DARK_PLOT_LAYOUT,
        height=520,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        title={"text": "3D Physical Space (RAS mm) — True Intersecting Slice Geometry", "font": {"size": 14}},
        scene={
            "xaxis": {"title": "Right (+R mm)", "backgroundcolor": "#0F172A", "gridcolor": "#334155"},
            "yaxis": {"title": "Anterior (+A mm)", "backgroundcolor": "#0F172A", "gridcolor": "#334155"},
            "zaxis": {"title": "Superior (+S mm)", "backgroundcolor": "#0F172A", "gridcolor": "#334155"},
            "aspectmode": "data",
        },
    )
    return fig


def load_eda_artifacts(
    eda_dir: Path = Path("eda/rsna_lumbar"),
    curated_dir: Path = Path("data/curated/rsna_lumbar"),
) -> dict[str, Any]:
    """Load persisted Original + Curated EDA tables and JSON summaries."""
    bundle: dict[str, Any] = {"ready": False}
    req = [
        eda_dir / "original_stats.json",
        eda_dir / "summary.json",
        eda_dir / "original_study_features.parquet",
        eda_dir / "original_dicom_audit.parquet",
        eda_dir / "target_stats_original.parquet",
        eda_dir / "target_stats_curated.parquet",
        curated_dir / "curation_summary.json",
    ]
    if not all(p.is_file() for p in req):
        return bundle

    bundle["ready"] = True
    bundle["original_stats"] = json.loads((eda_dir / "original_stats.json").read_text(encoding="utf-8"))
    bundle["summary"] = json.loads((eda_dir / "summary.json").read_text(encoding="utf-8"))
    bundle["curation_summary"] = json.loads((curated_dir / "curation_summary.json").read_text(encoding="utf-8"))
    bundle["study_ledger"] = pd.read_parquet(eda_dir / "original_study_features.parquet")
    bundle["dicom_audit"] = pd.read_parquet(eda_dir / "original_dicom_audit.parquet")
    bundle["target_orig"] = pd.read_parquet(eda_dir / "target_stats_original.parquet")
    bundle["target_cur"] = pd.read_parquet(eda_dir / "target_stats_curated.parquet")

    pix_path = eda_dir / "original_pixel_sample.parquet"
    bundle["pixel_sample"] = pd.read_parquet(pix_path) if pix_path.is_file() else pd.DataFrame()

    coords_path = eda_dir / "coords_enriched.parquet"
    bundle["coords_enriched"] = pd.read_parquet(coords_path) if coords_path.is_file() else pd.DataFrame()

    report_path = eda_dir / "report.md"
    bundle["report_md"] = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
    bundle["figures_dir"] = eda_dir / "figures"
    return bundle


def load_study_with_metadata(
    study_dir: Path,
    study_id: str,
    series_descriptions: dict[str, str] | None = None,
) -> CanonicalStudy:
    """Thin wrapper around core DICOM study loader for dashboard caching."""
    return load_dicom_study(
        study_dir=study_dir,
        study_id=study_id,
        series_descriptions=series_descriptions,
        load_pixels=True,
    )


def map_annotations_to_ras(
    study: CanonicalStudy,
    annotations_df: pd.DataFrame,
) -> list[tuple[np.ndarray, str, str]]:
    """Project 2D slice coordinate annotations into exact 3D RAS mm points."""
    points: list[tuple[np.ndarray, str, str]] = []
    if annotations_df.empty:
        return points
    for row in annotations_df.itertuples(index=False):
        sid = str(row.series_id)
        inst = int(row.instance_number)
        for vol in study.by_series_id(sid):
            s_idx = vol.slice_index_for_instance(inst)
            if s_idx is not None:
                p_ras = pixel_to_ras(vol.affine_ras, float(s_idx), float(row.y), float(row.x))
                short = f"{row.level} ({str(row.severity)[:3]})"
                points.append((p_ras, short, str(row.severity)))
                break
    return points
