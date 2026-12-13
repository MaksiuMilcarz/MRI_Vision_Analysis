"""Fast radiology windowing, compact PNG Plotly slice plots, markdown image renderer & 3D helpers."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from scipy.ndimage import map_coordinates

from src.core.diagnosis import FindingDiagnosis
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

_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def ensure_static_plotly_js(repo_root: Path) -> str:
    """Ensure local `app/static/plotly.min.js` exists for cached offline localhost loading."""
    target = repo_root / "app" / "static" / "plotly.min.js"
    if not target.is_file():
        src = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        if src.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    return "/app/static/plotly.min.js"


def render_markdown_with_local_images(md_text: str, base_dir: Path, st_module: Any) -> None:
    """Render Markdown containing relative `![caption](path)` links using native `st.image`."""
    pos = 0
    for match in _MD_IMG_RE.finditer(md_text):
        chunk = md_text[pos : match.start()].strip()
        if chunk:
            st_module.markdown(chunk)
        caption = match.group(1).strip()
        rel_path = match.group(2).strip()
        img_path = (base_dir / rel_path).resolve()
        if img_path.is_file():
            st_module.image(str(img_path), caption=caption or None, width="stretch")
        else:
            st_module.warning(f"Image not found: `{rel_path}`")
        pos = match.end()
    tail = md_text[pos:].strip()
    if tail:
        st_module.markdown(tail)


def compute_preset_window(img: np.ndarray, preset: str) -> tuple[float, float]:
    """Compute `(center, width)` in native intensity units using fast stride-subsampled percentiles."""
    p_lo, p_hi = WINDOW_PRESETS.get(preset, (1.0, 99.0))
    flat = img.ravel()
    step = max(1, flat.size // 32768)
    lo, hi = np.percentile(flat[::step], [p_lo, p_hi])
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
    inv_span = np.float32(1.0 / w)
    norm = np.clip((img.astype(np.float32, copy=False) - np.float32(lo)) * inv_span, 0.0, 1.0)
    return 1.0 - norm if invert else norm


def encode_gray_png_data_uri(img_norm_01: np.ndarray) -> str:
    """Encode a `[0, 1]` float image into a fast, compact grayscale base64 JPEG (~25x smaller than Heatmap JSON)."""
    arr_u8 = np.clip(img_norm_01 * 255.0, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode="L").save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def encode_gray_webp_b64(img_u8: np.ndarray, quality: int = 88) -> str:
    """Encode a `uint8` grayscale slice into a fast base64 JPEG frame for 60 FPS canvas streaming."""
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="L").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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


def _circle_xy(cx: float, cy: float, radius_mm: float, n_pts: int = 48) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    return cx + radius_mm * np.cos(angles), cy + radius_mm * np.sin(angles)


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
    spotlight_mm: tuple[float, float, float, str, str] | None = None,
    height: int = 440,
) -> go.Figure:
    """Render a fast, compact PNG-backed physical-mm-scaled 2D MRI slice with clinical overlays."""
    img_raw = vol.volume[slice_idx]
    img_disp = apply_window_level(img_raw, center=center, width=width, invert=invert)
    rows, cols = img_disp.shape
    dy, dx = vol.spacing_mm[1], vol.spacing_mm[2]
    max_x_mm, max_y_mm = float(cols) * dx, float(rows) * dy

    fig = go.Figure()
    # Lightweight invisible bounds trace keeps exact mm axes and Plotly zoom/pan instant
    fig.add_trace(
        go.Scatter(
            x=[0.0, max_x_mm],
            y=[0.0, max_y_mm],
            mode="markers",
            marker={"opacity": 0.0, "size": 1},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_layout_image(
        {
            "source": encode_gray_png_data_uri(img_disp),
            "xref": "x",
            "yref": "y",
            "x": 0.0,
            "y": 0.0,
            "sizex": max_x_mm,
            "sizey": max_y_mm,
            "sizing": "stretch",
            "xanchor": "left",
            "yanchor": "top",
            "layer": "below",
        }
    )

    if spotlight_mm is not None:
        sx_px, sy_px, rad_mm, scolor, slabel = spotlight_mm
        cx_mm, cy_mm = sx_px * dx, sy_px * dy
        gx, gy = _circle_xy(cx_mm, cy_mm, rad_mm)
        ox, oy = _circle_xy(cx_mm, cy_mm, rad_mm * 1.28)
        rgb = tuple(int(scolor.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        fig.add_trace(
            go.Scatter(
                x=gx,
                y=gy,
                mode="lines",
                fill="toself",
                fillcolor=f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.24)",
                line={"color": scolor, "width": 2.4},
                name=slabel,
                hoverinfo="name",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ox,
                y=oy,
                mode="lines",
                line={"color": scolor, "width": 1.3, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[cx_mm],
                y=[cy_mm],
                mode="markers",
                marker={"size": 10, "color": scolor, "symbol": "cross-thin", "line": {"width": 2.2, "color": scolor}},
                showlegend=False,
                hovertemplate=f"<b>{slabel}</b><br>Center: ({cx_mm:.1f}, {cy_mm:.1f}) mm<extra></extra>",
            )
        )

    if scout_line is not None:
        (c1, r1), (c2, r2) = scout_line
        fig.add_trace(
            go.Scatter(
                x=[c1 * dx, c2 * dx],
                y=[r1 * dy, r2 * dy],
                mode="lines",
                line={"color": "#38BDF8", "width": 2.2, "dash": "dash"},
                name="3D Scout Cut",
                hoverinfo="name",
            )
        )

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
        xaxis={"title": "mm", "range": [0.0, max_x_mm], "showgrid": False, "zeroline": False},
        yaxis={
            "title": "mm",
            "range": [max_y_mm, 0.0],
            "scaleanchor": "x",
            "scaleratio": 1,
            "showgrid": False,
            "zeroline": False,
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "x": 0.0, "font": {"size": 10}},
    )
    return fig


def make_zoom_spotlight_figure(
    vol: CanonicalVolume,
    slice_idx: int,
    fx: float,
    fy: float,
    radius_mm: float,
    color: str,
    label: str,
    zoom_span_mult: float = 2.6,
    local_contrast_boost: bool = True,
    height: int = 440,
) -> go.Figure:
    """Render a fast PNG-backed magnified ROI zoom-in spotlight centered on an issue."""
    img_raw = vol.volume[slice_idx]
    h, w = img_raw.shape
    dy, dx = vol.spacing_mm[1], vol.spacing_mm[2]
    half_x = max(int(round((radius_mm * zoom_span_mult) / max(dx, 1e-6))), 24)
    half_y = max(int(round((radius_mm * zoom_span_mult) / max(dy, 1e-6))), 24)

    x0, x1 = max(0, int(round(fx)) - half_x), min(w, int(round(fx)) + half_x)
    y0, y1 = max(0, int(round(fy)) - half_y), min(h, int(round(fy)) + half_y)
    crop = img_raw[y0:y1, x0:x1]

    c, w_val = (
        compute_preset_window(crop, "CSF / Canal Boost")
        if local_contrast_boost
        else compute_preset_window(img_raw, "Auto (P1–P99)")
    )
    disp = apply_window_level(crop, c, w_val)

    x0_mm, x1_mm = float(x0) * dx, float(x1) * dx
    y0_mm, y1_mm = float(y0) * dy, float(y1) * dy
    cx_mm, cy_mm = fx * dx, fy * dy
    gx, gy = _circle_xy(cx_mm, cy_mm, radius_mm)
    rgb = tuple(int(color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[x0_mm, x1_mm],
            y=[y0_mm, y1_mm],
            mode="markers",
            marker={"opacity": 0.0, "size": 1},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_layout_image(
        {
            "source": encode_gray_png_data_uri(disp),
            "xref": "x",
            "yref": "y",
            "x": x0_mm,
            "y": y0_mm,
            "sizex": x1_mm - x0_mm,
            "sizey": y1_mm - y0_mm,
            "sizing": "stretch",
            "xanchor": "left",
            "yanchor": "top",
            "layer": "below",
        }
    )
    fig.add_trace(
        go.Scatter(
            x=gx,
            y=gy,
            mode="lines",
            fill="toself",
            fillcolor=f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.20)",
            line={"color": color, "width": 2.6},
            name=f"{label} ({radius_mm:.0f} mm zone)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[cx_mm],
            y=[cy_mm],
            mode="markers",
            marker={"size": 12, "color": color, "symbol": "cross-thin", "line": {"width": 2.4, "color": color}},
            showlegend=False,
        )
    )
    fig.update_layout(
        **DARK_PLOT_LAYOUT,
        title={"text": f"🔍 Magnified Spotlight — {label}", "font": {"size": 13}},
        height=height,
        margin={"l": 36, "r": 12, "t": 36, "b": 34},
        xaxis={"title": "mm", "range": [x0_mm, x1_mm], "showgrid": False, "zeroline": False},
        yaxis={
            "title": "mm",
            "range": [y1_mm, y0_mm],
            "scaleanchor": "x",
            "scaleratio": 1,
            "showgrid": False,
            "zeroline": False,
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "x": 0.0, "font": {"size": 10}},
    )
    return fig


def make_slice_filmstrip_figure(
    vol: CanonicalVolume,
    center_idx: int,
    center: float,
    width: float,
    invert: bool = False,
    n_frames: int = 5,
    height: int = 235,
) -> go.Figure:
    """Render a horizontal multi-slice cine strip centered on `center_idx`."""
    half = n_frames // 2
    n_slices = vol.shape[0]
    indices = [int(np.clip(center_idx + offset, 0, n_slices - 1)) for offset in range(-half, half + 1)]
    titles = [
        f"★ Sl #{vol.instance_numbers[i]} (Active)" if i == center_idx else f"Sl #{vol.instance_numbers[i]}"
        for i in indices
    ]

    fig = make_subplots(rows=1, cols=len(indices), subplot_titles=titles, horizontal_spacing=0.02)
    for col_i, s_idx in enumerate(indices, start=1):
        img = apply_window_level(vol.volume[s_idx], center, width, invert=invert)
        fig.add_trace(
            go.Heatmap(z=img[::2, ::2], colorscale="Gray", zmin=0.0, zmax=1.0, showscale=False, hoverinfo="skip"),
            row=1,
            col=col_i,
        )
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=1, col=col_i)
        fig.update_yaxes(autorange="reversed", showticklabels=False, showgrid=False, zeroline=False, row=1, col=col_i)

    fig.update_layout(
        **DARK_PLOT_LAYOUT,
        height=height,
        margin={"l": 10, "r": 10, "t": 34, "b": 10},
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
        ds = max(2, max(vol.shape[1], vol.shape[2]) // 84)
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


def find_volume_for_finding(
    study: CanonicalStudy,
    finding: FindingDiagnosis,
    cross: bool = False,
) -> tuple[CanonicalVolume | None, int | None]:
    """Resolve the `CanonicalVolume` and slice index for a finding's native or cross-plane view."""
    sid = finding.cross_series_id if cross else finding.series_id
    sub_idx = finding.cross_substack_idx if cross else finding.substack_idx
    sl_idx = finding.cross_slice_idx if cross else finding.slice_idx
    if sid is None or sl_idx is None:
        return None, None
    matches = study.by_series_id(sid)
    for v in matches:
        if v.metadata.substack_index == sub_idx:
            return v, sl_idx
    return (matches[0], sl_idx) if matches else (None, None)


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
    bundle["eda_dir"] = eda_dir
    bundle["figures_dir"] = eda_dir / "figures"

    cases_path = eda_dir / "case_studies" / "case_studies.json"
    bundle["case_studies"] = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.is_file() else []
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
