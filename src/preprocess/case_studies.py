"""Pre-prepare 10 diverse clinical lumbar MRI case studies with spotlight diagnosis & figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.diagnosis import FindingDiagnosis, build_study_diagnosis
from src.core.dicom_io import load_dicom_study
from src.core.geometry import compute_scout_line
from src.core.schema import CanonicalStudy, CanonicalVolume

SEV_COLORS = {"Severe": "#EF4444", "Moderate": "#F59E0B", "Normal/Mild": "#22C55E"}


def _window_norm(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [1.5, 99.0])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def _select_10_diverse_cases(
    manifest: pd.DataFrame,
    train_df: pd.DataFrame,
    coords_df: pd.DataFrame,
) -> list[dict[str, str]]:
    """Select 10 distinct curated studies spanning all pathologies, laterality, levels & severities."""
    df = manifest.merge(train_df, on="study_id", how="inner")
    coord_counts = coords_df.groupby("study_id").size().rename("_c_cnt")
    df = df.merge(coord_counts, on="study_id", how="left")
    df["_c_cnt"] = df["_c_cnt"].fillna(0)
    # Require solid coordinate coverage so every case study has verified spotlight coordinates
    df = df[df["_c_cnt"] >= 20].copy()

    used: set[str] = set()

    def _pick(
        sub: pd.DataFrame,
        sort_cols: list[str],
        ascending: list[bool],
        fallback: pd.DataFrame | None = None,
    ) -> str:
        for cand_df in (sub, fallback if fallback is not None else df):
            avail = cand_df[~cand_df["study_id"].isin(used)]
            if not avail.empty:
                chosen = str(avail.sort_values(sort_cols, ascending=ascending).iloc[0]["study_id"])
                used.add(chosen)
                return chosen
        raise RuntimeError("Could not select 10 distinct case studies from curated manifest.")

    specs: list[dict[str, str]] = []

    # 1. Healthy Lumbar Spine Baseline (All Normal/Mild, crisp 3-view anatomy)
    s1 = _pick(
        df[(df["n_severe"] == 0) & (df["n_moderate"] == 0) & (df["n_missing_labels"] == 0)],
        ["total_slices", "study_id"],
        [False, True],
    )
    specs.append(
        {
            "case_id": "case_01_healthy_baseline",
            "case_number": "01",
            "title": "Healthy Lumbar Spine — Clean Normal Baseline",
            "category": "Normal/Mild Reference",
            "study_id": s1,
            "clinical_focus": "Reference anatomy showing clear bright white CSF sac and open nerve tunnels across all 5 levels.",
        }
    )

    # 2. Severe Focal Central Spinal Canal Stenosis (L4/L5)
    s2 = _pick(
        df[(df["spinal_canal_stenosis_l4_l5"] == "Severe") & (df["n_severe"] <= 3)],
        ["n_severe", "severity_sum", "study_id"],
        [True, True, True],
        fallback=df[df["spinal_canal_stenosis_l4_l5"] == "Severe"],
    )
    specs.append(
        {
            "case_id": "case_02_focal_severe_canal",
            "case_number": "02",
            "title": "Severe Focal Central Spinal Canal Stenosis (L4/L5)",
            "category": "Severe Focal Canal",
            "study_id": s2,
            "clinical_focus": "Classic hourglass central canal narrowing at L4/L5 pinching the fluid-filled thecal sac.",
        }
    )

    # 3. Severe Multi-Level Degenerative Cascade
    s3 = _pick(
        df[(df["n_severe"] >= 5) & (df["affected_levels"] >= 4)],
        ["n_severe", "severity_sum", "study_id"],
        [False, False, True],
    )
    specs.append(
        {
            "case_id": "case_03_severe_multilevel_cascade",
            "case_number": "03",
            "title": "Severe Multi-Level Degenerative Cascade",
            "category": "Severe Multi-Level",
            "study_id": s3,
            "clinical_focus": "Extensive severe degeneration spanning multiple lumbar levels simultaneously.",
        }
    )

    # 4. Severe Unilateral Left Neural Foraminal Narrowing (L5/S1)
    s4 = _pick(
        df[
            (df["left_neural_foraminal_narrowing_l5_s1"] == "Severe")
            & (df["right_neural_foraminal_narrowing_l5_s1"] != "Severe")
        ],
        ["n_severe", "severity_sum", "study_id"],
        [True, True, True],
        fallback=df[df["left_neural_foraminal_narrowing_l5_s1"] == "Severe"],
    )
    specs.append(
        {
            "case_id": "case_04_severe_left_foraminal",
            "case_number": "04",
            "title": "Severe Left-Sided Neural Foraminal Narrowing (L5/S1)",
            "category": "Severe Left Radicular",
            "study_id": s4,
            "clinical_focus": "Asymmetric left-sided nerve exit compression at L5/S1 (classic left glute/leg sciatica zone).",
        }
    )

    # 5. Severe Unilateral Right Neural Foraminal Narrowing (L5/S1 or L4/L5)
    s5 = _pick(
        df[
            (
                (df["right_neural_foraminal_narrowing_l5_s1"] == "Severe")
                & (df["left_neural_foraminal_narrowing_l5_s1"] != "Severe")
            )
            | (
                (df["right_neural_foraminal_narrowing_l4_l5"] == "Severe")
                & (df["left_neural_foraminal_narrowing_l4_l5"] != "Severe")
            )
        ],
        ["n_severe", "severity_sum", "study_id"],
        [True, True, True],
        fallback=df[df["max_right_neural_foraminal_narrowing"] == 2],
    )
    specs.append(
        {
            "case_id": "case_05_severe_right_foraminal",
            "case_number": "05",
            "title": "Severe Right-Sided Neural Foraminal Narrowing",
            "category": "Severe Right Radicular",
            "study_id": s5,
            "clinical_focus": "Unilateral right exiting nerve root compression contrasting Case 04's left-sided presentation.",
        }
    )

    # 6. Severe Bilateral Subarticular (Lateral Recess) Stenosis (L4/L5)
    s6 = _pick(
        df[
            (df["left_subarticular_stenosis_l4_l5"] == "Severe")
            & (df["right_subarticular_stenosis_l4_l5"] == "Severe")
            & (df["spinal_canal_stenosis_l4_l5"] != "Severe")
        ],
        ["n_severe", "severity_sum", "study_id"],
        [True, True, True],
        fallback=df[
            (df["left_subarticular_stenosis_l4_l5"] == "Severe")
            & (df["right_subarticular_stenosis_l4_l5"] == "Severe")
        ],
    )
    specs.append(
        {
            "case_id": "case_06_severe_bilateral_subarticular",
            "case_number": "06",
            "title": "Severe Bilateral Subarticular (Lateral Recess) Stenosis",
            "category": "Severe Bilateral Recess",
            "study_id": s6,
            "clinical_focus": "Symmetrical pinching of both lateral nerve pockets at L4/L5 visible clearly on Axial T2.",
        }
    )

    # 7. Rare Upper-Lumbar Severe Pathology (L1/L2 or L2/L3)
    upper_cols = [c for c in df.columns if c.endswith(("_l1_l2", "_l2_l3"))]
    has_upper_sev = (df[upper_cols] == "Severe").any(axis=1)
    s7 = _pick(
        df[has_upper_sev],
        ["rare_severe_score", "n_severe", "study_id"],
        [False, True, True],
    )
    specs.append(
        {
            "case_id": "case_07_rare_upper_lumbar_severe",
            "case_number": "07",
            "title": "Rare Upper-Lumbar Severe Compression (L1/L2–L2/L3)",
            "category": "Rare High-Lumbar Severe",
            "study_id": s7,
            "clinical_focus": "Uncommon severe upper lumbar narrowing showing why full-spine evaluation beyond L4–S1 is essential.",
        }
    )

    # 8. Subtle Focal Borderline Moderate (No Severe, 1-2 Moderate)
    s8 = _pick(
        df[(df["n_severe"] == 0) & (df["n_moderate"].between(1, 2))],
        ["n_moderate", "total_slices", "study_id"],
        [True, False, True],
    )
    specs.append(
        {
            "case_id": "case_08_subtle_borderline_moderate",
            "case_number": "08",
            "title": "Subtle Borderline Moderate Narrowing (Gray Zone)",
            "category": "Moderate Borderline",
            "study_id": s8,
            "clinical_focus": "Early-to-intermediate focal narrowing with zero Severe targets — classic difficult diagnostic boundary.",
        }
    )

    # 9. Widespread Multi-Level Moderate Degeneration (No Severe, 4+ Moderate)
    s9 = _pick(
        df[(df["n_severe"] == 0) & (df["n_moderate"] >= 4) & (df["affected_levels"] >= 3)],
        ["n_moderate", "affected_levels", "study_id"],
        [False, False, True],
    )
    specs.append(
        {
            "case_id": "case_09_widespread_moderate",
            "case_number": "09",
            "title": "Widespread Multi-Level Moderate Degeneration",
            "category": "Moderate Multi-Level",
            "study_id": s9,
            "clinical_focus": "Diffuse moderate wear across 3+ lumbar levels without a single severe focal collapse.",
        }
    )

    # 10. Complex Multi-Stack Oblique Axial Geometry + Severe Pathology
    s10 = _pick(
        df[(df["n_severe"] >= 2) & (df["max_substacks"] >= 5) & (df["max_oblique_deg"] >= 20.0)],
        ["max_substacks", "max_oblique_deg", "n_severe", "study_id"],
        [False, False, False, True],
        fallback=df[(df["n_severe"] >= 1) & (df["has_multistack_series"])],
    )
    specs.append(
        {
            "case_id": "case_10_oblique_multistack_severe",
            "case_number": "10",
            "title": "Extreme Multi-Stack Oblique Axial + Severe Pathology",
            "category": "Complex 3D Geometry",
            "study_id": s10,
            "clinical_focus": "5+ independently angled axial slabs with steep lordotic tilt and verified 3D scout-line localization.",
        }
    )

    return specs


def _find_volume(study: CanonicalStudy, series_id: str | None, substack_idx: int) -> CanonicalVolume | None:
    if series_id is None:
        return None
    matches = study.by_series_id(series_id)
    for v in matches:
        if v.metadata.substack_index == substack_idx:
            return v
    return matches[0] if matches else None


def _render_case_spotlight_figure(
    study: CanonicalStudy,
    case_spec: dict[str, str],
    primary_finding: FindingDiagnosis | None,
    out_path: Path,
) -> None:
    """Render a 3-panel clinical spotlight PNG: Full Highlighted Slice | 3x Zoom Lens | Cross-Plane Sync."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.1), facecolor="#0E1117", constrained_layout=True)
    for ax in axes:
        ax.set_facecolor("#0E1117")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    if primary_finding is not None and primary_finding.slice_idx is not None:
        main_vol = _find_volume(study, primary_finding.series_id, primary_finding.substack_idx)
        main_idx = primary_finding.slice_idx
        fx = float(primary_finding.x or 0.0)
        fy = float(primary_finding.y or 0.0)
        color = SEV_COLORS.get(primary_finding.severity, "#38BDF8")
        rad_mm = primary_finding.spotlight_radius_mm
        cross_vol = _find_volume(study, primary_finding.cross_series_id, primary_finding.cross_substack_idx)
        cross_idx = primary_finding.cross_slice_idx
    else:
        # Healthy baseline showcase: center L4/L5 sagittal T2 + closest axial
        sags = [v for v in study.by_plane("sagittal") if v.metadata.sequence != "T1"] or study.by_plane("sagittal")
        axials = study.by_plane("axial")
        main_vol = sags[0] if sags else study.volumes[0]
        main_idx = main_vol.shape[0] // 2
        fx, fy = main_vol.shape[2] * 0.54, main_vol.shape[1] * 0.62
        color = "#22C55E"
        rad_mm = 18.0
        cross_vol = axials[len(axials) // 2] if axials else None
        cross_idx = cross_vol.shape[0] // 2 if cross_vol is not None else None

    assert main_vol is not None
    img = _window_norm(main_vol.volume[main_idx])
    h, w = img.shape
    dy, dx = main_vol.spacing_mm[1], main_vol.spacing_mm[2]
    aspect = dy / max(dx, 1e-6)
    rad_px_x = rad_mm / max(dx, 1e-6)
    rad_px_y = rad_mm / max(dy, 1e-6)

    # Panel 1: Full slice with glowing translucent issue spotlight
    axes[0].imshow(img, cmap="gray", aspect=aspect)
    glow = patches.Ellipse((fx, fy), 2 * rad_px_x, 2 * rad_px_y, facecolor=color, alpha=0.22, edgecolor=color, linewidth=2.2)
    ring = patches.Ellipse((fx, fy), 2.5 * rad_px_x, 2.5 * rad_px_y, facecolor="none", edgecolor=color, linestyle="--", linewidth=1.2, alpha=0.75)
    axes[0].add_patch(glow)
    axes[0].add_patch(ring)
    axes[0].scatter([fx], [fy], color=color, s=36, marker="+", linewidths=1.8)
    label_txt = (
        f"{primary_finding.severity}: {primary_finding.level_label}"
        if primary_finding is not None
        else "Normal/Mild Spine Reference"
    )
    axes[0].set_title(f"Full {main_vol.metadata.plane.title()} View — {label_txt}", color="#F8FAFC", fontsize=11, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Panel 2: 3x Magnified Spotlight Zoom Lens centered on the exact issue
    half_x = max(int(round(rad_px_x * 2.6)), 28)
    half_y = max(int(round(rad_px_y * 2.6)), 28)
    x0, x1 = max(0, int(round(fx)) - half_x), min(w, int(round(fx)) + half_x)
    y0, y1 = max(0, int(round(fy)) - half_y), min(h, int(round(fy)) + half_y)
    crop = img[y0:y1, x0:x1]
    axes[1].imshow(crop, cmap="gray", aspect=aspect, extent=[x0 * dx, x1 * dx, y1 * dy, y0 * dy])
    zoom_patch = patches.Circle((fx * dx, fy * dy), rad_mm, facecolor=color, alpha=0.18, edgecolor=color, linewidth=2.2)
    axes[1].add_patch(zoom_patch)
    axes[1].scatter([fx * dx], [fy * dy], color=color, s=55, marker="+", linewidths=2.0)
    axes[1].set_title(f"Magnified Issue Spotlight (Radius {rad_mm:.0f} mm)", color="#F8FAFC", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Physical X (mm)", color="#94A3B8", fontsize=9)
    axes[1].set_ylabel("Physical Y (mm)", color="#94A3B8", fontsize=9)

    # Panel 3: Physically Synchronized Cross-Plane View + 3D Scout Reference Line
    if cross_vol is not None and cross_idx is not None:
        c_img = _window_norm(cross_vol.volume[cross_idx])
        c_aspect = cross_vol.spacing_mm[1] / max(cross_vol.spacing_mm[2], 1e-6)
        axes[2].imshow(c_img, cmap="gray", aspect=c_aspect)
        if primary_finding is not None and primary_finding.cross_x is not None and primary_finding.cross_y is not None:
            cx, cy = primary_finding.cross_x, primary_finding.cross_y
            c_rx = rad_mm / max(cross_vol.spacing_mm[2], 1e-6)
            c_ry = rad_mm / max(cross_vol.spacing_mm[1], 1e-6)
            axes[2].add_patch(
                patches.Ellipse((cx, cy), 2 * c_rx, 2 * c_ry, facecolor=color, alpha=0.22, edgecolor=color, linewidth=2.2)
            )
            axes[2].scatter([cx], [cy], color=color, s=42, marker="+", linewidths=1.8)
        line = compute_scout_line(cross_vol, cross_idx, main_vol, main_idx)
        if line is not None:
            (lx1, ly1), (lx2, ly2) = line
            axes[2].plot([lx1, lx2], [ly1, ly2], color="#38BDF8", linestyle="--", linewidth=1.6, alpha=0.85)
        dist_note = (
            f" (3D offset {primary_finding.cross_dist_mm:.1f} mm)"
            if primary_finding is not None and primary_finding.cross_dist_mm is not None
            else ""
        )
        axes[2].set_title(
            f"Synced {cross_vol.metadata.plane.title()} Cross-Plane{dist_note}",
            color="#F8FAFC",
            fontsize=11,
            fontweight="bold",
        )
    else:
        axes[2].text(0.5, 0.5, "No Cross-Plane Available", color="#94A3B8", ha="center", va="center")
    axes[2].set_xticks([])
    axes[2].set_yticks([])

    fig.suptitle(
        f"Case {case_spec['case_number']}: {case_spec['title']}  (Study {case_spec['study_id']})",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150, facecolor="#0E1117", bbox_inches="tight")
    plt.close(fig)


def generate_10_case_studies(
    raw_dir: Path = Path("data/raw/rsna_lumbar"),
    curated_dir: Path = Path("data/curated/rsna_lumbar"),
    out_dir: Path = Path("eda/rsna_lumbar/case_studies"),
) -> list[dict[str, Any]]:
    """Preprocess 10 diverse clinical case studies with diagnoses, spotlights & PNG cards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(curated_dir / "curated_manifest.parquet")
    train_df = pd.read_csv(curated_dir / "train.csv")
    series_df = pd.read_csv(curated_dir / "train_series_descriptions.csv")
    coords_df = pd.read_csv(curated_dir / "train_label_coordinates.csv")

    for frame in (manifest, train_df, series_df, coords_df):
        frame["study_id"] = frame["study_id"].astype(str)
    series_df["series_id"] = series_df["series_id"].astype(str)
    coords_df["series_id"] = coords_df["series_id"].astype(str)

    specs = _select_10_diverse_cases(manifest, train_df, coords_df)
    results: list[dict[str, Any]] = []

    for spec in specs:
        stid = spec["study_id"]
        sub_s = series_df[series_df["study_id"] == stid]
        desc_map = dict(zip(sub_s["series_id"], sub_s["series_description"], strict=True))
        study = load_dicom_study(
            raw_dir / "train_images" / stid,
            study_id=stid,
            series_descriptions=desc_map,
            load_pixels=True,
        )
        t_row = train_df[train_df["study_id"] == stid].iloc[0]
        m_row = manifest[manifest["study_id"] == stid].iloc[0]
        c_sub = coords_df[coords_df["study_id"] == stid]

        diag = build_study_diagnosis(stid, t_row, c_sub, study=study)

        # Pick the most illustrative primary finding matching the case's clinical focus
        primary = next((f for f in diag.findings if f.slice_idx is not None), None)
        if spec["case_id"] == "case_04_severe_left_foraminal":
            primary = next(
                (f for f in diag.findings if f.condition_slug == "left_neural_foraminal_narrowing" and f.severity == "Severe" and f.slice_idx is not None),
                primary,
            )
        elif spec["case_id"] == "case_05_severe_right_foraminal":
            primary = next(
                (f for f in diag.findings if f.condition_slug == "right_neural_foraminal_narrowing" and f.severity == "Severe" and f.slice_idx is not None),
                primary,
            )
        elif spec["case_id"] == "case_06_severe_bilateral_subarticular":
            primary = next(
                (f for f in diag.findings if "subarticular" in f.condition_slug and f.severity == "Severe" and f.slice_idx is not None),
                primary,
            )
        elif spec["case_id"] == "case_07_rare_upper_lumbar_severe":
            primary = next(
                (f for f in diag.findings if f.level_slug in ("l1_l2", "l2_l3") and f.severity == "Severe" and f.slice_idx is not None),
                primary,
            )

        fig_path = fig_dir / f"{spec['case_id']}.png"
        _render_case_spotlight_figure(study, spec, primary, fig_path)

        results.append(
            {
                **spec,
                "split": str(m_row["split"]),
                "difficulty_bucket": str(m_row["difficulty_bucket"]),
                "max_substacks": int(m_row["max_substacks"]),
                "max_oblique_deg": round(float(m_row["max_oblique_deg"]), 1),
                "total_slices": int(m_row["total_slices"]),
                "primary_finding_index": diag.findings.index(primary) if primary in diag.findings else 0,
                "spotlight_figure": str(fig_path),
                "diagnosis": diag.to_dict(),
            }
        )

    out_json = out_dir / "case_studies.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    cases = generate_10_case_studies()
    for c in cases:
        d = c["diagnosis"]
        print(
            f"Case {c['case_number']} | {c['study_id']} | {c['category']:<23} | "
            f"Sev:{d['n_severe']:2d} Mod:{d['n_moderate']:2d} | {d['headline']}"
        )
