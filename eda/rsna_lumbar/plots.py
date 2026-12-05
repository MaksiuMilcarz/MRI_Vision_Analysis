"""Publication-grade static EDA figures for RSNA 2024 Lumbar Spine MRI (Original vs Curated)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.core.dicom_io import load_dicom_study
from src.core.geometry import compute_scout_line
from src.preprocess.curate import CONDITIONS, LEVELS, SEVERITY_MAP

COND_SHORT: dict[str, str] = {
    "spinal_canal_stenosis": "Spinal Canal",
    "left_neural_foraminal_narrowing": "L Neural Foraminal",
    "right_neural_foraminal_narrowing": "R Neural Foraminal",
    "left_subarticular_stenosis": "L Subarticular",
    "right_subarticular_stenosis": "R Subarticular",
}

LEVEL_SHORT: dict[str, str] = {
    "l1_l2": "L1/L2",
    "l2_l3": "L2/L3",
    "l3_l4": "L3/L4",
    "l4_l5": "L4/L5",
    "l5_s1": "L5/S1",
}

PALETTE_DARK = {
    "bg": "#0F172A",
    "panel": "#1E293B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "normal": "#22C55E",
    "moderate": "#F59E0B",
    "severe": "#EF4444",
    "accent": "#38BDF8",
    "purple": "#A855F7",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 160,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def plot_pathology_heatmaps(
    target_stats_orig: pd.DataFrame,
    target_stats_cur: pd.DataFrame | None,
    out_path: Path,
) -> Path:
    """Plot 25-target Severe %, Moderate %, and Imbalance Ratio heatmaps (Original vs Curated)."""
    _apply_style()
    ncols = 3 if target_stats_cur is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 4.8), constrained_layout=True)

    def _pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
        p = df.pivot(index="condition", columns="level", values=col)
        p = p.reindex(index=list(CONDITIONS), columns=list(LEVELS))
        p.index = [COND_SHORT[c] for c in p.index]
        p.columns = [LEVEL_SHORT[lvl] for lvl in p.columns]
        return p

    sns.heatmap(
        _pivot(target_stats_orig, "pct_severe"),
        annot=True,
        fmt=".1f",
        cmap="Reds",
        ax=axes[0],
        cbar_kws={"label": "% Severe"},
    )
    axes[0].set_title("Original Dataset: % Severe")

    sns.heatmap(
        _pivot(target_stats_orig, "pct_moderate"),
        annot=True,
        fmt=".1f",
        cmap="YlOrBr",
        ax=axes[1],
        cbar_kws={"label": "% Moderate"},
    )
    axes[1].set_title("Original Dataset: % Moderate")

    if target_stats_cur is not None:
        sns.heatmap(
            _pivot(target_stats_cur, "pct_severe"),
            annot=True,
            fmt=".1f",
            cmap="Reds",
            ax=axes[2],
            cbar_kws={"label": "% Severe"},
        )
        axes[2].set_title("Curated Dataset: % Severe (Balanced Boost)")

    fig.suptitle("RSNA Lumbar Spine — 25-Target Severity Distribution Across Levels", fontsize=14, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cooccurrence_and_laterality(
    train_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot Condition co-occurrence correlation + Left-vs-Right bilateral symmetry by level."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Left panel: Condition-level max-severity Spearman correlation across patients
    cond_df = pd.DataFrame(index=train_df.index)
    for c in CONDITIONS:
        cols = [f"{c}_{lvl}" for lvl in LEVELS if f"{c}_{lvl}" in train_df.columns]
        cond_df[COND_SHORT[c]] = (
            train_df[cols].replace(SEVERITY_MAP).apply(pd.to_numeric, errors="coerce").max(axis=1)
        )
    corr = cond_df.corr(method="spearman")
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        ax=axes[0],
        square=True,
    )
    axes[0].set_title("Patient-Level Pathology Co-Occurrence (Spearman ρ)")

    # Right panel: Left vs Right bilateral agreement vs unilateral pathology per disc level
    rows: list[dict[str, Any]] = []
    for pair_name, left_c, right_c in [
        ("Foraminal", "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing"),
        ("Subarticular", "left_subarticular_stenosis", "right_subarticular_stenosis"),
    ]:
        for lvl in LEVELS:
            lv = train_df[f"{left_c}_{lvl}"].map(SEVERITY_MAP)
            rv = train_df[f"{right_c}_{lvl}"].map(SEVERITY_MAP)
            both = pd.DataFrame({"L": lv, "R": rv}).dropna()
            pos = both[(both["L"] >= 1) | (both["R"] >= 1)]
            if len(pos) == 0:
                continue
            bilateral = 100.0 * float(((pos["L"] >= 1) & (pos["R"] >= 1)).mean())
            unilateral = 100.0 - bilateral
            rows.append(
                {
                    "Level": f"{LEVEL_SHORT[lvl]}\n({pair_name[:5]})",
                    "Bilateral (>=Mod)": bilateral,
                    "Unilateral Only": unilateral,
                }
            )
    lat_df = pd.DataFrame(rows).set_index("Level")
    lat_df.plot(kind="bar", stacked=True, color=["#6366F1", "#F59E0B"], ax=axes[1], width=0.72)
    axes[1].set_ylabel("% of Pathology-Positive Discs")
    axes[1].set_title("Laterality: Bilateral vs. Unilateral Pathology (>= Moderate)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(loc="lower right")
    axes[1].set_ylim(0, 105)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dicom_geometry_forensics(
    dicom_audit_df: pd.DataFrame,
    pixel_stats_df: pd.DataFrame | None,
    out_path: Path,
) -> Path:
    """Plot spacing/anisotropy, oblique multi-stack prevalence, slice counts, and SNR/dynamic range."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    df = dicom_audit_df.copy()
    df["inplane_mm"] = df["pixel_spacing_mm"].apply(
        lambda x: float(x[0]) if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 1 else np.nan
    )

    # 1. In-plane vs Slice Spacing (Anisotropy)
    sample = df.dropna(subset=["inplane_mm", "slice_spacing_mm"])
    sample = sample[(sample["inplane_mm"] < 3.0) & (sample["slice_spacing_mm"] < 15.0)]
    if len(sample) > 4000:
        sample = sample.sample(4000, random_state=42)
    sns.scatterplot(
        data=sample,
        x="inplane_mm",
        y="slice_spacing_mm",
        hue="plane",
        alpha=0.55,
        s=22,
        ax=axes[0, 0],
    )
    axes[0, 0].set_xlabel("In-Plane Pixel Spacing (mm)")
    axes[0, 0].set_ylabel("Slice-to-Slice Spacing (mm)")
    axes[0, 0].set_title("3D Voxel Anisotropy Across All Original DICOM Series")

    # 2. Multi-stack oblique axial breakdown
    series_level = df.groupby(["study_id", "series_id"], as_index=False).agg(
        plane=("plane", lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown"),
        num_substacks=("num_substacks", "max"),
        max_oblique_deg=("oblique_angle_deg", "max"),
        total_slices=("num_slices", "sum"),
    )
    ax_series = series_level[series_level["plane"] == "axial"]
    if not ax_series.empty:
        stack_counts = ax_series["num_substacks"].clip(upper=6).value_counts().sort_index()
        labels = [f"{k} stack" if k == 1 else (f"{k}+ stacks" if k == 6 else f"{k} stacks") for k in stack_counts.index]
        colors = ["#22C55E" if k == 1 else "#F59E0B" if k <= 3 else "#EF4444" for k in stack_counts.index]
        axes[0, 1].bar(labels, stack_counts.values, color=colors)
        for i, val in enumerate(stack_counts.values):
            axes[0, 1].text(i, val, f"{val}\n({100*val/len(ax_series):.1f}%)", ha="center", va="bottom", fontsize=8)
    axes[0, 1].set_title("Axial T2 Multi-Stack Oblique Slab Prevalence")
    axes[0, 1].set_ylabel("Number of Axial Series")

    # 3. Slice count distribution by plane (spot scouts / degenerate series)
    clip_slices = series_level.copy()
    clip_slices["total_slices_clipped"] = clip_slices["total_slices"].clip(upper=100)
    sns.histplot(
        data=clip_slices[clip_slices["plane"].isin(["sagittal", "axial", "coronal"])],
        x="total_slices_clipped",
        hue="plane",
        bins=35,
        element="step",
        ax=axes[1, 0],
    )
    axes[1, 0].axvline(5, color="#EF4444", linestyle="--", linewidth=1.6)
    axes[1, 0].text(6.5, axes[1, 0].get_ylim()[1] * 0.88, "Min slice gate (5)", color="#EF4444", fontsize=8.5, fontweight="bold")
    axes[1, 0].set_xlabel("Slices per Series (clipped at 100)")
    axes[1, 0].set_title("Series Slice-Count Distribution & Scout Gate")

    # 4. Cross-scanner intensity dynamic range & SNR from pixel forensics sample
    if pixel_stats_df is not None and not pixel_stats_df.empty:
        p99_clean = pixel_stats_df.dropna(subset=["intensity_p99", "snr_estimate"])
        p99_clean = p99_clean[(p99_clean["intensity_p99"] > 0) & (p99_clean["snr_estimate"] < 150)]
        sns.scatterplot(
            data=p99_clean,
            x="intensity_p99",
            y="snr_estimate",
            hue="plane",
            alpha=0.75,
            s=36,
            ax=axes[1, 1],
        )
        axes[1, 1].set_xscale("log")
        axes[1, 1].set_xlabel("99th Percentile Intensity (log scale — scanner gain drift)")
        axes[1, 1].set_ylabel("Estimated Foreground/Background SNR")
        axes[1, 1].set_title("Cross-Scanner Intensity Drift vs. Estimated SNR (Sampled Volumes)")
    else:
        axes[1, 1].text(0.5, 0.5, "No pixel sample stats", ha="center", va="center")

    fig.suptitle("Original Dataset — DICOM Physics, Geometry & Acquisition Forensics", fontsize=14, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_coordinate_spatial_and_depth(
    coords_enriched_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot normalized (x, y) annotation density AND sagittal anatomical slice-depth verification."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)

    df = coords_enriched_df.dropna(subset=["x_norm", "y_norm"])
    for idx, view in enumerate(["Sagittal T2/STIR", "Axial T2"]):
        sub = df[df["series_description"] == view]
        if len(sub) > 8000:
            sub = sub.sample(8000, random_state=42)
        if not sub.empty:
            sns.scatterplot(
                data=sub,
                x="x_norm",
                y="y_norm",
                hue="level",
                alpha=0.35,
                s=10,
                ax=axes[idx],
                legend=(idx == 0),
            )
            axes[idx].invert_yaxis()
            axes[idx].set_xlim(0, 1)
            axes[idx].set_ylim(1, 0)
        axes[idx].set_title(f"Annotation Spatial Map: {view}")
        axes[idx].set_xlabel("Normalized X (col / W)")
        axes[idx].set_ylabel("Normalized Y (row / H)")

    # Anatomical slice-depth check on Sagittal views (Left foramen vs Central canal vs Right foramen)
    sag = coords_enriched_df[
        coords_enriched_df["series_description"].str.contains("Sagittal", na=False)
        & coords_enriched_df["slice_frac"].notna()
    ].copy()
    if not sag.empty:
        sag["region"] = sag["condition"].map(
            {
                "Left Neural Foraminal Narrowing": "Left Foramen",
                "Spinal Canal Stenosis": "Central Canal",
                "Right Neural Foraminal Narrowing": "Right Foramen",
            }
        )
        sag = sag.dropna(subset=["region"])
        if not sag.empty:
            sns.kdeplot(
                data=sag,
                x="slice_frac",
                hue="region",
                fill=True,
                common_norm=False,
                alpha=0.35,
                ax=axes[2],
            )
    axes[2].set_xlim(0, 1)
    axes[2].set_xlabel("Normalized Sagittal Slice Index (0 = start, 1 = end)")
    axes[2].set_title("Anatomical Slice-Depth Separation (L vs Center vs R)")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_curation_before_after(
    study_ledger_df: pd.DataFrame,
    curation_summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot Original vs Curated difficulty tiers, rejection funnel, and patient-level splits."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), constrained_layout=True)

    bucket_order = [
        "severe_multilevel",
        "severe_focal",
        "moderate_hard_multilevel",
        "moderate_borderline",
        "clean_normal_control",
    ]
    short_buckets = ["Severe\nMulti-Lvl", "Severe\nFocal", "Moderate\nHard (3+)", "Moderate\nBorderline", "Clean\nNormal"]

    # 1. Original vs Curated proportions (%)
    orig_pct = (
        study_ledger_df["difficulty_bucket"].value_counts(normalize=True).reindex(bucket_order).fillna(0) * 100
    )
    cur_df = study_ledger_df[study_ledger_df["kept_in_curated"]]
    cur_pct = cur_df["difficulty_bucket"].value_counts(normalize=True).reindex(bucket_order).fillna(0) * 100
    x = np.arange(len(bucket_order))
    w = 0.38
    axes[0].bar(x - w / 2, orig_pct.values, width=w, label=f"Original (N={len(study_ledger_df)})", color="#94A3B8")
    axes[0].bar(x + w / 2, cur_pct.values, width=w, label=f"Curated (N={len(cur_df)})", color="#2563EB")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_buckets)
    axes[0].set_ylabel("% of Studies")
    axes[0].set_title("Class & Difficulty Balance: Original vs. Curated")
    axes[0].legend()

    # 2. Drop reason breakdown
    drop_counts = pd.Series(curation_summary["drop_reason_counts"]).sort_values(ascending=True)
    colors = ["#22C55E" if k == "kept" else "#64748B" if "downsample" in k else "#EF4444" for k in drop_counts.index]
    axes[1].barh(drop_counts.index, drop_counts.values, color=colors)
    for i, val in enumerate(drop_counts.values):
        axes[1].text(val + 10, i, f"{val}", va="center", fontsize=8)
    axes[1].set_xlabel("Number of Studies")
    axes[1].set_title("Curation Decision & Rejection Funnel")

    # 3. Leakage-free Train / Val / Test stratification
    split_tab = pd.crosstab(cur_df["difficulty_bucket"], cur_df["split"]).reindex(
        index=bucket_order, columns=["train", "val", "test"], fill_value=0
    )
    split_tab.index = short_buckets
    split_tab.plot(kind="bar", stacked=True, color=["#3B82F6", "#10B981", "#F59E0B"], ax=axes[2])
    axes[2].set_ylabel("Studies (Zero study_id Overlap)")
    axes[2].set_title("Frozen Patient-Level Splits (70 / 15 / 15)")
    axes[2].tick_params(axis="x", rotation=0)

    fig.suptitle("ML-Ready Curation: Balancing, Quality Gating & Leakage-Free Splits", fontsize=14, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _window_image(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [1, 99])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def plot_native_mri_montage(
    raw_dir: Path,
    study_ids_with_titles: list[tuple[str, str]],
    series_df: pd.DataFrame,
    coords_df: pd.DataFrame,
    out_path: Path,
    suptitle: str,
) -> Path:
    """Render native-modality Sagittal T2 + Axial T2 montage with physical aspect & scout lines."""
    _apply_style()
    n = len(study_ids_with_titles)
    if n == 0:
        return out_path

    fig, axes = plt.subplots(n, 2, figsize=(10.5, 4.2 * n), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])

    s_map = series_df.assign(study_id=series_df["study_id"].astype(str), series_id=series_df["series_id"].astype(str))
    c_map = coords_df.assign(study_id=coords_df["study_id"].astype(str), series_id=coords_df["series_id"].astype(str))

    for row_idx, (stid, label) in enumerate(study_ids_with_titles):
        study_path = raw_dir / "train_images" / str(stid)
        sub_s = s_map[s_map["study_id"] == str(stid)]
        desc_lookup = dict(zip(sub_s["series_id"], sub_s["series_description"], strict=True))

        ax_sag = axes[row_idx, 0]
        ax_ax = axes[row_idx, 1]
        for a in (ax_sag, ax_ax):
            a.set_facecolor("black")

        if not study_path.exists():
            ax_sag.text(0.5, 0.5, f"Missing {stid}", color="white", ha="center", va="center")
            ax_ax.axis("off")
            continue

        study = load_dicom_study(study_path, study_id=str(stid), series_descriptions=desc_lookup, load_pixels=True)
        sags = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"]
        if not sags:
            sags = study.by_plane("sagittal")
        axials = study.by_plane("axial")

        sag_vol = sags[0] if sags else (study.volumes[0] if study.volumes else None)
        ax_vol = axials[len(axials) // 2] if axials else None

        if sag_vol is not None and sag_vol.shape[0] > 0:
            s_mid = sag_vol.shape[0] // 2
            img = _window_image(sag_vol.volume[s_mid])
            aspect = sag_vol.spacing_mm[1] / max(sag_vol.spacing_mm[2], 1e-6)
            ax_sag.imshow(img, cmap="gray", aspect=aspect)

            # Overlay exact 3D scout line of the displayed axial slice
            if ax_vol is not None and ax_vol.shape[0] > 0:
                a_mid = ax_vol.shape[0] // 2
                line = compute_scout_line(sag_vol, s_mid, ax_vol, a_mid)
                if line is not None:
                    (x1, y1), (x2, y2) = line
                    ax_sag.plot([x1, x2], [y1, y2], color="#38BDF8", linestyle="--", linewidth=1.6, label="Axial scout cut")

            # Overlay radiologist coordinates on this slice if any
            sub_c = c_map[(c_map["study_id"] == str(stid)) & (c_map["series_id"] == sag_vol.metadata.series_id)]
            inst_num = sag_vol.instance_numbers[s_mid]
            near_c = sub_c[(sub_c["instance_number"] - inst_num).abs() <= 1]
            if not near_c.empty:
                ax_sag.scatter(near_c["x"], near_c["y"], s=55, facecolors="none", edgecolors="#EF4444", linewidths=1.8)

            ax_sag.set_title(
                f"{label} | Study {stid} — Sagittal ({sag_vol.shape[0]} sl, {sag_vol.spacing_mm[1]:.2f}×{sag_vol.spacing_mm[0]:.1f} mm)",
                fontsize=9.5,
            )
            ax_sag.set_xticks([])
            ax_sag.set_yticks([])
        else:
            ax_sag.text(0.5, 0.5, "No Sagittal Series", color="white", ha="center", va="center")
            ax_sag.set_xticks([])
            ax_sag.set_yticks([])

        if ax_vol is not None and ax_vol.shape[0] > 0:
            a_mid = ax_vol.shape[0] // 2
            img_a = _window_image(ax_vol.volume[a_mid])
            aspect_a = ax_vol.spacing_mm[1] / max(ax_vol.spacing_mm[2], 1e-6)
            ax_ax.imshow(img_a, cmap="gray", aspect=aspect_a)
            ob_tag = f", oblique {ax_vol.metadata.oblique_angle_deg:.1f}°" if ax_vol.metadata.is_oblique else ""
            stack_tag = f" [stack {ax_vol.metadata.substack_index + 1}/{ax_vol.metadata.num_substacks}]" if ax_vol.metadata.num_substacks > 1 else ""
            ax_ax.set_title(
                f"Axial T2{stack_tag} ({ax_vol.shape[0]} sl, {ax_vol.spacing_mm[1]:.2f}×{ax_vol.spacing_mm[0]:.1f} mm{ob_tag})",
                fontsize=9.5,
            )
            ax_ax.set_xticks([])
            ax_ax.set_yticks([])
        else:
            ax_ax.text(0.5, 0.5, "No Axial Series", color="#F59E0B", ha="center", va="center")
            ax_ax.set_xticks([])
            ax_ax.set_yticks([])

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
