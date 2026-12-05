"""Reproducible Stage-1 EDA, full DICOM forensics audit, curation trigger, and verifier.

Emits BOTH:
  1. Compact machine-readable digest (`eda/rsna_lumbar/summary.json`, strictly <= 2 KB)
  2. Full pre-curation statistics (`original_stats.json`, `original_dicom_audit.parquet`,
     `target_stats_original.parquet`, `target_stats_curated.parquet`, `coords_enriched.parquet`),
     publication-grade figures (`figures/*.png`), and evidence-backed `report.md`.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eda.rsna_lumbar.plots import (
    plot_cooccurrence_and_laterality,
    plot_coordinate_spatial_and_depth,
    plot_curation_before_after,
    plot_dicom_geometry_forensics,
    plot_native_mri_montage,
    plot_pathology_heatmaps,
)
from eda.rsna_lumbar.report_builder import build_eda_report
from src.core.dicom_io import inspect_dicom_headers_fast, load_dicom_series
from src.preprocess.curate import (
    CONDITIONS,
    LEVELS,
    CurationConfig,
    curate_rsna_dataset,
    parse_target_columns,
)


def _audit_series_worker(task: tuple[str, str, str, str]) -> list[dict[str, Any]]:
    raw_images_str, study_id, series_id, desc = task
    sdir = Path(raw_images_str) / study_id / series_id
    if not sdir.exists():
        return [
            {
                "study_id": study_id,
                "series_id": series_id,
                "substack_index": 0,
                "num_substacks": 0,
                "series_description": desc,
                "plane": "unknown",
                "sequence": "unknown",
                "rows": 0,
                "cols": 0,
                "num_slices": 0,
                "pixel_spacing_mm": (np.nan, np.nan),
                "slice_thickness_mm": np.nan,
                "slice_spacing_mm": np.nan,
                "anisotropy_ratio": np.nan,
                "is_oblique": False,
                "oblique_angle_deg": 0.0,
                "photometric_interpretation": "",
                "transfer_syntax_uid": "",
                "bits_stored": None,
                "phi_fields_stripped": 0,
                "warning_codes": "MISSING_SERIES_DIR",
                "has_error": True,
                "has_warning": False,
            }
        ]
    return inspect_dicom_headers_fast(
        series_dir=sdir,
        study_id=study_id,
        series_id=series_id,
        external_description=desc,
    )


def _pixel_sample_worker(task: tuple[str, str, str, str]) -> list[dict[str, Any]]:
    raw_images_str, study_id, series_id, desc = task
    sdir = Path(raw_images_str) / study_id / series_id
    if not sdir.exists():
        return []
    vols = load_dicom_series(
        series_dir=sdir,
        study_id=study_id,
        series_id=series_id,
        external_description=desc,
        load_pixels=True,
    )
    out: list[dict[str, Any]] = []
    for v in vols:
        out.append(
            {
                "study_id": study_id,
                "series_id": series_id,
                "substack_index": v.metadata.substack_index,
                "plane": v.metadata.plane,
                "sequence": v.metadata.sequence,
                "external_description": desc,
                "intensity_min": v.metadata.intensity_min,
                "intensity_max": v.metadata.intensity_max,
                "intensity_p01": v.metadata.intensity_p01,
                "intensity_p50": v.metadata.intensity_p50,
                "intensity_p99": v.metadata.intensity_p99,
                "snr_estimate": v.metadata.snr_estimate,
                "photometric_interpretation": v.metadata.photometric_interpretation,
                "num_slices": v.metadata.num_slices,
            }
        )
    return out


def compute_target_stats(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-target class counts, percentages, imbalance ratios, and ML class weights."""
    rows: list[dict[str, Any]] = []
    for cond in CONDITIONS:
        for lvl in LEVELS:
            col = f"{cond}_{lvl}"
            if col not in train_df.columns:
                continue
            s = train_df[col]
            n_total = len(s)
            n_missing = int(s.isna().sum())
            n_valid = n_total - n_missing
            vc = s.value_counts()
            n_nm = int(vc.get("Normal/Mild", 0))
            n_mod = int(vc.get("Moderate", 0))
            n_sev = int(vc.get("Severe", 0))

            denom = max(n_valid, 1)
            imb = float(n_nm / max(n_sev, 1))
            # Recommended inverse-sqrt weights normalized so Normal/Mild = 1.0
            w_mod = float(np.sqrt(max(n_nm, 1) / max(n_mod, 1)))
            w_sev = float(np.sqrt(max(n_nm, 1) / max(n_sev, 1)))

            rows.append(
                {
                    "target": col,
                    "condition": cond,
                    "level": lvl,
                    "n_total": n_total,
                    "n_valid": n_valid,
                    "n_missing": n_missing,
                    "n_normal": n_nm,
                    "n_moderate": n_mod,
                    "n_severe": n_sev,
                    "pct_missing": round(100.0 * n_missing / max(n_total, 1), 2),
                    "pct_normal": round(100.0 * n_nm / denom, 2),
                    "pct_moderate": round(100.0 * n_mod / denom, 2),
                    "pct_severe": round(100.0 * n_sev / denom, 2),
                    "imbalance_ratio_nm_to_sev": round(imb, 2),
                    "rec_weight_moderate": round(w_mod, 2),
                    "rec_weight_severe": round(w_sev, 2),
                }
            )
    return pd.DataFrame(rows)


def audit_all_original_dicoms(
    raw_dir: Path,
    series_df: pd.DataFrame,
    workers: int,
) -> pd.DataFrame:
    """Fast multiprocessing header audit across every DICOM series in the original dataset."""
    raw_images = str(raw_dir / "train_images")
    tasks = [
        (raw_images, str(r.study_id), str(r.series_id), str(r.series_description))
        for r in series_df.itertuples(index=False)
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(_audit_series_worker, tasks, chunksize=16):
            rows.extend(batch)
    df = pd.DataFrame(rows)
    # Normalize tuple columns cleanly for Parquet serialization
    if "pixel_spacing_mm" in df.columns:
        df["row_spacing_mm"] = df["pixel_spacing_mm"].apply(
            lambda x: float(x[0]) if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 1 else np.nan
        )
        df["col_spacing_mm"] = df["pixel_spacing_mm"].apply(
            lambda x: float(x[1]) if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 2 else np.nan
        )
        df["pixel_spacing_mm"] = df["pixel_spacing_mm"].apply(
            lambda x: [float(x[0]), float(x[1])] if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 2 else [np.nan, np.nan]
        )
    return df


def sample_pixel_forensics(
    raw_dir: Path,
    series_df: pd.DataFrame,
    per_view: int = 60,
    workers: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Decode a stratified sample of volumes across all 3 views for SNR & scanner gain drift EDA."""
    raw_images = str(raw_dir / "train_images")
    parts: list[pd.DataFrame] = []
    for _, grp in series_df.groupby("series_description"):
        parts.append(grp.sample(n=min(per_view, len(grp)), random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)

    tasks = [
        (raw_images, str(r.study_id), str(r.series_id), str(r.series_description))
        for r in sampled.itertuples(index=False)
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(_pixel_sample_worker, tasks, chunksize=4):
            rows.extend(batch)
    return pd.DataFrame(rows)


def enrich_coordinates(
    coords_df: pd.DataFrame,
    series_df: pd.DataFrame,
    dicom_audit_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach series description, matrix dimensions, normalized coords, and slice-depth fraction."""
    c = coords_df.copy()
    c["study_id"] = c["study_id"].astype(str)
    c["series_id"] = c["series_id"].astype(str)

    s = series_df.copy()
    s["study_id"] = s["study_id"].astype(str)
    s["series_id"] = s["series_id"].astype(str)
    c = c.merge(s[["study_id", "series_id", "series_description"]], on=["study_id", "series_id"], how="left")

    da = (
        dicom_audit_df.assign(
            study_id=dicom_audit_df["study_id"].astype(str),
            series_id=dicom_audit_df["series_id"].astype(str),
        )
        .groupby(["study_id", "series_id"], as_index=False)
        .agg(rows=("rows", "max"), cols=("cols", "max"), total_slices=("num_slices", "sum"))
    )
    c = c.merge(da, on=["study_id", "series_id"], how="left")
    c["x_norm"] = c["x"] / c["cols"].replace(0, np.nan)
    c["y_norm"] = c["y"] / c["rows"].replace(0, np.nan)
    c["slice_frac"] = (c["instance_number"] - 1) / np.maximum(c["total_slices"] - 1, 1)
    c["out_of_bounds"] = (
        (c["x"] < 0) | (c["y"] < 0) | (c["x"] > c["cols"]) | (c["y"] > c["rows"])
    ).fillna(False)
    c["corner_zero_outlier"] = ((c["x_norm"] < 0.05) & (c["y_norm"] < 0.05)).fillna(False)
    return c


def _pick_showcase_and_dropped_ids(
    study_ledger_df: pd.DataFrame,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    kept = study_ledger_df[study_ledger_df["kept_in_curated"]]
    showcase: list[tuple[str, str]] = []

    picks = [
        ("Severe Multi-Level", kept[kept["difficulty_bucket"] == "severe_multilevel"].sort_values("n_severe", ascending=False)),
        ("Oblique Multi-Stack Axial", kept[kept["has_multistack_series"]].sort_values(["max_substacks", "n_severe"], ascending=False)),
        ("Moderate Borderline", kept[kept["difficulty_bucket"] == "moderate_hard_multilevel"].sort_values("label_entropy", ascending=False)),
        ("Clean Normal Control", kept[kept["difficulty_bucket"] == "clean_normal_control"].sort_values("total_slices", ascending=False)),
    ]
    used: set[str] = set()
    for title, df_sub in picks:
        for stid in df_sub["study_id"].astype(str):
            if stid not in used:
                showcase.append((stid, title))
                used.add(stid)
                break

    dropped = study_ledger_df[~study_ledger_df["kept_in_curated"]]
    dropped_picks: list[tuple[str, str]] = []
    for reason in [
        "incomplete_tri_view",
        "degenerate_scout_or_few_slices",
        "excessive_missing_labels",
        "downsampled_for_class_balance",
    ]:
        sub = dropped[dropped["drop_reason"] == reason]
        if not sub.empty:
            stid = str(sub.iloc[0]["study_id"])
            dropped_picks.append((stid, f"Dropped: {reason}"))
    return showcase, dropped_picks


def run_full_eda(
    raw_dir: Path,
    curated_dir: Path,
    eda_dir: Path,
    prune_raw: bool = False,
    reuse_audit: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    """Execute complete Original + Curated EDA, curation, figure generation, and report writing."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = eda_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    n_workers = workers or max(2, min(10, (os.cpu_count() or 4) - 2))

    train_df = pd.read_csv(raw_dir / "train.csv")
    series_df = pd.read_csv(raw_dir / "train_series_descriptions.csv")
    coords_df = pd.read_csv(raw_dir / "train_label_coordinates.csv")

    audit_path = eda_dir / "original_dicom_audit.parquet"
    pixel_path = eda_dir / "original_pixel_sample.parquet"

    if reuse_audit and audit_path.exists():
        dicom_audit_df = pd.read_parquet(audit_path)
    else:
        dicom_audit_df = audit_all_original_dicoms(raw_dir, series_df, workers=n_workers)
        dicom_audit_df.to_parquet(audit_path, index=False)

    if reuse_audit and pixel_path.exists():
        pixel_stats_df = pd.read_parquet(pixel_path)
    else:
        pixel_stats_df = sample_pixel_forensics(raw_dir, series_df, per_view=60, workers=n_workers)
        pixel_stats_df.to_parquet(pixel_path, index=False)

    # Target imbalance & ML class weights on 100% Original Dataset
    target_stats_orig = compute_target_stats(train_df)
    target_stats_orig.to_parquet(eda_dir / "target_stats_original.parquet", index=False)

    # Enriched coordinate table
    coords_enriched = enrich_coordinates(coords_df, series_df, dicom_audit_df)
    coords_enriched.to_parquet(eda_dir / "coords_enriched.parquet", index=False)

    # Dry-run curation FIRST (without pruning yet!) so we can photograph dropped examples before deleting them
    cur_summary_pre = curate_rsna_dataset(
        raw_dir=raw_dir,
        curated_dir=curated_dir,
        eda_dir=eda_dir,
        cfg=CurationConfig(),
        prune_raw=False,
    )
    study_ledger_df = pd.read_parquet(eda_dir / "original_study_features.parquet")

    # Capture native MRI montages BEFORE pruning raw dropped studies!
    showcase_ids, dropped_ids = _pick_showcase_and_dropped_ids(study_ledger_df)
    plot_native_mri_montage(
        raw_dir=raw_dir,
        study_ids_with_titles=showcase_ids,
        series_df=series_df,
        coords_df=coords_df,
        out_path=fig_dir / "06_curated_mri_montage.png",
        suptitle="Curated Showcase Studies — Sagittal T2 with Exact 3D Axial Scout Cut & Annotations",
    )
    plot_native_mri_montage(
        raw_dir=raw_dir,
        study_ids_with_titles=dropped_ids,
        series_df=series_df,
        coords_df=coords_df,
        out_path=fig_dir / "07_dropped_mri_examples.png",
        suptitle="Examples of Pruned / Rejected Studies (Captured Before Raw Cleanup)",
    )

    # Now perform actual raw disk pruning if requested
    if prune_raw:
        curation_summary = curate_rsna_dataset(
            raw_dir=raw_dir,
            curated_dir=curated_dir,
            eda_dir=eda_dir,
            cfg=CurationConfig(),
            prune_raw=True,
        )
    else:
        curation_summary = cur_summary_pre

    # Target stats on curated dataset
    curated_train_df = pd.read_csv(curated_dir / "train.csv")
    curated_series_df = pd.read_csv(curated_dir / "train_series_descriptions.csv")
    target_stats_cur = compute_target_stats(curated_train_df)
    target_stats_cur.to_parquet(eda_dir / "target_stats_curated.parquet", index=False)

    # Aggregate permanent original dataset stats JSON (for Dashboard 1 & report)
    target_cols = parse_target_columns(train_df)
    orig_vals = train_df[target_cols].to_numpy().ravel()
    orig_valid = orig_vals[pd.notna(orig_vals)]
    cur_vals = curated_train_df[target_cols].to_numpy().ravel()
    cur_valid = cur_vals[pd.notna(cur_vals)]

    series_agg = dicom_audit_df.groupby(["study_id", "series_id"], as_index=False).agg(
        plane=("plane", lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown"),
        num_substacks=("num_substacks", "max"),
        total_slices=("num_slices", "sum"),
        max_oblique_deg=("oblique_angle_deg", "max"),
        has_error=("has_error", "any"),
        has_mono1=("photometric_interpretation", lambda s: any(str(x).upper() == "MONOCHROME1" for x in s)),
        missing_spatial=("warning_codes", lambda s: any("MISSING_SPATIAL_TAGS" in str(x) for x in s)),
        non_uniform=("warning_codes", lambda s: any("NON_UNIFORM_SLICE_SPACING" in str(x) for x in s)),
    )
    axial_agg = series_agg[series_agg["plane"] == "axial"]
    kept_ids = set(curated_train_df["study_id"].astype(str))
    cur_series_agg = series_agg[series_agg["study_id"].astype(str).isin(kept_ids)]

    # Measure exact Sagittal InstanceNumber Left<->Right ordering reversal rate
    left_foram = coords_enriched[
        (coords_enriched["condition"] == "Left Neural Foraminal Narrowing")
        & coords_enriched["slice_frac"].notna()
    ].groupby("study_id")["slice_frac"].median()
    lr_reversed_pct = (
        round(100.0 * float((left_foram < 0.5).mean()), 2) if len(left_foram) > 0 else 0.0
    )

    p99_clean = pixel_stats_df["intensity_p99"].dropna() if not pixel_stats_df.empty else pd.Series([0.0])
    snr_clean = pixel_stats_df["snr_estimate"].dropna() if not pixel_stats_df.empty else pd.Series([0.0])

    original_stats: dict[str, Any] = {
        "num_studies": int(len(train_df)),
        "num_series": int(len(series_df)),
        "total_dicom_slices": int(series_agg["total_slices"].sum()),
        "curated_num_series": int(len(curated_series_df)),
        "curated_total_slices": int(cur_series_agg["total_slices"].sum()),
        "overall_pct_normal": round(100.0 * float(np.mean(orig_valid == "Normal/Mild")), 2),
        "overall_pct_moderate": round(100.0 * float(np.mean(orig_valid == "Moderate")), 2),
        "overall_pct_severe": round(100.0 * float(np.mean(orig_valid == "Severe")), 2),
        "overall_pct_missing": round(100.0 * float(np.mean(pd.isna(orig_vals))), 2),
        "curated_overall_pct_normal": round(100.0 * float(np.mean(cur_valid == "Normal/Mild")), 2),
        "curated_overall_pct_moderate": round(100.0 * float(np.mean(cur_valid == "Moderate")), 2),
        "curated_overall_pct_severe": round(100.0 * float(np.mean(cur_valid == "Severe")), 2),
        "view_completeness": {
            "complete_tri_view_studies": int(study_ledger_df["has_all_3_views"].sum()),
            "complete_tri_view_pct": round(100.0 * float(study_ledger_df["has_all_3_views"].mean()), 2),
            "duplicate_view_studies": int(study_ledger_df["has_duplicate_views"].sum()),
            "series_description_counts": {str(k): int(v) for k, v in series_df["series_description"].value_counts().items()},
        },
        "coordinate_audit": {
            "total_coordinates": int(len(coords_enriched)),
            "studies_with_coords": int(coords_enriched["study_id"].nunique()),
            "out_of_bounds_coords": int(coords_enriched["out_of_bounds"].sum()),
            "corner_zero_outliers": int(coords_enriched["corner_zero_outlier"].sum()),
            "sagittal_instance_lr_reversal_pct": lr_reversed_pct,
        },
        "dicom_forensics": {
            "total_axial_series": int(len(axial_agg)),
            "multistack_axial_series": int((axial_agg["num_substacks"] > 1).sum()),
            "multistack_axial_pct": round(100.0 * float((axial_agg["num_substacks"] > 1).mean()) if len(axial_agg) else 0.0, 2),
            "max_substacks_observed": int(series_agg["num_substacks"].max()) if len(series_agg) else 0,
            "max_oblique_angle_deg": round(float(series_agg["max_oblique_deg"].max()) if len(series_agg) else 0.0, 2),
            "median_inplane_mm": round(float(dicom_audit_df["row_spacing_mm"].dropna().median()), 4),
            "median_slice_spacing_mm": round(float(dicom_audit_df["slice_spacing_mm"].dropna().median()), 3),
            "median_anisotropy_ratio": round(float(dicom_audit_df["anisotropy_ratio"].dropna().median()), 2),
            "monochrome1_series_count": int(series_agg["has_mono1"].sum()),
            "missing_spatial_series": int(series_agg["missing_spatial"].sum()),
            "non_uniform_spacing_series": int(series_agg["non_uniform"].sum()),
            "error_series": int(series_agg["has_error"].sum()),
            "few_slice_series": int((series_agg["total_slices"] < 5).sum()),
            "p99_min": round(float(p99_clean.min()), 1),
            "p99_median": round(float(p99_clean.median()), 1),
            "p99_max": round(float(p99_clean.max()), 1),
            "median_snr": round(float(snr_clean.median()), 2),
            "total_phi_tags_stripped_across_series": int(dicom_audit_df["phi_fields_stripped"].sum()),
        },
    }
    (eda_dir / "original_stats.json").write_text(json.dumps(original_stats, indent=2) + "\n", encoding="utf-8")

    # Generate static publication-grade EDA figures
    plot_pathology_heatmaps(target_stats_orig, target_stats_cur, fig_dir / "01_pathology_heatmaps.png")
    plot_cooccurrence_and_laterality(train_df, fig_dir / "02_cooccurrence_laterality.png")
    plot_dicom_geometry_forensics(dicom_audit_df, pixel_stats_df, fig_dir / "03_dicom_geometry_forensics.png")
    plot_coordinate_spatial_and_depth(coords_enriched, fig_dir / "04_coordinate_spatial_depth.png")
    plot_curation_before_after(study_ledger_df, curation_summary, fig_dir / "05_curation_before_after.png")

    # Write thorough evidence-backed Markdown report
    build_eda_report(
        original_stats=original_stats,
        curation_summary=curation_summary,
        target_stats_orig=target_stats_orig,
        target_stats_cur=target_stats_cur,
        out_path=eda_dir / "report.md",
    )

    # Compact <=2 KB machine-readable summary digest (AGENTS.md Rule 4)
    compact = {
        "dataset": "rsna_2024_lumbar_spine_dicom",
        "original": {
            "studies": original_stats["num_studies"],
            "series": original_stats["num_series"],
            "slices": original_stats["total_dicom_slices"],
            "tri_view_pct": original_stats["view_completeness"]["complete_tri_view_pct"],
            "pct_normal": original_stats["overall_pct_normal"],
            "pct_moderate": original_stats["overall_pct_moderate"],
            "pct_severe": original_stats["overall_pct_severe"],
            "multistack_axial_pct": original_stats["dicom_forensics"]["multistack_axial_pct"],
            "median_anisotropy": original_stats["dicom_forensics"]["median_anisotropy_ratio"],
            "monochrome1_series": original_stats["dicom_forensics"]["monochrome1_series_count"],
        },
        "curated": {
            "studies": curation_summary["curated_studies"],
            "dropped": curation_summary["dropped_studies"],
            "pct_severe": original_stats["curated_overall_pct_severe"],
            "pct_moderate": original_stats["curated_overall_pct_moderate"],
            "splits": curation_summary["split_counts"],
            "buckets": curation_summary["curated_bucket_counts"],
            "gb_before": curation_summary["raw_dicom_gb_before_prune"],
            "gb_after": curation_summary["raw_dicom_gb_after_prune"],
            "leakage_free": curation_summary["patient_leakage_verified"],
        },
        "artifacts": {
            "report": "eda/rsna_lumbar/report.md",
            "figures_count": len(list(fig_dir.glob("*.png"))),
        },
    }
    compact_text = json.dumps(compact, indent=2) + "\n"
    assert len(compact_text.encode("utf-8")) <= 2048, f"summary.json exceeded 2 KB ({len(compact_text)} bytes)"
    (eda_dir / "summary.json").write_text(compact_text, encoding="utf-8")
    return compact


def verify_eda_outputs(eda_dir: Path, curated_dir: Path) -> None:
    """Fast verifier gate (`--verify`) asserting all EDA/curation invariants hold."""
    required_files = [
        eda_dir / "summary.json",
        eda_dir / "original_stats.json",
        eda_dir / "report.md",
        eda_dir / "original_dicom_audit.parquet",
        eda_dir / "original_study_features.parquet",
        eda_dir / "target_stats_original.parquet",
        eda_dir / "target_stats_curated.parquet",
        curated_dir / "curated_manifest.parquet",
        curated_dir / "curation_summary.json",
    ]
    for path in required_files:
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"

    summary_bytes = (eda_dir / "summary.json").stat().st_size
    assert summary_bytes <= 2048, f"summary.json exceeds 2 KB limit ({summary_bytes} bytes)"

    figs = list((eda_dir / "figures").glob("*.png"))
    assert len(figs) >= 6, f"Expected >= 6 EDA figures, found {len(figs)}"

    manifest = pd.read_parquet(curated_dir / "curated_manifest.parquet")
    s_train = set(manifest.loc[manifest["split"] == "train", "study_id"])
    s_val = set(manifest.loc[manifest["split"] == "val", "study_id"])
    s_test = set(manifest.loc[manifest["split"] == "test", "study_id"])
    assert len(s_train & s_val) == 0 and len(s_train & s_test) == 0 and len(s_val & s_test) == 0
    print(f"VERIFIED: {len(manifest)} curated studies, {len(figs)} figures, summary.json={summary_bytes}B, 0% leakage.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RSNA 2024 Lumbar MRI EDA & curation.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/rsna_lumbar"))
    parser.add_argument("--curated-dir", type=Path, default=Path("data/curated/rsna_lumbar"))
    parser.add_argument("--eda-dir", type=Path, default=Path("eda/rsna_lumbar"))
    parser.add_argument("--prune-raw", action="store_true", help="Prune dropped raw DICOM directories after saving stats.")
    parser.add_argument("--reuse-audit", action="store_true", help="Reuse cached DICOM header/pixel parquet audits.")
    parser.add_argument("--verify", action="store_true", help="Verify existing EDA & curation artifacts and exit.")
    args = parser.parse_args()

    if args.verify:
        verify_eda_outputs(args.eda_dir, args.curated_dir)
        return

    compact = run_full_eda(
        raw_dir=args.raw_dir,
        curated_dir=args.curated_dir,
        eda_dir=args.eda_dir,
        prune_raw=args.prune_raw,
        reuse_audit=args.reuse_audit,
    )
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
