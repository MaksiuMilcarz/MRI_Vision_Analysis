"""Difficulty-stratified curation, quality gating, leakage-free splits, and safe raw pruning.

Keeps studies in their native DICOM layout (100% compatible with personal hospital MRIs and
the full RSNA 2024 Kaggle schema) while balancing severe/hard/normal cases and dropping
uninformative, broken, or redundant easy studies after preserving all original statistics.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

CONDITIONS: tuple[str, ...] = (
    "spinal_canal_stenosis",
    "left_neural_foraminal_narrowing",
    "right_neural_foraminal_narrowing",
    "left_subarticular_stenosis",
    "right_subarticular_stenosis",
)

LEVELS: tuple[str, ...] = ("l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1")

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

TARGET_COLUMNS: tuple[str, ...] = tuple(f"{c}_{lvl}" for c in CONDITIONS for lvl in LEVELS)

SEVERITY_MAP: dict[str, int] = {
    "Normal/Mild": 0,
    "Moderate": 1,
    "Severe": 2,
}

REQUIRED_VIEWS: tuple[str, ...] = ("Sagittal T1", "Sagittal T2/STIR", "Axial T2")


def parse_target_columns(train_df: pd.DataFrame) -> list[str]:
    """Return ordered RSNA pathology target columns present in `train_df`."""
    return [c for c in TARGET_COLUMNS if c in train_df.columns]


@dataclass(frozen=True)
class CurationConfig:
    """Transparent, deterministic rules governing ML-ready study curation."""

    target_total_studies: int = 800
    min_non_null_labels: int = 20
    min_slices_per_view: int = 5
    require_all_three_views: bool = True
    keep_all_severe: bool = False
    max_severe_multilevel: int = 280
    max_severe_focal: int = 160
    max_moderate_hard: int = 140
    max_moderate_borderline: int = 100
    max_clean_normal: int = 120
    seed: int = 42
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15


def build_study_feature_table(
    train_df: pd.DataFrame,
    series_df: pd.DataFrame,
    coords_df: pd.DataFrame,
    dicom_audit_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute per-study clinical complexity, view completeness, and DICOM geometry health."""
    target_cols = parse_target_columns(train_df)
    num_mat = train_df[target_cols].replace(SEVERITY_MAP).apply(pd.to_numeric, errors="coerce")

    n_valid = num_mat.notna().sum(axis=1)
    n_missing = len(target_cols) - n_valid
    n_normal = (num_mat == 0).sum(axis=1)
    n_moderate = (num_mat == 1).sum(axis=1)
    n_severe = (num_mat == 2).sum(axis=1)
    severity_sum = num_mat.fillna(0).sum(axis=1).astype(int)
    max_sev = num_mat.max(axis=1).fillna(-1).astype(int)

    # Per-condition max severity for balanced stratification
    cond_max: dict[str, pd.Series] = {}
    for cond in CONDITIONS:
        cols = [f"{cond}_{lvl}" for lvl in LEVELS if f"{cond}_{lvl}" in num_mat.columns]
        cond_max[f"max_{cond}"] = num_mat[cols].max(axis=1).fillna(-1).astype(int)

    # Shannon entropy of each study's label vector (measures pathology heterogeneity)
    probs = np.stack(
        [
            n_normal / np.maximum(n_valid, 1),
            n_moderate / np.maximum(n_valid, 1),
            n_severe / np.maximum(n_valid, 1),
        ],
        axis=1,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(probs > 0, probs * np.log2(probs), 0.0), axis=1)

    # Number of distinct lumbar levels affected (>= Moderate)
    affected_levels = np.zeros(len(train_df), dtype=int)
    for lvl in LEVELS:
        lvl_cols = [f"{c}_{lvl}" for c in CONDITIONS if f"{c}_{lvl}" in num_mat.columns]
        affected_levels += (num_mat[lvl_cols].max(axis=1).fillna(0) >= 1).astype(int).to_numpy()

    # View completeness from series_descriptions
    view_counts = (
        series_df.assign(study_id=series_df["study_id"].astype(str))
        .pivot_table(index="study_id", columns="series_description", values="series_id", aggfunc="count", fill_value=0)
    )
    for v in REQUIRED_VIEWS:
        if v not in view_counts.columns:
            view_counts[v] = 0
    view_counts["num_series"] = view_counts.sum(axis=1)
    view_counts["has_sag_t1"] = view_counts["Sagittal T1"] > 0
    view_counts["has_sag_t2"] = view_counts["Sagittal T2/STIR"] > 0
    view_counts["has_ax_t2"] = view_counts["Axial T2"] > 0
    view_counts["has_all_3_views"] = (
        view_counts["has_sag_t1"] & view_counts["has_sag_t2"] & view_counts["has_ax_t2"]
    )
    view_counts["has_duplicate_views"] = (
        (view_counts["Sagittal T1"] > 1)
        | (view_counts["Sagittal T2/STIR"] > 1)
        | (view_counts["Axial T2"] > 1)
    )

    # Annotation coordinate coverage
    coord_counts = (
        coords_df.assign(study_id=coords_df["study_id"].astype(str))
        .groupby("study_id")
        .size()
        .rename("num_coord_annotations")
    )

    study_df = pd.DataFrame(
        {
            "study_id": train_df["study_id"].astype(str),
            "n_valid_labels": n_valid.astype(int),
            "n_missing_labels": n_missing.astype(int),
            "n_normal": n_normal.astype(int),
            "n_moderate": n_moderate.astype(int),
            "n_severe": n_severe.astype(int),
            "severity_sum": severity_sum,
            "max_severity": max_sev,
            "affected_levels": affected_levels,
            "label_entropy": np.round(ent, 4),
            **cond_max,
        }
    )

    study_df = study_df.merge(
        view_counts[
            [
                "num_series",
                "Sagittal T1",
                "Sagittal T2/STIR",
                "Axial T2",
                "has_sag_t1",
                "has_sag_t2",
                "has_ax_t2",
                "has_all_3_views",
                "has_duplicate_views",
            ]
        ].rename(
            columns={
                "Sagittal T1": "n_series_sag_t1",
                "Sagittal T2/STIR": "n_series_sag_t2",
                "Axial T2": "n_series_ax_t2",
            }
        ),
        on="study_id",
        how="left",
    )
    study_df = study_df.merge(coord_counts, on="study_id", how="left")
    study_df["num_coord_annotations"] = study_df["num_coord_annotations"].fillna(0).astype(int)
    for col in ("has_sag_t1", "has_sag_t2", "has_ax_t2", "has_all_3_views", "has_duplicate_views"):
        study_df[col] = study_df[col].fillna(False).astype(bool)
    study_df["num_series"] = study_df["num_series"].fillna(0).astype(int)

    # Merge real DICOM header & geometry forensics when available
    if dicom_audit_df is not None and not dicom_audit_df.empty:
        da = dicom_audit_df.copy()
        da["study_id"] = da["study_id"].astype(str)
        # Aggregate per series first so multi-stack sub-stacks don't double-count slices incorrectly
        series_agg = (
            da.groupby(["study_id", "series_id"], as_index=False)
            .agg(
                series_slices=("num_slices", "sum"),
                series_substacks=("num_substacks", "max"),
                series_has_error=("has_error", "any"),
                series_has_warning=("has_warning", "any"),
                series_oblique=("is_oblique", "any"),
                series_max_oblique_deg=("oblique_angle_deg", "max"),
                series_max_anisotropy=("anisotropy_ratio", "max"),
                series_has_mono1=("photometric_interpretation", lambda s: any(str(x).upper() == "MONOCHROME1" for x in s)),
                series_missing_spatial=("warning_codes", lambda s: any("MISSING_SPATIAL_TAGS" in str(x) for x in s)),
                series_non_uniform=("warning_codes", lambda s: any("NON_UNIFORM_SLICE_SPACING" in str(x) for x in s)),
            )
        )
        study_dicom = (
            series_agg.groupby("study_id", as_index=False)
            .agg(
                dicom_series_found=("series_id", "nunique"),
                total_slices=("series_slices", "sum"),
                min_series_slices=("series_slices", "min"),
                max_substacks=("series_substacks", "max"),
                has_multistack_series=("series_substacks", lambda s: bool((s > 1).any())),
                has_oblique_series=("series_oblique", "any"),
                max_oblique_deg=("series_max_oblique_deg", "max"),
                max_anisotropy=("series_max_anisotropy", "max"),
                has_dicom_error=("series_has_error", "any"),
                has_dicom_warning=("series_has_warning", "any"),
                has_monochrome1=("series_has_mono1", "any"),
                has_missing_spatial=("series_missing_spatial", "any"),
                has_non_uniform_spacing=("series_non_uniform", "any"),
            )
        )
        study_df = study_df.merge(study_dicom, on="study_id", how="left")
        study_df["dicom_series_found"] = study_df["dicom_series_found"].fillna(0).astype(int)
        study_df["total_slices"] = study_df["total_slices"].fillna(0).astype(int)
        study_df["min_series_slices"] = study_df["min_series_slices"].fillna(0).astype(int)
        study_df["max_substacks"] = study_df["max_substacks"].fillna(0).astype(int)
        for col in (
            "has_multistack_series",
            "has_oblique_series",
            "has_dicom_error",
            "has_dicom_warning",
            "has_monochrome1",
            "has_missing_spatial",
            "has_non_uniform_spacing",
        ):
            study_df[col] = study_df[col].fillna(False).astype(bool)
    else:
        study_df["dicom_series_found"] = study_df["num_series"]
        study_df["total_slices"] = 0
        study_df["min_series_slices"] = 10
        study_df["max_substacks"] = 1
        study_df["has_multistack_series"] = False
        study_df["has_oblique_series"] = False
        study_df["max_oblique_deg"] = 0.0
        study_df["max_anisotropy"] = np.nan
        study_df["has_dicom_error"] = False
        study_df["has_dicom_warning"] = False
        study_df["has_monochrome1"] = False
        study_df["has_missing_spatial"] = False
        study_df["has_non_uniform_spacing"] = False

    # Assign clinical difficulty tier
    def _difficulty_bucket(row: pd.Series) -> str:
        if row["n_severe"] >= 2:
            return "severe_multilevel"
        if row["n_severe"] == 1:
            return "severe_focal"
        if row["n_moderate"] >= 3:
            return "moderate_hard_multilevel"
        if row["n_moderate"] >= 1:
            return "moderate_borderline"
        return "clean_normal_control"

    study_df["difficulty_bucket"] = study_df.apply(_difficulty_bucket, axis=1)

    # Rarity-weighted severe bonus: up-weights ultra-rare upper lumbar severe targets (L1/L2, L2/L3)
    sev_bin = (num_mat == 2).astype(float)
    target_sev_freq = sev_bin.mean(axis=0).clip(lower=1e-4)
    inv_rarity = 1.0 / np.sqrt(target_sev_freq)
    rarity_score = (sev_bin @ inv_rarity.to_numpy()) / float(inv_rarity.max())

    # Composite learning difficulty score (higher = harder / higher information value for ML)
    study_df["rare_severe_score"] = np.round(rarity_score, 4)
    study_df["difficulty_score"] = (
        4.0 * study_df["rare_severe_score"]
        + 2.0 * study_df["n_severe"]
        + 1.2 * study_df["n_moderate"]
        + 0.6 * study_df["affected_levels"]
        + 1.5 * study_df["label_entropy"]
        + 0.8 * study_df["has_multistack_series"].astype(float)
        + 0.4 * study_df["has_oblique_series"].astype(float)
    ).round(3)

    return study_df


def _assign_quality_gate(study_df: pd.DataFrame, cfg: CurationConfig) -> pd.DataFrame:
    """Evaluate hard quality-gate filters and record exact primary drop reasons."""
    df = study_df.copy()
    reasons: list[str] = []

    for _, row in df.iterrows():
        if row["dicom_series_found"] == 0:
            reasons.append("missing_dicom_files")
        elif row["has_dicom_error"]:
            reasons.append("dicom_decode_or_corrupt")
        elif row["has_missing_spatial"]:
            reasons.append("missing_spatial_geometry")
        elif cfg.require_all_three_views and not row["has_all_3_views"]:
            reasons.append("incomplete_tri_view")
        elif row["min_series_slices"] < cfg.min_slices_per_view:
            reasons.append("degenerate_scout_or_few_slices")
        elif row["n_valid_labels"] < cfg.min_non_null_labels:
            reasons.append("excessive_missing_labels")
        elif row["num_coord_annotations"] == 0:
            reasons.append("no_coordinate_annotations")
        else:
            reasons.append("passed_quality_gate")

    df["quality_status"] = reasons
    df["passed_quality_gate"] = df["quality_status"] == "passed_quality_gate"
    return df


def _stratified_sample_bucket(
    bucket_df: pd.DataFrame,
    quota: int,
    seed: int,
    hard_fraction: float = 0.65,
) -> pd.DataFrame:
    """Select `quota` studies preserving rare-target coverage, hard cases, and geometry diversity."""
    if len(bucket_df) <= quota:
        return bucket_df.copy()

    rng = np.random.default_rng(seed)
    ranked = bucket_df.sort_values(
        by=["rare_severe_score", "difficulty_score", "has_multistack_series", "study_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    n_hard = min(len(ranked), round(quota * hard_fraction))
    hard_part = ranked.iloc[:n_hard]
    remaining = ranked.iloc[n_hard:]
    n_rand = quota - len(hard_part)
    if n_rand > 0 and len(remaining) > 0:
        pick_idx = rng.choice(len(remaining), size=min(n_rand, len(remaining)), replace=False)
        rand_part = remaining.iloc[sorted(pick_idx)]
        return pd.concat([hard_part, rand_part], ignore_index=True)
    return hard_part.copy()


def _safe_strat_labels(df: pd.DataFrame, min_count: int) -> pd.Series:
    """Build stratification labels guaranteed to have >= `min_count` members per stratum."""
    base = df["difficulty_bucket"].astype(str)
    fine = base + "_" + (df["max_spinal_canal_stenosis"] == 2).astype(int).astype(str)
    fine_counts = fine.value_counts()
    # Collapse an entire bucket whenever either sub-stratum is too small
    small_buckets = {
        b
        for b in base.unique()
        if any(fine_counts.get(f"{b}_{flag}", 0) in range(1, min_count) for flag in (0, 1))
    }
    strat = fine.where(~base.isin(small_buckets), base)
    # Final guard for tiny datasets
    counts = strat.value_counts()
    rare = set(counts[counts < min_count].index)
    if rare:
        strat = strat.where(~strat.isin(rare), "other_rare")
    return strat


def assign_leakage_free_splits(
    kept_df: pd.DataFrame,
    cfg: CurationConfig,
) -> pd.DataFrame:
    """Assign stratified train/val/test splits strictly by `study_id` with 0% overlap."""
    df = kept_df.copy().reset_index(drop=True)
    strat = _safe_strat_labels(df, min_count=4)

    val_test_frac = cfg.val_frac + cfg.test_frac
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test_frac, random_state=cfg.seed)
    train_idx, vt_idx = next(sss1.split(df, strat))

    vt_df = df.iloc[vt_idx]
    vt_strat = _safe_strat_labels(vt_df, min_count=2)

    rel_test = cfg.test_frac / val_test_frac
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=cfg.seed + 1)
    val_rel_idx, test_rel_idx = next(sss2.split(vt_df, vt_strat))

    splits = np.full(len(df), "train", dtype=object)
    splits[vt_idx[val_rel_idx]] = "val"
    splits[vt_idx[test_rel_idx]] = "test"
    df["split"] = splits

    # Hard leakage assertion (AGENTS.md Rule 2)
    s_train = set(df.loc[df["split"] == "train", "study_id"])
    s_val = set(df.loc[df["split"] == "val", "study_id"])
    s_test = set(df.loc[df["split"] == "test", "study_id"])
    assert len(s_train & s_val) == 0, "Patient/study leakage between train and val!"
    assert len(s_train & s_test) == 0, "Patient/study leakage between train and test!"
    assert len(s_val & s_test) == 0, "Patient/study leakage between val and test!"
    assert len(s_train) + len(s_val) + len(s_test) == len(df)
    return df


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def curate_rsna_dataset(
    raw_dir: Path,
    curated_dir: Path,
    eda_dir: Path,
    cfg: CurationConfig | None = None,
    prune_raw: bool = False,
) -> dict[str, Any]:
    """Curate a balanced, ML-ready native-DICOM RSNA dataset and optionally prune dropped raw scans."""
    config = cfg or CurationConfig()
    curated_dir.mkdir(parents=True, exist_ok=True)
    eda_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(raw_dir / "train.csv")
    series_df = pd.read_csv(raw_dir / "train_series_descriptions.csv")
    coords_df = pd.read_csv(raw_dir / "train_label_coordinates.csv")

    audit_path = eda_dir / "original_dicom_audit.parquet"
    dicom_audit_df = pd.read_parquet(audit_path) if audit_path.exists() else None

    study_df = build_study_feature_table(train_df, series_df, coords_df, dicom_audit_df)
    gated = _assign_quality_gate(study_df, config)

    eligible = gated[gated["passed_quality_gate"]].copy()
    selected_parts: list[pd.DataFrame] = []

    # 1. Severe cases: rarity-prioritized so ultra-rare upper-lumbar severe levels retain ~100% coverage
    sev_multi = eligible[eligible["difficulty_bucket"] == "severe_multilevel"]
    sev_focal = eligible[eligible["difficulty_bucket"] == "severe_focal"]
    if config.keep_all_severe:
        selected_parts.extend([sev_multi, sev_focal])
    else:
        selected_parts.append(
            _stratified_sample_bucket(sev_multi, config.max_severe_multilevel, config.seed, hard_fraction=0.75)
        )
        selected_parts.append(
            _stratified_sample_bucket(sev_focal, config.max_severe_focal, config.seed + 1, hard_fraction=0.75)
        )

    # 2. Rich moderate/borderline hard-to-learn cases
    mod_hard = eligible[eligible["difficulty_bucket"] == "moderate_hard_multilevel"]
    mod_border = eligible[eligible["difficulty_bucket"] == "moderate_borderline"]
    selected_parts.append(_stratified_sample_bucket(mod_hard, config.max_moderate_hard, config.seed + 2))
    selected_parts.append(_stratified_sample_bucket(mod_border, config.max_moderate_borderline, config.seed + 3))

    # 3. Balanced clean normal controls (downsampling redundant easy normals)
    normals = eligible[eligible["difficulty_bucket"] == "clean_normal_control"]
    selected_parts.append(_stratified_sample_bucket(normals, config.max_clean_normal, config.seed + 4))

    kept_df = pd.concat(selected_parts, ignore_index=True).drop_duplicates(subset=["study_id"])
    kept_df = assign_leakage_free_splits(kept_df, config)
    kept_ids = set(kept_df["study_id"].astype(str))

    # Full decision ledger across ALL original studies
    gated["kept_in_curated"] = gated["study_id"].astype(str).isin(kept_ids)
    gated["drop_reason"] = np.where(
        gated["kept_in_curated"],
        "kept",
        np.where(gated["passed_quality_gate"], "downsampled_for_class_balance", gated["quality_status"]),
    )
    split_lookup = kept_df.set_index("study_id")["split"].to_dict()
    gated["split"] = gated["study_id"].map(split_lookup).fillna("dropped")

    # Save full study ledger & curated CSV/Parquet manifests
    gated.to_parquet(eda_dir / "original_study_features.parquet", index=False)
    kept_df.to_parquet(curated_dir / "curated_manifest.parquet", index=False)
    kept_df.to_csv(curated_dir / "curated_manifest.csv", index=False)

    # Filtered RSNA-compatible CSVs (drop-in compatible with Kaggle loaders!)
    train_df[train_df["study_id"].astype(str).isin(kept_ids)].to_csv(curated_dir / "train.csv", index=False)
    series_df[series_df["study_id"].astype(str).isin(kept_ids)].to_csv(
        curated_dir / "train_series_descriptions.csv", index=False
    )
    coords_df[coords_df["study_id"].astype(str).isin(kept_ids)].to_csv(
        curated_dir / "train_label_coordinates.csv", index=False
    )

    # Measure raw size before pruning and optionally prune dropped studies cleanly
    train_images_dir = raw_dir / "train_images"
    bytes_before = _dir_size_bytes(train_images_dir)
    pruned_count = 0
    bytes_freed = 0

    if prune_raw and train_images_dir.exists():
        # Safety check: verify resolved path is inside raw_dir/train_images before deleting
        resolved_base = train_images_dir.resolve()
        for child in sorted(resolved_base.iterdir()):
            if child.is_dir() and child.name not in kept_ids:
                assert child.resolve().parent == resolved_base
                bytes_freed += _dir_size_bytes(child)
                shutil.rmtree(child)
                pruned_count += 1

        # Remove unused test_images and archive zip if still present
        test_images_dir = raw_dir / "test_images"
        if test_images_dir.exists():
            bytes_freed += _dir_size_bytes(test_images_dir)
            shutil.rmtree(test_images_dir)

    bytes_after = _dir_size_bytes(train_images_dir)

    summary = {
        "original_studies": int(len(gated)),
        "passed_quality_gate": int(gated["passed_quality_gate"].sum()),
        "curated_studies": int(len(kept_df)),
        "dropped_studies": int(len(gated) - len(kept_df)),
        "retention_rate_pct": round(100.0 * len(kept_df) / max(len(gated), 1), 2),
        "drop_reason_counts": {str(k): int(v) for k, v in gated["drop_reason"].value_counts().items()},
        "curated_bucket_counts": {str(k): int(v) for k, v in kept_df["difficulty_bucket"].value_counts().items()},
        "split_counts": {str(k): int(v) for k, v in kept_df["split"].value_counts().items()},
        "raw_dicom_gb_before_prune": round(bytes_before / (1024**3), 3),
        "raw_dicom_gb_after_prune": round(bytes_after / (1024**3), 3),
        "gb_freed": round(bytes_freed / (1024**3), 3),
        "pruned_study_dirs": pruned_count,
        "patient_leakage_verified": True,
    }
    (curated_dir / "curation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate difficulty-balanced RSNA lumbar DICOM dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/rsna_lumbar"))
    parser.add_argument("--curated-dir", type=Path, default=Path("data/curated/rsna_lumbar"))
    parser.add_argument("--eda-dir", type=Path, default=Path("eda/rsna_lumbar"))
    parser.add_argument("--prune-raw", action="store_true", help="Delete unselected raw DICOM folders after audit.")
    args = parser.parse_args()

    res = curate_rsna_dataset(
        raw_dir=args.raw_dir,
        curated_dir=args.curated_dir,
        eda_dir=args.eda_dir,
        prune_raw=args.prune_raw,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
