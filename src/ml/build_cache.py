"""Fast, RAS-canonicalized ML training cache builder for local M4 Pro & Google Colab Pro.

Eliminates DICOM CPU bottlenecks during training while fixing BOTH verified EDA traps:
  1. Sorts Sagittal slices strictly along physical RAS +R (resolving the 35.9% L<->R reversal trap).
  2. Orders Axial slices monotonically Superior->Inferior across all oblique slabs (66.9% multi-stack).
  3. Strips the 13 top-left (0, 0) corner outlier coordinates before caching keypoints & ROI crops.

Outputs (in `data/ml_cache/rsna_lumbar_v1/`):
  - `studies/<study_id>.npz`:
      sag_t2 (9, 256, 256) uint8 | sag_t1 (9, 256, 256) uint8 | ax_t2 (15, 256, 256) uint8
      level_crops_sag_t2 (5, 5, 128, 128) uint8 | level_crops_ax_t2 (5, 5, 128, 128) uint8
      keypoints_sag_t2 (5, 3) float32 | labels (25,) int8
  - `ml_index.parquet`: manifest with splits, labels, and cache paths
  - `rsna_lumbar_v1_colab.zip`: optional 1-file upload archive for Google Drive -> Colab NVMe
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.core.dicom_io import load_dicom_study  # noqa: E402
from src.core.geometry import find_closest_slice, pixel_to_ras, ras_to_pixel  # noqa: E402
from src.core.schema import CanonicalVolume
from src.preprocess.curate import LEVELS, SEVERITY_MAP, TARGET_COLUMNS

N_SAG_SLICES = 9
N_AX_SLICES = 15
IMG_SIZE = 256
CROP_SLICES = 5
CROP_SIZE = 128


def _normalize_u8(arr: np.ndarray) -> np.ndarray:
    """Robust per-volume [P0.5, P99.5] uint8 normalization countering 120-9086 gain drift."""
    flat = arr.ravel()
    step = max(1, flat.size // 65536)
    lo, hi = np.percentile(flat[::step], [0.5, 99.5])
    span = max(float(hi - lo), 1e-3)
    return np.clip((arr - np.float32(lo)) * np.float32(255.0 / span), 0.0, 255.0).astype(np.uint8)


def _resize_u8(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape == (size, size):
        return img
    return np.asarray(Image.fromarray(img, mode="L").resize((size, size), Image.Resampling.BILINEAR))


def _canonical_sagittal_order(vol: CanonicalVolume) -> tuple[np.ndarray, list[int]]:
    """Order sagittal slices monotonically by physical RAS +R (fixes 35.9% L<->R reversal)."""
    x_coords = vol.slice_positions_ras[:, 0]
    order = np.argsort(x_coords)
    return vol.volume[order], [vol.instance_numbers[int(i)] for i in order]


def _sample_stack_u8(vol_arr: np.ndarray, n_out: int, img_size: int) -> np.ndarray:
    """Uniformly sample `n_out` slices across a 3D stack and resize to `(n_out, img_size, img_size)`."""
    if vol_arr.size == 0 or vol_arr.shape[0] == 0:
        return np.zeros((n_out, img_size, img_size), dtype=np.uint8)
    u8 = _normalize_u8(vol_arr)
    idx = np.linspace(0, u8.shape[0] - 1, n_out)
    idx_int = np.clip(np.round(idx).astype(int), 0, u8.shape[0] - 1)
    return np.stack([_resize_u8(u8[i], img_size) for i in idx_int], axis=0)


def _sample_multistack_axial_u8(ax_vols: list[CanonicalVolume], n_out: int, img_size: int) -> np.ndarray:
    """Order all axial slices Superior->Inferior across oblique slabs and sample `n_out` frames."""
    if not ax_vols:
        return np.zeros((n_out, img_size, img_size), dtype=np.uint8)
    slices_with_z: list[tuple[float, np.ndarray]] = []
    for v in ax_vols:
        u8 = _normalize_u8(v.volume)
        for s_i in range(v.shape[0]):
            z_ras = float(v.slice_positions_ras[s_i, 2])
            slices_with_z.append((z_ras, u8[s_i]))
    # Descending Z = Superior (L1/L2) -> Inferior (L5/S1)
    slices_with_z.sort(key=lambda pair: -pair[0])
    idx = np.clip(np.round(np.linspace(0, len(slices_with_z) - 1, n_out)).astype(int), 0, len(slices_with_z) - 1)
    return np.stack([_resize_u8(slices_with_z[int(i)][1], img_size) for i in idx], axis=0)


def _extract_physical_crop_stack(
    vol: CanonicalVolume,
    center_slice: int,
    cy: float,
    cx: float,
    fov_mm: float = 70.0,
    n_slices: int = CROP_SLICES,
    out_size: int = CROP_SIZE,
) -> np.ndarray:
    """Extract a fixed physical-mm FOV 2.5D crop centered at `(center_slice, cy, cx)`."""
    u8 = _normalize_u8(vol.volume)
    n_s, h, w = u8.shape
    dy, dx = max(vol.spacing_mm[1], 1e-3), max(vol.spacing_mm[2], 1e-3)
    half_y = max(int(round((fov_mm / 2.0) / dy)), 16)
    half_x = max(int(round((fov_mm / 2.0) / dx)), 16)

    half_s = n_slices // 2
    crops: list[np.ndarray] = []
    for off in range(-half_s, half_s + 1):
        si = int(np.clip(center_slice + off, 0, n_s - 1))
        y0, y1 = int(round(cy)) - half_y, int(round(cy)) + half_y
        x0, x1 = int(round(cx)) - half_x, int(round(cx)) + half_x
        canvas = np.zeros((2 * half_y, 2 * half_x), dtype=np.uint8)
        sy0, sy1 = max(0, y0), min(h, y1)
        sx0, sx1 = max(0, x0), min(w, x1)
        if sy1 > sy0 and sx1 > sx0:
            canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = u8[si, sy0:sy1, sx0:sx1]
        crops.append(_resize_u8(canvas, out_size))
    return np.stack(crops, axis=0)


def _process_one_study(task: tuple[Any, ...]) -> dict[str, Any]:
    raw_images_str, out_studies_str, study_id, split, desc_items, label_vec, coord_records = task
    study_dir = Path(raw_images_str) / study_id
    out_npz = Path(out_studies_str) / f"{study_id}.npz"

    study = load_dicom_study(
        study_dir=study_dir,
        study_id=study_id,
        series_descriptions=dict(desc_items),
        load_pixels=True,
    )

    sag_t2_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"]
    if not sag_t2_vols:
        sag_t2_vols = study.by_plane("sagittal")
    sag_t1_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence == "T1"]
    ax_vols = study.by_plane("axial")

    # 1. RAS-canonical whole-view 2.5D tensors
    if sag_t2_vols:
        s2_vol = sag_t2_vols[0]
        s2_ordered, s2_insts = _canonical_sagittal_order(s2_vol)
        sag_t2_arr = _sample_stack_u8(s2_ordered, N_SAG_SLICES, IMG_SIZE)
    else:
        s2_vol = None
        s2_insts = []
        sag_t2_arr = np.zeros((N_SAG_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    if sag_t1_vols:
        s1_ordered, _ = _canonical_sagittal_order(sag_t1_vols[0])
        sag_t1_arr = _sample_stack_u8(s1_ordered, N_SAG_SLICES, IMG_SIZE)
    else:
        sag_t1_arr = np.zeros((N_SAG_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    ax_t2_arr = _sample_multistack_axial_u8(ax_vols, N_AX_SLICES, IMG_SIZE)

    # 2. Cleaned keypoints & physical-mm level ROI crops (ready for Iter 03 RSNA 2-Stage SOTA!)
    kp_sag_t2 = np.full((5, 3), -1.0, dtype=np.float32)
    crops_sag_t2 = np.zeros((5, CROP_SLICES, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
    crops_ax_t2 = np.zeros((5, CROP_SLICES, CROP_SIZE, CROP_SIZE), dtype=np.uint8)

    # Filter out top-left (0, 0) click-artifact coordinates caught in EDA
    canal_by_lvl: dict[str, dict[str, Any]] = {}
    for rec in coord_records:
        if rec["condition"] == "Spinal Canal Stenosis":
            lvl_slug = str(rec["level"]).lower().replace("/", "_")
            canal_by_lvl[lvl_slug] = rec

    for l_i, lvl in enumerate(LEVELS):
        rec = canal_by_lvl.get(lvl)
        p_ras: np.ndarray | None = None
        if s2_vol is not None and rec is not None:
            x, y = float(rec["x"]), float(rec["y"])
            x_norm, y_norm = x / max(s2_vol.shape[2], 1), y / max(s2_vol.shape[1], 1)
            if not (x_norm < 0.05 and y_norm < 0.05):
                orig_si = s2_vol.slice_index_for_instance(int(rec["instance_number"]))
                if orig_si is not None:
                    ras_si = s2_insts.index(int(rec["instance_number"])) if int(rec["instance_number"]) in s2_insts else orig_si
                    kp_sag_t2[l_i] = [
                        float(ras_si / max(len(s2_insts) - 1, 1)),
                        float(np.clip(y_norm, 0.0, 1.0)),
                        float(np.clip(x_norm, 0.0, 1.0)),
                    ]
                    crops_sag_t2[l_i] = _extract_physical_crop_stack(s2_vol, orig_si, y, x, fov_mm=70.0)
                    p_ras = pixel_to_ras(s2_vol.affine_ras, float(orig_si), y, x)

        # Fallback anatomical vertical crop if keypoint missing
        if s2_vol is not None and kp_sag_t2[l_i, 0] < 0:
            mid_s = s2_vol.shape[0] // 2
            fy = (0.28 + 0.11 * l_i) * s2_vol.shape[1]
            fx = 0.56 * s2_vol.shape[2]
            crops_sag_t2[l_i] = _extract_physical_crop_stack(s2_vol, mid_s, fy, fx, fov_mm=70.0)
            p_ras = pixel_to_ras(s2_vol.affine_ras, float(mid_s), fy, fx)

        # Exact 3D RAS cross-plane projection into the matching oblique Axial slab!
        if p_ras is not None and ax_vols:
            hit = find_closest_slice(p_ras, ax_vols)
            if hit is not None:
                av = ax_vols[hit[0]]
                proj = ras_to_pixel(av.affine_ras, p_ras)
                crops_ax_t2[l_i] = _extract_physical_crop_stack(
                    av,
                    hit[1],
                    float(np.clip(proj[1], 0, av.shape[1] - 1)),
                    float(np.clip(proj[2], 0, av.shape[2] - 1)),
                    fov_mm=70.0,
                )

    np.savez_compressed(
        out_npz,
        sag_t2=sag_t2_arr,
        sag_t1=sag_t1_arr,
        ax_t2=ax_t2_arr,
        level_crops_sag_t2=crops_sag_t2,
        level_crops_ax_t2=crops_ax_t2,
        keypoints_sag_t2=kp_sag_t2,
        labels=np.asarray(label_vec, dtype=np.int8),
    )

    return {
        "study_id": study_id,
        "split": split,
        "npz_relpath": f"studies/{study_id}.npz",
        "size_kb": round(out_npz.stat().st_size / 1024.0, 1),
        "n_valid_keypoints": int(np.sum(kp_sag_t2[:, 0] >= 0)),
        "has_sag_t2": bool(s2_vol is not None),
        "has_sag_t1": bool(len(sag_t1_vols) > 0),
        "has_ax_t2": bool(len(ax_vols) > 0),
    }


def save_boundary_check_montage(
    cache_dir: Path,
    index_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Save mandatory Stage-4 visual boundary inspection of exact arrays entering ML models."""
    sample_ids = index_df.head(3)["study_id"].astype(str).tolist()
    fig, axes = plt.subplots(len(sample_ids), 5, figsize=(15.0, 3.2 * len(sample_ids)), facecolor="#0E1117", constrained_layout=True)
    if len(sample_ids) == 1:
        axes = np.array([axes])

    titles = ["Sag T2 (Mid RAS)", "Sag T1 (L-Foram RAS)", "Ax T2 (Mid L3/L4)", "L4/L5 Sag Crop (70mm)", "L4/L5 Ax Crop (70mm)"]
    for r_i, stid in enumerate(sample_ids):
        d = np.load(cache_dir / "studies" / f"{stid}.npz")
        imgs = [
            d["sag_t2"][N_SAG_SLICES // 2],
            d["sag_t1"][max(0, int(N_SAG_SLICES * 0.75))],
            d["ax_t2"][N_AX_SLICES // 2],
            d["level_crops_sag_t2"][3, CROP_SLICES // 2],
            d["level_crops_ax_t2"][3, CROP_SLICES // 2],
        ]
        for c_i, im in enumerate(imgs):
            ax = axes[r_i, c_i]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(titles[c_i], color="#F8FAFC", fontsize=10, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"Study {stid}", color="#38BDF8", fontsize=9, fontweight="bold")

    fig.suptitle("Stage-4 Input-at-Boundary Check: Exact Cached uint8 Arrays Entering ML Models", color="#F8FAFC", fontsize=13, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor="#0E1117", bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_ml_cache(
    raw_dir: Path = Path("data/raw/rsna_lumbar"),
    curated_dir: Path = Path("data/curated/rsna_lumbar"),
    cache_dir: Path = Path("data/ml_cache/rsna_lumbar_v1"),
    boundary_fig_path: Path = Path("eda/rsna_lumbar/figures/08_ml_cache_boundary_check.png"),
    make_colab_zip: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Build the complete fast RAS-canonicalized ML cache for all 800 curated studies."""
    studies_dir = cache_dir / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(curated_dir / "curated_manifest.parquet")
    train_df = pd.read_csv(curated_dir / "train.csv")
    series_df = pd.read_csv(curated_dir / "train_series_descriptions.csv")
    coords_df = pd.read_csv(curated_dir / "train_label_coordinates.csv")

    for frame in (manifest, train_df, series_df, coords_df):
        frame["study_id"] = frame["study_id"].astype(str)
    series_df["series_id"] = series_df["series_id"].astype(str)

    merged = manifest[["study_id", "split", "difficulty_bucket", "n_severe", "n_moderate"]].merge(
        train_df, on="study_id", how="inner"
    )
    series_by_study = {
        stid: tuple(sorted(zip(grp["series_id"], grp["series_description"], strict=True)))
        for stid, grp in series_df.groupby("study_id")
    }
    coords_by_study = {
        stid: grp[["series_id", "instance_number", "condition", "level", "x", "y"]].to_dict(orient="records")
        for stid, grp in coords_df.groupby("study_id")
    }

    tasks = []
    raw_images_str = str(raw_dir / "train_images")
    out_studies_str = str(studies_dir)
    for _, row in merged.iterrows():
        stid = str(row["study_id"])
        labels = [int(SEVERITY_MAP[str(row[c])]) if pd.notna(row[c]) else -1 for c in TARGET_COLUMNS]
        tasks.append(
            (
                raw_images_str,
                out_studies_str,
                stid,
                str(row["split"]),
                series_by_study.get(stid, ()),
                labels,
                coords_by_study.get(stid, []),
            )
        )

    n_workers = workers or max(2, min(10, (os.cpu_count() or 4) - 2))
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_process_one_study, tasks, chunksize=4):
            rows.append(res)

    idx_df = pd.DataFrame(rows).merge(merged, on=["study_id", "split"], how="left")
    idx_df.to_parquet(cache_dir / "ml_index.parquet", index=False)

    # Mandatory boundary inspection PNG
    save_boundary_check_montage(cache_dir, idx_df, boundary_fig_path)

    total_mb = round(sum(p.stat().st_size for p in studies_dir.glob("*.npz")) / (1024**2), 1)
    zip_path = cache_dir.parent / "rsna_lumbar_v1_colab.zip"
    zip_mb = 0.0
    if make_colab_zip:
        # ZIP_STORED because .npz files are already zlib-compressed -> ultra-fast zip & unzip!
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(cache_dir / "ml_index.parquet", arcname="rsna_lumbar_v1/ml_index.parquet")
            for p in sorted(studies_dir.glob("*.npz")):
                zf.write(p, arcname=f"rsna_lumbar_v1/studies/{p.name}")
        zip_mb = round(zip_path.stat().st_size / (1024**2), 1)

    summary = {
        "n_studies_cached": int(len(idx_df)),
        "splits": {str(k): int(v) for k, v in idx_df["split"].value_counts().items()},
        "cache_size_mb": total_mb,
        "colab_zip_path": str(zip_path) if make_colab_zip else "",
        "colab_zip_mb": zip_mb,
        "mean_valid_keypoints": round(float(idx_df["n_valid_keypoints"].mean()), 2),
        "boundary_figure": str(boundary_fig_path),
    }
    (cache_dir / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_colab_code_zip(
    repo_root: Path = Path("."),
    out_zip: Path = Path("data/ml_cache/mri_analysis_code.zip"),
) -> dict[str, Any]:
    """Package only clean Python source (`src/` + `pyproject.toml`) for instant Colab upload."""
    root = repo_root.resolve()
    out_path = out_zip.resolve() if out_zip.is_absolute() else (root / out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    if (root / "pyproject.toml").is_file():
        files.append(root / "pyproject.toml")
    for p in sorted((root / "src").rglob("*.py")):
        if "__pycache__" not in p.parts:
            files.append(p)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            rel = f.relative_to(root).as_posix()
            zf.write(f, arcname=f"MRIanalysis/{rel}")

    return {
        "code_zip_path": str(out_path),
        "n_files": len(files),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fast RAS-canonicalized ML cache from curated RSNA DICOMs.")
    parser.add_argument("--no-zip", action="store_true", help="Skip building Colab upload zip archive.")
    parser.add_argument("--code-zip-only", action="store_true", help="Only package clean `src/` code zip for Colab.")
    args = parser.parse_args()
    if args.code_zip_only:
        print(json.dumps(build_colab_code_zip(), indent=2))
        return
    res = build_ml_cache(make_colab_zip=not args.no_zip)
    res["code_bundle"] = build_colab_code_zip()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
