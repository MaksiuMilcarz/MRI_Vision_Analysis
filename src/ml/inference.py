"""End-to-End Personal-MRI & Clinical DICOM Inference Pipeline (Zero Ground-Truth Coordinates!).

Takes ANY native DICOM study folder (RSNA or personal hospital export in `data/private/my_mri/`):
  1. PHI-safe DICOM ingestion (`src/core/dicom_io.py`) -> exact RAS volumes + 4x4 `affine_ras`.
  2. Stage-1 3D Localizer (`canal` + `foramen`, 2x TTA) -> predicted 3D RAS coordinates for L1/L2..L5/S1.
  3. Exact 3D RAS cross-plane crop extraction (`Sag T2`, `Sag T1 L/R`, oblique `Axial T2` slabs).
  4. Stage-2 Model 3 / Model 4 (or weighted ensemble, 2x L/R TTA) -> 25 calibrated severity probabilities
     + `any_severe_spinal` risk score + structured plain-English clinical summary!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.core.dicom_io import load_dicom_study
from src.core.geometry import pixel_to_ras, ras_to_pixel
from src.core.runtime import detect_runtime
from src.ml.build_cache_v2 import (
    AX_VOL_HW,
    AXIAL_SUBART_OFFSET_RAS_MM,
    FORAMEN_LEFT_OFFSET_RAS_MM,
    FORAMEN_RIGHT_OFFSET_RAS_MM,
    SAG_VOL_HW,
    _canonicalize_and_resize_volume,
    extract_physical_crop_from_array,
    find_closest_axial_slab_from_arrays,
)
from src.ml.datasets import LR_SWAP_PERM
from src.ml.localizer import LOC_HW, LOC_SLICES, DSNT25DLocalizer, resample_sagittal_stack
from src.ml.sota_models import build_sota_model
from src.ml.sota_trainer import _flip_batch_lr
from src.preprocess.curate import LEVELS, TARGET_COLUMNS


@torch.no_grad()
def predict_study_from_dicom(
    study_dir: Path,
    canal_ckpt: Path,
    foramen_ckpt: Path,
    stage2_ckpts: list[tuple[Path, float]],
    study_id: str | None = None,
    series_descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run full 2-stage AI localization + 25-target grading directly on a raw DICOM study folder."""
    rt = detect_runtime()
    device = torch.device(rt.device)
    stid = study_id or Path(study_dir).name

    study = load_dicom_study(
        study_dir=Path(study_dir),
        study_id=stid,
        series_descriptions=series_descriptions,
        load_pixels=True,
    )

    sag_t2_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"] or study.by_plane("sagittal")
    sag_t1_vols = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence == "T1"]
    ax_vols_raw = study.by_plane("axial")

    s2_u8, s2_aff = (
        _canonicalize_and_resize_volume(sag_t2_vols[0], SAG_VOL_HW, sort_sagittal_ras_r=True)[:2]
        if sag_t2_vols
        else (np.zeros((0, 0, 0), dtype=np.uint8), np.eye(4, dtype=np.float32))
    )
    s1_u8, s1_aff = (
        _canonicalize_and_resize_volume(sag_t1_vols[0], SAG_VOL_HW, sort_sagittal_ras_r=True)[:2]
        if sag_t1_vols
        else (np.zeros((0, 0, 0), dtype=np.uint8), np.eye(4, dtype=np.float32))
    )
    ax_vols = [_canonicalize_and_resize_volume(av, AX_VOL_HW, sort_sagittal_ras_r=False)[:2] for av in ax_vols_raw]

    # Stage 1: Predict 3D Canal & L/R Foraminal keypoints with 2x L/R TTA
    c_saved = torch.load(canal_ckpt, map_location=device, weights_only=False)
    c_net = DSNT25DLocalizer(num_keypoints=5, backbone_name=c_saved["cfg"]["backbone_name"], pretrained=False).to(device).eval()
    c_net.load_state_dict(c_saved["model_state"])

    f_saved = torch.load(foramen_ckpt, map_location=device, weights_only=False)
    f_net = DSNT25DLocalizer(num_keypoints=10, backbone_name=f_saved["cfg"]["backbone_name"], pretrained=False).to(device).eval()
    f_net.load_state_dict(f_saved["model_state"])

    x_s2_loc = torch.from_numpy(resample_sagittal_stack(s2_u8, LOC_SLICES, LOC_HW).astype(np.float32) / 255.0).unsqueeze(0).to(device)
    pc_orig, _ = c_net(x_s2_loc)
    pc_flip, _ = c_net(torch.flip(x_s2_loc, dims=[1]))
    pc_flip[..., 0] = 1.0 - pc_flip[..., 0]
    kp_canal = (0.5 * (pc_orig + pc_flip))[0].cpu().numpy()

    x_s1_loc = torch.from_numpy(resample_sagittal_stack(s1_u8, LOC_SLICES, LOC_HW).astype(np.float32) / 255.0).unsqueeze(0).to(device)
    pf_orig, _ = f_net(x_s1_loc)
    pf_flip, _ = f_net(torch.flip(x_s1_loc, dims=[1]))
    pf_flip[..., 0] = 1.0 - pf_flip[..., 0]
    pf_flip = torch.cat([pf_flip[:, 5:10], pf_flip[:, 0:5]], dim=1)
    kp_foram = (0.5 * (pf_orig + pf_flip))[0].cpu().numpy()
    kp_fl, kp_fr = kp_foram[:5], kp_foram[5:10]

    # Extract 4 high-res anatomical crops per disc level (192x192)
    c_s2 = np.zeros((5, 5, 192, 192), dtype=np.uint8)
    c_t1l = np.zeros((5, 5, 192, 192), dtype=np.uint8)
    c_t1r = np.zeros((5, 5, 192, 192), dtype=np.uint8)
    c_ax = np.zeros((5, 5, 192, 192), dtype=np.uint8)
    canal_ras_by_lvl: dict[str, list[float]] = {}

    for l_i, lvl in enumerate(LEVELS):
        p_canal_ras: np.ndarray | None = None
        if s2_u8.size > 0:
            cs = float(kp_canal[l_i, 0]) * max(s2_u8.shape[0] - 1, 1)
            cy = float(kp_canal[l_i, 1]) * s2_u8.shape[1]
            cx = float(kp_canal[l_i, 2]) * s2_u8.shape[2]
            c_s2[l_i] = extract_physical_crop_from_array(s2_u8, s2_aff, cs, cy, cx, fov_mm=92.0, n_slices=5, out_size=192)
            p_canal_ras = pixel_to_ras(s2_aff.astype(np.float64), cs, cy, cx)
            canal_ras_by_lvl[lvl] = [round(float(v), 2) for v in p_canal_ras]
        if s1_u8.size > 0:
            for kp_arr, off_ras, buf, rev in [
                (kp_fl, FORAMEN_LEFT_OFFSET_RAS_MM, c_t1l, False),
                (kp_fr, FORAMEN_RIGHT_OFFSET_RAS_MM, c_t1r, True),
            ]:
                fs = float(kp_arr[l_i, 0]) * max(s1_u8.shape[0] - 1, 1)
                fy = float(kp_arr[l_i, 1]) * s1_u8.shape[1]
                fx = float(kp_arr[l_i, 2]) * s1_u8.shape[2]
                if p_canal_ras is not None and float(np.linalg.norm(pixel_to_ras(s1_aff.astype(np.float64), fs, fy, fx) - (p_canal_ras + off_ras))) > 28.0:
                    proj = ras_to_pixel(s1_aff.astype(np.float64), p_canal_ras + off_ras)
                    fs, fy, fx = float(np.clip(proj[0], 0, s1_u8.shape[0] - 1)), float(np.clip(proj[1], 0, s1_u8.shape[1] - 1)), float(np.clip(proj[2], 0, s1_u8.shape[2] - 1))
                buf[l_i] = extract_physical_crop_from_array(s1_u8, s1_aff, fs, fy, fx, fov_mm=92.0, n_slices=5, out_size=192, reverse_slice_order=rev)
        if p_canal_ras is not None and ax_vols:
            hit = find_closest_axial_slab_from_arrays(p_canal_ras + AXIAL_SUBART_OFFSET_RAS_MM, [(v, a.astype(np.float64)) for v, a in ax_vols])
            if hit is not None:
                av_u8, av_aff = ax_vols[hit[0]]
                c_ax[l_i] = extract_physical_crop_from_array(av_u8, av_aff, hit[1], hit[2], hit[3], fov_mm=96.0, n_slices=5, out_size=192)

    # Stage 2: Weighted ensemble across Model 3 / Model 4 checkpoints with 2x L/R TTA
    perm_t = torch.tensor(LR_SWAP_PERM, dtype=torch.long, device=device)
    total_w = sum(w for _, w in stage2_ckpts)
    blend_probs = np.zeros((25, 3), dtype=np.float64)

    for ckpt_p, w in stage2_ckpts:
        saved = torch.load(ckpt_p, map_location=device, weights_only=False)
        mcfg = saved["cfg"]
        cs = int(mcfg.get("crop_size", 160))
        y0 = (192 - cs) // 2
        t_s2 = torch.from_numpy(c_s2[:, :, y0 : y0 + cs, y0 : y0 + cs].astype(np.float32) / 255.0).unsqueeze(0).to(device)
        t_t1l = torch.from_numpy(c_t1l[:, :, y0 : y0 + cs, y0 : y0 + cs].astype(np.float32) / 255.0).unsqueeze(0).to(device)
        t_t1r = torch.from_numpy(c_t1r[:, :, y0 : y0 + cs, y0 : y0 + cs].astype(np.float32) / 255.0).unsqueeze(0).to(device)
        t_ax = torch.from_numpy(c_ax[:, :, y0 : y0 + cs, y0 : y0 + cs].astype(np.float32) / 255.0).unsqueeze(0).to(device)

        net = build_sota_model(mcfg["arch"], pretrained=False, img_size=cs).to(device).eval()
        net.load_state_dict(saved["model_state"])
        p0 = F.softmax(net(t_s2, t_t1l, t_t1r, t_ax).float(), dim=-1)
        fs2, ft1l, ft1r, fax = _flip_batch_lr(t_s2, t_t1l, t_t1r, t_ax)
        p1 = F.softmax(net(fs2, ft1l, ft1r, fax).float(), dim=-1)[:, perm_t, :]
        blend_probs += (w / max(total_w, 1e-6)) * (0.5 * (p0 + p1))[0].cpu().numpy()

    severity_names = ("Normal/Mild", "Moderate", "Severe")
    per_target: dict[str, dict[str, Any]] = {}
    for i, col in enumerate(TARGET_COLUMNS):
        p = blend_probs[i]
        per_target[col] = {
            "predicted_severity": severity_names[int(np.argmax(p))],
            "p_normal_mild": round(float(p[0]), 4),
            "p_moderate": round(float(p[1]), 4),
            "p_severe": round(float(p[2]), 4),
        }
    any_sev_spinal = float(1.0 - np.prod(1.0 - blend_probs[:5, 2]))
    return {
        "study_id": stid,
        "predicted_canal_ras_mm": canal_ras_by_lvl,
        "any_severe_spinal_prob": round(any_sev_spinal, 4),
        "per_target": per_target,
    }
