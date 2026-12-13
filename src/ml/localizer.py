"""Stage 1 — Physics-Guided 2.5D DSNT Localizer for 3D Lumbar Discs & Neural Foramina.

Predicts 15 anatomical 3D keypoints purely from RAS-canonical Sagittal MRI stacks (zero GT coords at val/test):
  - `mode="canal"`   (Sag T2, 15 slices -> 5 Spinal Canal centers L1/L2..L5/S1)
  - `mode="foramen"` (Sag T1, 15 slices -> 5 Left + 5 Right Neural Foramina L1/L2..L5/S1)

Uses a pretrained `timm` FPN + Differentiable Spatial Soft-Argmax (DSNT) + spatial-attention-pooled
15-slice intensity profile for exact depth (`s_norm`) prediction and monotonic S->I spine ordering.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.core.geometry import pixel_to_ras
from src.core.runtime import detect_runtime
from src.ml.build_cache_v2 import decode_jpeg_frames, extract_4view_level_crops_from_study_npz

LOC_SLICES = 15
LOC_HW = 256


def resample_sagittal_stack(vol_u8: np.ndarray, n_out: int = LOC_SLICES, hw: int = LOC_HW) -> np.ndarray:
    """Resample an RAS-ordered Sagittal volume `(S, H, W) uint8` to `(n_out, hw, hw) uint8`."""
    if vol_u8.ndim != 3 or vol_u8.shape[0] == 0:
        return np.zeros((n_out, hw, hw), dtype=np.uint8)
    idx = np.clip(np.round(np.linspace(0, vol_u8.shape[0] - 1, n_out)).astype(int), 0, vol_u8.shape[0] - 1)
    frames = []
    for i in idx:
        im = vol_u8[int(i)]
        if im.shape != (hw, hw):
            im = np.asarray(Image.fromarray(im, mode="L").resize((hw, hw), Image.Resampling.BILINEAR))
        frames.append(im)
    return np.stack(frames, axis=0)


class DSNT25DLocalizer(nn.Module):
    """2.5D FPN + Differentiable Spatial Soft-Argmax (DSNT) 3D keypoint localizer."""

    def __init__(
        self,
        num_keypoints: int = 5,
        in_slices: int = LOC_SLICES,
        backbone_name: str = "resnet34d",
        pretrained: bool = True,
        fpn_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.in_slices = in_slices
        self.stem_adapt = nn.Sequential(
            nn.Conv2d(in_slices, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
        )
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        chs = list(self.encoder.feature_info.channels())
        self.lat4 = nn.Conv2d(chs[3], fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(chs[2], fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(chs[1], fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(chs[0], fpn_dim, kernel_size=1)
        self.smooth = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(fpn_dim, num_keypoints, kernel_size=1)
        # Depth head combines FPN features + raw 15-slice intensity profile pooled at each keypoint!
        self.depth_head = nn.Sequential(
            nn.Linear(fpn_dim + in_slices, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: `x (B, S, H, W) -> (coords (B, K, 3) [s, y, x] in [0,1], hm_logits (B, K, Gh, Gw))`."""
        x3 = self.stem_adapt(x)
        c1, c2, c3, c4 = self.encoder(x3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.smooth(p1)  # (B, fpn_dim, Gh, Gw)

        b, _, gh, gw = feat.shape
        hm_logits = self.hm_head(feat)  # (B, K, Gh, Gw)
        hm_probs = F.softmax(hm_logits.flatten(2), dim=-1).view(b, self.num_keypoints, gh, gw)

        gy = torch.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh, device=x.device, dtype=hm_probs.dtype)
        gx = torch.linspace(0.5 / gw, 1.0 - 0.5 / gw, gw, device=x.device, dtype=hm_probs.dtype)
        y_coord = (hm_probs.sum(dim=3) * gy.view(1, 1, gh)).sum(dim=2)
        x_coord = (hm_probs.sum(dim=2) * gx.view(1, 1, gw)).sum(dim=2)

        # Attention-pool FPN features + downsampled 15-slice raw profile right at each predicted (y, x)!
        x_low = F.interpolate(x, size=(gh, gw), mode="bilinear", align_corners=False)
        kp_feat = torch.einsum("bkhw,bchw->bkc", hm_probs, feat)
        kp_prof = torch.einsum("bkhw,bshw->bks", hm_probs, x_low)
        s_coord = torch.sigmoid(self.depth_head(torch.cat([kp_feat, kp_prof], dim=-1))).squeeze(-1)

        coords = torch.stack([s_coord, y_coord, x_coord], dim=-1)  # (B, K, 3)
        return coords, hm_logits


class KeypointDSNTLoss(nn.Module):
    """Smooth-L1 3D coordinate loss + 2D Gaussian KL heatmap loss + monotonic spine ordering."""

    def __init__(self, hm_kl_weight: float = 0.20, order_weight: float = 0.50, sigma: float = 2.0) -> None:
        super().__init__()
        self.hm_kl_weight = float(hm_kl_weight)
        self.order_weight = float(order_weight)
        self.sigma = float(sigma)

    def forward(
        self,
        pred_coords: torch.Tensor,
        hm_logits: torch.Tensor,
        gt_coords: torch.Tensor,
    ) -> torch.Tensor:
        valid = gt_coords[..., 0] >= 0.0  # (B, K)
        if not torch.any(valid):
            return pred_coords.sum() * 0.0

        # 1. Masked Smooth-L1 on (s_norm, y_norm, x_norm)
        diff_loss = F.smooth_l1_loss(pred_coords[valid], gt_coords[valid], beta=0.02)

        # 2. Gaussian 2D Heatmap KL divergence (accelerates spatial lock-on!)
        b, k, gh, gw = hm_logits.shape
        gy = torch.linspace(0.5 / gh, 1.0 - 0.5 / gh, gh, device=hm_logits.device, dtype=hm_logits.dtype)
        gx = torch.linspace(0.5 / gw, 1.0 - 0.5 / gw, gw, device=hm_logits.device, dtype=hm_logits.dtype)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")  # (Gh, Gw)

        gt_y = gt_coords[..., 1].clamp(0.0, 1.0).view(b, k, 1, 1)
        gt_x = gt_coords[..., 2].clamp(0.0, 1.0).view(b, k, 1, 1)
        sig_y, sig_x = self.sigma / gh, self.sigma / gw
        target_hm = torch.exp(-0.5 * (((yy - gt_y) / sig_y) ** 2 + ((xx - gt_x) / sig_x) ** 2))
        target_hm = target_hm / target_hm.flatten(2).sum(dim=-1, keepdim=True).clamp_min(1e-8).view(b, k, 1, 1)

        log_p = F.log_softmax(hm_logits.flatten(2), dim=-1)
        tgt_flat = target_hm.flatten(2)
        kl_per_kp = F.kl_div(log_p, tgt_flat, reduction="none").sum(dim=-1)  # (B, K)
        kl_loss = kl_per_kp[valid].mean()

        # 3. Monotonic Superior -> Inferior lumbar ordering (L1/L2 < L2/L3 < ... < L5/S1)
        order_pen = torch.tensor(0.0, device=pred_coords.device, dtype=pred_coords.dtype)
        n_chains = k // 5
        for c in range(n_chains):
            ys = pred_coords[:, c * 5 : (c + 1) * 5, 1]
            order_pen = order_pen + F.relu(ys[:, :-1] - ys[:, 1:] + 0.04).mean()
        if n_chains > 0:
            order_pen = order_pen / n_chains

        return diff_loss + self.hm_kl_weight * kl_loss + self.order_weight * order_pen


class SagittalKeypointDataset(Dataset[dict[str, Any]]):
    """Fast RAM-cached Sagittal keypoint dataset with physics-exact shift & L<->R slice symmetry."""

    def __init__(
        self,
        v2_cache_dir: Path,
        split: str,
        mode: str = "canal",  # "canal" (Sag T2, 5 kps) | "foramen" (Sag T1, 10 kps)
        augment: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        assert mode in ("canal", "foramen")
        self.v2_cache_dir = Path(v2_cache_dir)
        self.split = split
        self.mode = mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        idx_df = pd.read_parquet(self.v2_cache_dir / "ml_index.parquet")
        sub = idx_df[idx_df["split"] == split].sort_values("study_id").reset_index(drop=True)
        if max_samples is not None:
            sub = sub.iloc[:max_samples].reset_index(drop=True)

        self.study_ids: list[str] = sub["study_id"].astype(str).tolist()
        self.paths: list[Path] = [self.v2_cache_dir / str(p) for p in sub["npz_relpath"]]

        # Preload resampled (15, 256, 256) uint8 stacks + affines + keypoints into RAM (~520 MB for 560 train)
        self._items: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]] = []
        for p in self.paths:
            with np.load(p, allow_pickle=True) as d:
                if mode == "canal":
                    vol_u8 = decode_jpeg_frames(d["s2_jpg"])
                    aff = d["s2_aff"].astype(np.float32)
                    kp = d["kp_canal_s2"].astype(np.float32)
                else:
                    vol_u8 = decode_jpeg_frames(d["s1_jpg"])
                    aff = d["s1_aff"].astype(np.float32)
                    kp = np.concatenate([d["kp_foram_l_s1"], d["kp_foram_r_s1"]], axis=0).astype(np.float32)
                orig_shape = tuple(int(x) for x in vol_u8.shape) if vol_u8.ndim == 3 else (0, 0, 0)
                stack = resample_sagittal_stack(vol_u8, LOC_SLICES, LOC_HW)
                self._items.append((stack, kp, aff, orig_shape))

    def __len__(self) -> int:
        return len(self.study_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        stack_u8, kp_orig, aff, orig_shape = self._items[idx]
        x = stack_u8.astype(np.float32) * (1.0 / 255.0)
        kp = kp_orig.copy()

        if self.augment:
            # 1. Brightness/contrast jitter
            if self.rng.random() < 0.7:
                gain = float(self.rng.uniform(0.85, 1.18))
                bias = float(self.rng.uniform(-0.08, 0.08))
                x = np.clip((x - 0.5) * gain + 0.5 + bias, 0.0, 1.0)
            # 2. Exact zero-padded 2D shift keeping ground-truth (y, x) exact!
            if self.rng.random() < 0.75:
                dy_px = int(self.rng.integers(-18, 19))
                dx_px = int(self.rng.integers(-18, 19))
                shifted = np.zeros_like(x)
                y_src0, y_src1 = max(0, -dy_px), min(LOC_HW, LOC_HW - dy_px)
                x_src0, x_src1 = max(0, -dx_px), min(LOC_HW, LOC_HW - dx_px)
                shifted[:, y_src0 + dy_px : y_src1 + dy_px, x_src0 + dx_px : x_src1 + dx_px] = x[:, y_src0:y_src1, x_src0:x_src1]
                x = shifted
                valid = kp[:, 0] >= 0
                kp[valid, 1] = np.clip(kp[valid, 1] + dy_px / float(LOC_HW), 0.0, 1.0)
                kp[valid, 2] = np.clip(kp[valid, 2] + dx_px / float(LOC_HW), 0.0, 1.0)
            # 3. Exact Left <-> Right slice reversal (+R <-> -R)!
            if self.rng.random() < 0.5:
                x = x[::-1].copy()
                valid = kp[:, 0] >= 0
                kp[valid, 0] = 1.0 - kp[valid, 0]
                if self.mode == "foramen":
                    kp = np.concatenate([kp[5:10], kp[0:5]], axis=0)

        return {
            "study_id": self.study_ids[idx],
            "image": torch.from_numpy(x),
            "keypoints": torch.from_numpy(kp),
            "affine_ras": torch.from_numpy(aff),
            "orig_shape": torch.tensor(orig_shape, dtype=torch.int64),
        }


@torch.no_grad()
def evaluate_localizer_mm(
    model: DSNT25DLocalizer,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    mode: str = "canal",
    use_tta: bool = True,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Evaluate exact 3D RAS localization error (mm) on frozen `val` & return predicted keypoints."""
    model.eval()
    errs_3d: list[float] = []
    errs_2d: list[float] = []
    errs_s: list[float] = []
    errs_l5s1: list[float] = []
    preds_by_study: dict[str, np.ndarray] = {}

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            p_orig, _ = model(imgs)
            p_pred = p_orig.float()
            if use_tta:
                p_flip, _ = model(torch.flip(imgs, dims=[1]))
                p_flip = p_flip.float()
                p_flip[..., 0] = 1.0 - p_flip[..., 0]
                if mode == "foramen":
                    p_flip = torch.cat([p_flip[:, 5:10], p_flip[:, 0:5]], dim=1)
                p_pred = 0.5 * (p_pred + p_flip)

        pred_np = p_pred.cpu().numpy()
        gt_np = batch["keypoints"].numpy()
        aff_np = batch["affine_ras"].numpy()
        shp_np = batch["orig_shape"].numpy()

        for i, stid in enumerate(batch["study_id"]):
            preds_by_study[str(stid)] = pred_np[i]
            n_s, h, w = int(shp_np[i, 0]), int(shp_np[i, 1]), int(shp_np[i, 2])
            if n_s <= 0:
                continue
            aff = aff_np[i].astype(np.float64)
            for k in range(pred_np.shape[1]):
                if gt_np[i, k, 0] < 0:
                    continue
                ps, py, px = pred_np[i, k, 0] * max(n_s - 1, 1), pred_np[i, k, 1] * h, pred_np[i, k, 2] * w
                gs, gy, gx = gt_np[i, k, 0] * max(n_s - 1, 1), gt_np[i, k, 1] * h, gt_np[i, k, 2] * w
                p_ras = pixel_to_ras(aff, ps, py, px)
                g_ras = pixel_to_ras(aff, gs, gy, gx)
                e3 = float(np.linalg.norm(p_ras - g_ras))
                # 2D in-plane error (holding slice fixed at gt) & slice-depth error
                p_ras_2d = pixel_to_ras(aff, gs, py, px)
                e2 = float(np.linalg.norm(p_ras_2d - g_ras))
                es = abs(ps - gs) * float(np.linalg.norm(aff[:3, 0]))
                errs_3d.append(e3)
                errs_2d.append(e2)
                errs_s.append(es)
                if k % 5 == 4:
                    errs_l5s1.append(e3)

    a3 = np.asarray(errs_3d, dtype=np.float64) if errs_3d else np.array([0.0])
    a2 = np.asarray(errs_2d, dtype=np.float64) if errs_2d else np.array([0.0])
    as_ = np.asarray(errs_s, dtype=np.float64) if errs_s else np.array([0.0])
    al5 = np.asarray(errs_l5s1, dtype=np.float64) if errs_l5s1 else np.array([0.0])
    metrics = {
        "mean_3d_mm": round(float(np.mean(a3)), 2),
        "median_3d_mm": round(float(np.median(a3)), 2),
        "mean_2d_mm": round(float(np.mean(a2)), 2),
        "mean_slice_mm": round(float(np.mean(as_)), 2),
        "l5_s1_3d_mm": round(float(np.mean(al5)), 2),
        "pct_within_10mm": round(float(100.0 * np.mean(a3 <= 10.0)), 1),
        "pct_within_15mm": round(float(100.0 * np.mean(a3 <= 15.0)), 1),
    }
    return metrics, preds_by_study


@dataclass
class LocalizerConfig:
    mode: str = "canal"  # "canal" | "foramen"
    backbone_name: str = "resnet34d"
    v2_cache_dir: str = "data/ml_cache/rsna_lumbar_v2"
    checkpoint_dir: str = "experiments/checkpoints/stage1_localizer"
    epochs: int = 35
    batch_size: int = 16
    lr: float = 4e-4
    weight_decay: float = 1e-2
    pretrained: bool = True
    seed: int = 42
    resume: bool = True


def train_localizer(cfg: LocalizerConfig) -> tuple[DSNT25DLocalizer, dict[str, float]]:
    """Train Stage-1 3D keypoint localizer strictly on `train` (560) & evaluate mm error on `val` (120)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rt = detect_runtime()
    device = torch.device(rt.device)
    amp_dtype = getattr(torch, rt.amp_dtype, torch.float32)
    use_amp = device.type == "cuda" and rt.amp_dtype in ("float16", "bfloat16")
    use_scaler = device.type == "cuda" and rt.amp_dtype == "float16"

    cache_p = Path(cfg.v2_cache_dir)
    tr_ds = SagittalKeypointDataset(cache_p, "train", mode=cfg.mode, augment=True, seed=cfg.seed)
    va_ds = SagittalKeypointDataset(cache_p, "val", mode=cfg.mode, augment=False, seed=cfg.seed)
    assert set(tr_ds.study_ids).isdisjoint(set(va_ds.study_ids)), "Patient leakage in Stage 1!"

    workers = 0 if device.type != "cuda" else rt.recommended_num_workers
    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=workers, pin_memory=rt.pin_memory)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=workers, pin_memory=rt.pin_memory)

    n_kp = 5 if cfg.mode == "canal" else 10
    model = DSNT25DLocalizer(num_keypoints=n_kp, backbone_name=cfg.backbone_name, pretrained=cfg.pretrained).to(device)
    loss_fn = KeypointDSNTLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_p = ckpt_dir / "checkpoint_last.pt"
    best_p = ckpt_dir / "checkpoint_best.pt"

    start_ep = 1
    best_mm = float("inf")
    best_metrics: dict[str, float] = {}

    if cfg.resume and last_p.is_file():
        s = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(s["model_state"])
        opt.load_state_dict(s["optimizer_state"])
        sched.load_state_dict(s["scheduler_state"])
        start_ep = int(s["epoch"]) + 1
        best_mm = float(s["best_mm"])
        best_metrics = dict(s.get("best_metrics", {}))
        print(f"[Stage1-{cfg.mode} RESUME] Epoch {start_ep}/{cfg.epochs} (best_3d={best_mm:.2f} mm)", flush=True)

    for ep in range(start_ep, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tr_loss = 0.0
        nb = 0
        for batch in tr_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            kps = batch["keypoints"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred_c, hm_l = model(imgs)
                loss = loss_fn(pred_c, hm_l, kps)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            tr_loss += float(loss.item())
            nb += 1
        sched.step()
        ep_s = time.perf_counter() - t0

        val_m, _ = evaluate_localizer_mm(model, va_loader, device, use_amp, amp_dtype, mode=cfg.mode, use_tta=True)
        improved = val_m["mean_3d_mm"] < best_mm
        if improved:
            best_mm = val_m["mean_3d_mm"]
            best_metrics = val_m
            tmp = best_p.with_suffix(".pt.tmp")
            torch.save({"epoch": ep, "cfg": asdict(cfg), "metrics": val_m, "model_state": model.state_dict()}, tmp)
            tmp.replace(best_p)

        tmp_l = last_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": ep,
                "best_mm": best_mm,
                "best_metrics": best_metrics,
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": sched.state_dict(),
            },
            tmp_l,
        )
        tmp_l.replace(last_p)
        mark = " ★ BEST" if improved else ""
        if ep == 1 or ep % 5 == 0 or improved or ep == cfg.epochs:
            print(
                f"[Stage1-{cfg.mode} Ep {ep:02d}/{cfg.epochs}] loss={tr_loss/max(nb,1):.4f} | "
                f"val_3d={val_m['mean_3d_mm']:.2f}mm (med={val_m['median_3d_mm']:.2f}mm, L5/S1={val_m['l5_s1_3d_mm']:.2f}mm, "
                f"<=10mm={val_m['pct_within_10mm']:.1f}%) | {ep_s:.1f}s{mark}",
                flush=True,
            )

    if best_p.is_file():
        saved = torch.load(best_p, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        best_metrics = saved["metrics"]
    (ckpt_dir / "val_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
    return model, best_metrics


def build_stage2_crop_cache(
    v2_cache_dir: Path,
    stage2_out_dir: Path,
    canal_model: DSNT25DLocalizer,
    foramen_model: DSNT25DLocalizer,
    use_gt_for_train: bool = True,
    fov_sag_mm: float = 92.0,
    fov_ax_mm: float = 96.0,
    out_size: int = 192,
) -> dict[str, Any]:
    """Generate zero-leakage Stage-2 4-view ROI crops (`val` & `test` 100% from Stage-1 predictions!)."""
    rt = detect_runtime()
    device = torch.device(rt.device)
    amp_dtype = getattr(torch, rt.amp_dtype, torch.float32)
    use_amp = device.type == "cuda" and rt.amp_dtype in ("float16", "bfloat16")

    v2_dir = Path(v2_cache_dir)
    out_dir = Path(stage2_out_dir)
    crops_dir = out_dir / "studies"
    crops_dir.mkdir(parents=True, exist_ok=True)
    idx_df = pd.read_parquet(v2_dir / "ml_index.parquet")

    # Predict Stage-1 keypoints with 2x L/R TTA for all splits (val & test strictly use predicted!)
    pred_canal: dict[str, np.ndarray] = {}
    pred_foram: dict[str, np.ndarray] = {}
    val_summary: dict[str, Any] = {}

    for sp in ("train", "val", "test"):
        ds_c = SagittalKeypointDataset(v2_dir, sp, mode="canal", augment=False)
        ds_f = SagittalKeypointDataset(v2_dir, sp, mode="foramen", augment=False)
        lc = DataLoader(ds_c, batch_size=16, shuffle=False, num_workers=0)
        lf = DataLoader(ds_f, batch_size=16, shuffle=False, num_workers=0)
        mc, pc = evaluate_localizer_mm(canal_model, lc, device, use_amp, amp_dtype, mode="canal", use_tta=True)
        mf, pf = evaluate_localizer_mm(foramen_model, lf, device, use_amp, amp_dtype, mode="foramen", use_tta=True)
        pred_canal.update(pc)
        pred_foram.update(pf)
        if sp == "val":
            val_summary["canal_val"] = mc
            val_summary["foramen_val"] = mf

    def _crop_one(row_tup: tuple[str, str, str]) -> dict[str, Any]:
        stid, split, rel = row_tup
        npz_in = v2_dir / rel
        if split == "train" and use_gt_for_train:
            with np.load(npz_in, allow_pickle=True) as d:
                kc = d["kp_canal_s2"].astype(np.float32)
                kfl = d["kp_foram_l_s1"].astype(np.float32)
                kfr = d["kp_foram_r_s1"].astype(np.float32)
            # Fill any missing GT train keypoints with Stage-1 prediction
            pc_s = pred_canal[stid]
            pf_s = pred_foram[stid]
            kc = np.where(kc[:, :1] >= 0, kc, pc_s)
            kfl = np.where(kfl[:, :1] >= 0, kfl, pf_s[:5])
            kfr = np.where(kfr[:, :1] >= 0, kfr, pf_s[5:10])
        else:
            # STRICT ZERO-LEAKAGE: 100% Stage-1 predicted keypoints on val & test!
            kc = pred_canal[stid]
            kfl = pred_foram[stid][:5]
            kfr = pred_foram[stid][5:10]

        crops = extract_4view_level_crops_from_study_npz(
            npz_in, kc, kfl, kfr, fov_sag_mm=fov_sag_mm, fov_ax_mm=fov_ax_mm, out_size=out_size
        )
        out_p = crops_dir / f"{stid}.npz"
        np.savez(out_p, **crops)
        return {"study_id": stid, "split": split, "npz_relpath": f"studies/{stid}.npz"}

    work = [(str(r.study_id), str(r.split), str(r.npz_relpath)) for r in idx_df.itertuples(index=False)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(8, max(2, rt.cpu_cores))) as pool:
        out_rows = list(pool.map(_crop_one, work))
    dt = time.perf_counter() - t0

    pd.DataFrame(out_rows).to_parquet(out_dir / "stage2_index.parquet", index=False)
    val_summary["n_studies"] = len(out_rows)
    val_summary["crop_extract_sec"] = round(dt, 1)
    val_summary["val_uses_predicted_only"] = True
    (out_dir / "stage1_summary.json").write_text(json.dumps(val_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage1 -> Stage2 Crops] Extracted {len(out_rows)} 4-view studies in {dt:.1f}s -> {out_dir}", flush=True)
    return val_summary


def run_localizer_overfit_check(v2_cache_dir: Path, steps: int = 40) -> dict[str, float]:
    """Mandatory Stage-4 sanity gate: prove Stage-1 DSNT localizer overfits 1 small batch."""
    torch.manual_seed(42)
    rt = detect_runtime()
    device = torch.device(rt.device)
    ds = SagittalKeypointDataset(v2_cache_dir, split="train", mode="canal", augment=False, max_samples=4)
    batch = next(iter(DataLoader(ds, batch_size=min(4, len(ds)), shuffle=False)))
    imgs = batch["image"].to(device)
    kps = batch["keypoints"].to(device)

    model = DSNT25DLocalizer(num_keypoints=5, pretrained=False).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = KeypointDSNTLoss()

    init_l, final_l = 0.0, 0.0
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        pc, hm = model(imgs)
        loss = loss_fn(pc, hm, kps)
        if s == 0:
            init_l = float(loss.item())
        loss.backward()
        opt.step()
        final_l = float(loss.item())
    return {"initial_loss": round(init_l, 4), "final_loss": round(final_l, 4), "steps": float(steps)}
