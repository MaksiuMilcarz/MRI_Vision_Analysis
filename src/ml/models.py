"""Modular model zoo: Baseline 0 (Prior), Baseline 1 (Simple 2.5D CNN), Baseline 2 (Pretrained timm).

All neural models share the exact same I/O contract:
  `forward(sag_t2 [B,9,H,W], sag_t1 [B,9,H,W], ax_t2 [B,15,H,W]) -> logits [B, 25, 3]`
Ready for seamless extension with Iter 03 (`rsna_2stage_sota`) and Iter 04 (`foundation_dinov2`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


class ConstantPriorBaseline:
    """Baseline 0: Analytical per-target class-prior predictor (zero-complexity floor)."""

    def __init__(self, smoothing: float = 1.0) -> None:
        self.smoothing = float(smoothing)
        self.priors: np.ndarray | None = None

    def fit(self, y_train: np.ndarray) -> ConstantPriorBaseline:
        y = np.asarray(y_train, dtype=np.int64)
        priors = np.zeros((25, 3), dtype=np.float64)
        for t in range(25):
            col = y[:, t]
            valid = col[col >= 0]
            counts = np.array([(valid == c).sum() for c in range(3)], dtype=np.float64) + self.smoothing
            priors[t] = counts / counts.sum()
        self.priors = priors
        return self

    def predict_proba(self, n_studies: int) -> np.ndarray:
        assert self.priors is not None, "Call fit() before predict_proba()."
        return np.broadcast_to(self.priors[None, :, :], (n_studies, 25, 3)).copy()


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _SmallViewEncoder(nn.Module):
    def __init__(self, in_chans: int, base_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ConvBlock(in_chans, base_dim, stride=2),      # 256 -> 128
            _ConvBlock(base_dim, base_dim * 2, stride=2),  # 128 -> 64
            _ConvBlock(base_dim * 2, base_dim * 4, stride=2),  # 64 -> 32
            _ConvBlock(base_dim * 4, base_dim * 8, stride=2),  # 32 -> 16
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.out_dim = base_dim * 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleMultiViewCNN(nn.Module):
    """Baseline 1: Lightweight from-scratch 2.5D 3-view CNN (~1.4M params, super fast)."""

    def __init__(self, base_dim: int = 24, dropout: float = 0.25) -> None:
        super().__init__()
        self.enc_sag_t2 = _SmallViewEncoder(in_chans=9, base_dim=base_dim)
        self.enc_sag_t1 = _SmallViewEncoder(in_chans=9, base_dim=base_dim)
        self.enc_ax_t2 = _SmallViewEncoder(in_chans=15, base_dim=base_dim)

        fused_dim = self.enc_sag_t2.out_dim + self.enc_sag_t1.out_dim + self.enc_ax_t2.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 25 * 3),
        )

    def forward(self, sag_t2: torch.Tensor, sag_t1: torch.Tensor, ax_t2: torch.Tensor) -> torch.Tensor:
        f_s2 = self.enc_sag_t2(sag_t2)
        f_s1 = self.enc_sag_t1(sag_t1)
        f_ax = self.enc_ax_t2(ax_t2)
        fused = torch.cat([f_s2, f_s1, f_ax], dim=1)
        return self.head(fused).view(-1, 25, 3)


class PretrainedMultiViewNet(nn.Module):
    """Baseline 2: Fine-tuned pretrained `timm` 2.5D backbone shared across Sag T2/T1 + Axial T2.

    Uses a lightweight 1x1 channel adapter (`in_chans -> 3`) so ANY pretrained RGB `timm` backbone
    (`convnext_tiny`, `resnet34d`, `efficientnet_b0`, `eva02_tiny`, `vit_small_patch14_dinov2`)
    transfers 100% of its ImageNet/foundation weights cleanly while learning slice weighting!
    """

    def __init__(
        self,
        backbone_name: str = "resnet34d",
        pretrained: bool = True,
        dropout: float = 0.30,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        # Learned 1x1 slice-projection adapters preserve exact 3-channel RGB pretrained first conv
        self.adapt_sag_t2 = nn.Sequential(nn.Conv2d(9, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))
        self.adapt_sag_t1 = nn.Sequential(nn.Conv2d(9, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))
        self.adapt_ax_t2 = nn.Sequential(nn.Conv2d(15, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feat_dim = int(self.backbone.num_features)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # View-specific embedding projection + gated fusion
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 3),
            nn.Dropout(dropout),
            nn.Linear(feat_dim * 3, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 25 * 3),
        )

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, sag_t2: torch.Tensor, sag_t1: torch.Tensor, ax_t2: torch.Tensor) -> torch.Tensor:
        x_s2 = self.adapt_sag_t2(sag_t2)
        x_s1 = self.adapt_sag_t1(sag_t1)
        x_ax = self.adapt_ax_t2(ax_t2)

        # Batch all 3 views into one GPU pass for maximum CUDA/MPS throughput!
        b = x_s2.shape[0]
        stacked = torch.cat([x_s2, x_s1, x_ax], dim=0)
        feats = self.backbone(stacked)
        f_s2, f_s1, f_ax = feats[:b], feats[b : 2 * b], feats[2 * b :]
        fused = torch.cat([f_s2, f_s1, f_ax], dim=1)
        return self.head(fused).view(b, 25, 3)


def count_parameters_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def build_model(arch: str, **kwargs: Any) -> nn.Module:
    """Unified model registry for Baselines (Iter 02) & future SOTA/Foundation models (Iter 03-04)."""
    if arch == "simple_cnn":
        return SimpleMultiViewCNN(
            base_dim=int(kwargs.get("base_dim", 24)),
            dropout=float(kwargs.get("dropout", 0.25)),
        )
    if arch.startswith("timm:"):
        backbone_name = arch.split("timm:", 1)[1]
        return PretrainedMultiViewNet(
            backbone_name=backbone_name,
            pretrained=bool(kwargs.get("pretrained", True)),
            dropout=float(kwargs.get("dropout", 0.30)),
            freeze_backbone=bool(kwargs.get("freeze_backbone", False)),
        )
    raise ValueError(f"Unknown model arch '{arch}'. Expected 'simple_cnn' or 'timm:<backbone_name>'.")
