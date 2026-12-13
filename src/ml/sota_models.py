"""Model 3 (RSNA 2-Stage SOTA) & Model 4 (Vision Foundation Backbones: DINOv2 / EVA-02).

Shared-Level Multi-View Architecture directly addressing every Baseline 2 failure mode:
  1. 5x sample multiplication via shared lumbar-level encoding (560 studies -> 2,800 level stacks).
  2. Dedicated Sagittal T1 Left & Right Neural Foraminal crops (lateral -> medial slice aligned)
     with a SHARED foraminal head (+2x sample efficiency on our #1 worst baseline condition!).
  3. Exact oblique Axial T2 disc crops targeting L5/S1 & subarticular recesses cleanly.
  4. 2-Layer Pre-Norm Inter-Level Transformer capturing multi-level spine cascade & relative scaling.
  5. Unified support for BOTH CNN backbones (`convnext_small.fb_in22k_ft_in1k_384`) AND
     Self-Supervised Vision Foundation ViTs (`vit_small_patch14_reg4_dinov2.lvd142m`,
     `vit_base_patch14_reg4_dinov2.lvd142m`, `eva02_small_patch14_336.mim_in22k_ft_in1k`)
     with DINOv2 `[CLS + MeanPatch]` dense radiology pooling & differential learning rates!
"""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn


def _is_vit_backbone(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in ("vit_", "eva02_", "dinov2", "swin_"))


class SharedLevelMultiViewNet(nn.Module):
    """Unified Model 3 (RSNA SOTA CNN) & Model 4 (Foundation ViT) 4-view shared-level architecture."""

    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        in_slices: int = 5,
        token_dim: int = 384,
        dropout: float = 0.30,
        drop_path_rate: float = 0.25,
        freeze_backbone: bool = False,
        grad_checkpointing: bool = False,
        img_size: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.is_vit = _is_vit_backbone(backbone_name)

        # 3 learned 1x1 slice-projection adapters (`in_slices -> 3` RGB) preserving pretrained first conv;
        # `adapt_t1` is SHARED across Left & Right foramina (both ordered lateral -> medial!).
        self.adapt_s2 = nn.Sequential(nn.Conv2d(in_slices, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))
        self.adapt_t1 = nn.Sequential(nn.Conv2d(in_slices, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))
        self.adapt_ax = nn.Sequential(nn.Conv2d(in_slices, 3, kernel_size=1, bias=False), nn.BatchNorm2d(3))

        create_kw: dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": 0,
            "drop_path_rate": drop_path_rate,
        }
        if self.is_vit:
            create_kw["dynamic_img_size"] = True
            if img_size is not None:
                create_kw["img_size"] = img_size
        else:
            create_kw["global_pool"] = "avg"

        self.backbone = timm.create_model(backbone_name, **create_kw)
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        raw_dim = int(self.backbone.num_features)
        # For ViT foundation backbones (DINOv2 / EVA-02), fuse [CLS, MeanPatch] dense radiology pooling!
        self.use_dense_vit_pool = self.is_vit and hasattr(self.backbone, "forward_features") and "swin_" not in backbone_name.lower()
        enc_out_dim = raw_dim * 2 if self.use_dense_vit_pool else raw_dim
        self.view_proj = nn.Sequential(
            nn.LayerNorm(enc_out_dim),
            nn.Linear(enc_out_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Inter-Level Spine Context Transformer across the 5 lumbar discs (L1/L2 -> L5/S1)
        self.level_embed = nn.Parameter(torch.randn(1, 5, token_dim) * 0.02)
        self.level_fuse = nn.Sequential(
            nn.LayerNorm(token_dim * 4),
            nn.Linear(token_dim * 4, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=8,
            dim_feedforward=token_dim * 2,
            dropout=dropout * 0.7,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spine_transformer = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.ctx_norm = nn.LayerNorm(token_dim)

        # Anatomically-routed condition-specific heads (shared weights for Left & Right Neural Foramina!)
        def _make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(token_dim * 3),
                nn.Dropout(dropout),
                nn.Linear(token_dim * 3, token_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(token_dim // 2, 3),
            )

        self.head_canal = _make_head()     # [f_s2, f_ax, ctx]
        self.head_foram = _make_head()     # SHARED across L & R: [f_t1_side, f_s2, ctx]
        self.head_subart_l = _make_head()  # [f_ax, f_t1_l, ctx]
        self.head_subart_r = _make_head()  # [f_ax, f_t1_r, ctx]

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def unfreeze_backbone(self) -> None:
        self.set_backbone_trainable(True)

    def _encode_batch(self, x3: torch.Tensor) -> torch.Tensor:
        if self.use_dense_vit_pool:
            tokens = self.backbone.forward_features(x3)  # (N, 1 + R + P, C)
            if tokens.ndim == 3:
                n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
                cls_tok = tokens[:, 0]
                patch_toks = tokens[:, n_prefix:] if tokens.shape[1] > n_prefix else tokens
                mean_patch = patch_toks.mean(dim=1)
                feat = torch.cat([cls_tok, mean_patch], dim=-1)
            else:
                feat = tokens.flatten(1)
        else:
            feat = self.backbone(x3)
        return self.view_proj(feat)

    def forward(
        self,
        sag_t2: torch.Tensor,
        sag_t1_l: torch.Tensor,
        sag_t1_r: torch.Tensor,
        ax_t2: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass: 4 views `(B, 5, S, H, W)` -> `logits (B, 25, 3)` in exact `TARGET_COLUMNS` order."""
        b, n_lvl, s, h, w = sag_t2.shape
        assert n_lvl == 5

        x_s2 = self.adapt_s2(sag_t2.reshape(b * 5, s, h, w))
        x_t1l = self.adapt_t1(sag_t1_l.reshape(b * 5, s, h, w))
        x_t1r = self.adapt_t1(sag_t1_r.reshape(b * 5, s, h, w))
        x_ax = self.adapt_ax(ax_t2.reshape(b * 5, s, h, w))

        # Single fused GPU forward pass across all 4 views x 5 levels = 20B crops!
        stacked = torch.cat([x_s2, x_t1l, x_t1r, x_ax], dim=0)
        all_f = self._encode_batch(stacked)
        n5 = b * 5
        f_s2 = all_f[0:n5].view(b, 5, -1)
        f_t1l = all_f[n5 : 2 * n5].view(b, 5, -1)
        f_t1r = all_f[2 * n5 : 3 * n5].view(b, 5, -1)
        f_ax = all_f[3 * n5 : 4 * n5].view(b, 5, -1)

        # Inter-level bidirectional spine context
        lvl_tok = self.level_fuse(torch.cat([f_s2, f_t1l, f_t1r, f_ax], dim=-1)) + self.level_embed
        ctx = self.ctx_norm(self.spine_transformer(lvl_tok))

        # Anatomically-routed predictions -> exact TARGET_COLUMNS order (5 conditions x 5 levels)
        log_canal = self.head_canal(torch.cat([f_s2, f_ax, ctx], dim=-1))          # [0..4]
        log_foram_l = self.head_foram(torch.cat([f_t1l, f_s2, ctx], dim=-1))       # [5..9]
        log_foram_r = self.head_foram(torch.cat([f_t1r, f_s2, ctx], dim=-1))       # [10..14]
        log_sub_l = self.head_subart_l(torch.cat([f_ax, f_t1l, ctx], dim=-1))      # [15..19]
        log_sub_r = self.head_subart_r(torch.cat([f_ax, f_t1r, ctx], dim=-1))      # [20..24]

        return torch.cat([log_canal, log_foram_l, log_foram_r, log_sub_l, log_sub_r], dim=1)

    def get_param_groups(
        self,
        lr: float,
        backbone_lr_mult: float = 0.25,
        weight_decay: float = 2e-2,
    ) -> list[dict[str, Any]]:
        """Differential AdamW parameter groups (lower LR on backbone; zero WD on norms/biases)."""
        bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            no_wd = param.ndim <= 1 or name.endswith(".bias") or "level_embed" in name or "pos_embed" in name
            is_bb = name.startswith("backbone.")
            if is_bb and no_wd:
                bb_no_decay.append(param)
            elif is_bb:
                bb_decay.append(param)
            elif no_wd:
                hd_no_decay.append(param)
            else:
                hd_decay.append(param)

        groups: list[dict[str, Any]] = []
        if bb_decay:
            groups.append({"params": bb_decay, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay})
        if bb_no_decay:
            groups.append({"params": bb_no_decay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0})
        if hd_decay:
            groups.append({"params": hd_decay, "lr": lr, "weight_decay": weight_decay})
        if hd_no_decay:
            groups.append({"params": hd_no_decay, "lr": lr, "weight_decay": 0.0})
        return groups


def build_sota_model(
    arch: str,
    pretrained: bool = True,
    dropout: float = 0.30,
    drop_path_rate: float = 0.25,
    freeze_backbone: bool = False,
    grad_checkpointing: bool = False,
    img_size: int | None = None,
) -> SharedLevelMultiViewNet:
    """Factory for Model 3 (RSNA 2-Stage SOTA) & Model 4 (Vision Foundation Backbones)."""
    presets: dict[str, str] = {
        "rsna_sota_convnext_small": "convnext_small.fb_in22k_ft_in1k_384",
        "rsna_sota_convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
        "foundation_dinov2_small": "vit_small_patch14_reg4_dinov2.lvd142m",
        "foundation_dinov2_base": "vit_base_patch14_reg4_dinov2.lvd142m",
        "foundation_eva02_small": "eva02_small_patch14_336.mim_in22k_ft_in1k",
        "foundation_eva02_base": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
    }
    backbone = presets.get(arch, arch.split("timm:", 1)[1] if arch.startswith("timm:") else arch)
    return SharedLevelMultiViewNet(
        backbone_name=backbone,
        pretrained=pretrained,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        freeze_backbone=freeze_backbone,
        grad_checkpointing=grad_checkpointing,
        img_size=img_size,
    )
