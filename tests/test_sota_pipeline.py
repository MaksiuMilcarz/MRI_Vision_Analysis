"""Unit tests for Stage 1 DSNT Localizer, Model 3 (RSNA SOTA), Model 4 (DINOv2/EVA-02), EMA & Ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.ml.datasets import LR_SWAP_PERM
from src.ml.ensemble import build_cv_diversity_ensemble
from src.ml.ledger import load_ledger, save_run_artifacts
from src.ml.localizer import DSNT25DLocalizer, KeypointDSNTLoss
from src.ml.metrics import compute_rsna_metrics, predictions_to_dataframe
from src.ml.sota_models import build_sota_model
from src.ml.sota_trainer import ModelEMA, RSNAExactMetricLoss, _flip_batch_lr


def test_stage1_dsnt_localizer_forward_and_loss() -> None:
    x = torch.randn(2, 15, 128, 128)
    for n_kp in (5, 10):
        net = DSNT25DLocalizer(num_keypoints=n_kp, in_slices=15, backbone_name="resnet34d", pretrained=False)
        coords, hm = net(x)
        assert coords.shape == (2, n_kp, 3)
        assert float(coords.detach().min()) >= 0.0 and float(coords.detach().max()) <= 1.0
        assert hm.shape[:2] == (2, n_kp)

        gt = torch.rand(2, n_kp, 3)
        gt[0, 0] = -1.0  # Masked missing keypoint
        loss = KeypointDSNTLoss()(coords, hm, gt)
        assert torch.isfinite(loss) and float(loss.item()) > 0.0


def test_model3_and_model4_forward_loss_mixup_ema_and_lr_tta() -> None:
    s2 = torch.randn(2, 5, 5, 112, 112)
    t1l = torch.randn(2, 5, 5, 112, 112)
    t1r = torch.randn(2, 5, 5, 112, 112)
    ax = torch.randn(2, 5, 5, 112, 112)
    y_a = torch.randint(0, 3, (2, 25))
    y_a[0, 2] = -1
    y_b = torch.randint(0, 3, (2, 25))

    loss_fn = RSNAExactMetricLoss(label_smoothing=0.03)
    for arch in ("rsna_sota_convnext_tiny", "foundation_dinov2_small"):
        net = build_sota_model(arch, pretrained=False, img_size=112)
        logits = net(s2, t1l, t1r, ax)
        assert logits.shape == (2, 25, 3)

        loss = loss_fn(logits, y_a, y_b, lam=0.6)
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        loss.backward()

        # Verify differential parameter groups cover all trainable params cleanly
        groups = net.get_param_groups(lr=2e-4, backbone_lr_mult=0.2)
        n_grouped = sum(len(g["params"]) for g in groups)
        n_trainable = sum(1 for p in net.parameters() if p.requires_grad)
        assert n_grouped == n_trainable

        # Verify EMA updates cleanly & L/R TTA flip produces valid shape
        ema = ModelEMA(net, decay=0.99)
        ema.update(net)
        fs2, ft1l, ft1r, fax = _flip_batch_lr(s2, t1l, t1r, ax)
        with torch.no_grad():
            f_logits = ema.ema(fs2, ft1l, ft1r, fax)[:, LR_SWAP_PERM, :]
        assert f_logits.shape == (2, 25, 3)
        assert torch.isfinite(f_logits).all()


def test_cv_diversity_ensemble_beats_or_matches_noisy_members(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 40
    y = rng.choice([0, 0, 0, 1, 2], size=(n, 25))
    sids = [f"st_{i:03d}" for i in range(n)]

    # Two complementary noisy models: A better on first half, B better on second half
    pa = np.full((n, 25, 3), 0.15)
    pb = np.full((n, 25, 3), 0.15)
    for i in range(n):
        for t in range(25):
            pa[i, t, y[i, t]] = 0.70 if t < 12 else 0.45
            pb[i, t, y[i, t]] = 0.45 if t < 12 else 0.70
    pa /= pa.sum(axis=-1, keepdims=True)
    pb /= pb.sum(axis=-1, keepdims=True)

    for rid, pr in [("m_a", pa), ("m_b", pb)]:
        save_run_artifacts(
            run_id=rid,
            config={"model_family": "test", "arch": rid, "device": "cpu"},
            metrics=compute_rsna_metrics(y, pr, sids),
            history_rows=[{"epoch": 1, "train_loss": 0.5, "val_rsna_wll": 0.5}],
            val_preds_df=predictions_to_dataframe(sids, y, pr),
            experiments_dir=tmp_path,
        )

    ens = build_cv_diversity_ensemble(["m_a", "m_b"], ensemble_run_id="ens_test", experiments_dir=tmp_path)
    lb = load_ledger(tmp_path)
    assert len(lb) == 3
    assert str(lb.iloc[0]["run_id"]) == "ens_test"
    assert ens["metrics"]["rsna_weighted_log_loss"] < compute_rsna_metrics(y, pa, sids)["rsna_weighted_log_loss"]
