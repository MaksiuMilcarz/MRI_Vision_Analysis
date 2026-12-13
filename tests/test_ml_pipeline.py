"""Unit tests for RSNA metrics, paired bootstrap, L/R swap symmetry, models & experiment ledger."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import torch

from src.ml.datasets import LR_SWAP_PERM
from src.ml.ledger import (
    load_ledger,
    load_run_details,
    save_run_artifacts,
    sync_runs_from_directory,
    sync_runs_from_zip_bytes,
)
from src.ml.metrics import (
    compute_rsna_metrics,
    dataframe_to_predictions,
    paired_bootstrap_delta,
    predictions_to_dataframe,
)
from src.ml.models import ConstantPriorBaseline, build_model
from src.ml.trainer import RSNAWeightedOrdinalLoss
from src.preprocess.curate import TARGET_COLUMNS


def test_lr_swap_permutation_is_exact_involution() -> None:
    """Swapping Left<->Right twice must recover original order; spinal canal must stay fixed."""
    assert np.array_equal(LR_SWAP_PERM[LR_SWAP_PERM], np.arange(25))
    for i, col in enumerate(TARGET_COLUMNS):
        swapped = TARGET_COLUMNS[int(LR_SWAP_PERM[i])]
        if col.startswith("spinal_canal_"):
            assert swapped == col
        elif col.startswith("left_"):
            assert swapped == "right_" + col[len("left_") :]
        elif col.startswith("right_"):
            assert swapped == "left_" + col[len("right_") :]


def test_rsna_metrics_bootstrap_and_ledger_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 30
    y_true = rng.choice([0, 0, 0, 1, 2], size=(n, 25))
    y_true[0, :3] = -1  # Masked missing labels
    study_ids = [f"s_{i}" for i in range(n)]

    # Prior predictor vs near-perfect oracle predictor
    prior = ConstantPriorBaseline().fit(y_true).predict_proba(n)
    oracle = np.full((n, 25, 3), 0.05, dtype=np.float64)
    for i in range(n):
        for t in range(25):
            if y_true[i, t] >= 0:
                oracle[i, t, y_true[i, t]] = 0.90

    m_prior = compute_rsna_metrics(y_true, prior, study_ids)
    m_oracle = compute_rsna_metrics(y_true, oracle, study_ids)
    assert m_oracle["rsna_weighted_log_loss"] < m_prior["rsna_weighted_log_loss"]
    assert m_oracle["accuracy"] == 1.0
    assert m_oracle["severe_recall"] == 1.0

    boot = paired_bootstrap_delta(y_true, prior, oracle, n_boot=200)
    assert boot["ci95_high"] < 0.0
    assert boot["prob_b_better"] == 1.0

    # Predictions DataFrame roundtrip + Ledger persistence + external Colab sync
    pred_df = predictions_to_dataframe(study_ids, y_true, oracle)
    ids_rt, yt_rt, yp_rt = dataframe_to_predictions(pred_df)
    assert ids_rt == study_ids
    assert np.array_equal(yt_rt, y_true)
    assert np.allclose(yp_rt, oracle, atol=1e-4)

    ext_exp = tmp_path / "colab_drive_exp"
    save_run_artifacts(
        run_id="mock_run_a",
        config={"model_family": "test", "arch": "simple_cnn", "device": "cpu"},
        metrics=m_oracle,
        history_rows=[{"epoch": 1, "train_loss": 0.3, "val_rsna_wll": m_oracle["rsna_weighted_log_loss"]}],
        val_preds_df=pred_df,
        experiments_dir=ext_exp,
    )
    local_exp = tmp_path / "local_exp"
    # Sync from parent folder (2 levels above run_id), quoted path string, single run dir, and zip!
    imported_parent = sync_runs_from_directory(f"'{ext_exp}'", local_exp)
    assert imported_parent == ["mock_run_a"]
    lb = load_ledger(local_exp)
    assert len(lb) == 1
    det = load_run_details("mock_run_a", local_exp)
    assert det["exists"] and det["metrics"]["accuracy"] == 1.0

    # Zip archive import (including macOS __MACOSX noise that must be ignored)
    zip_path = tmp_path / "colab_runs_export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in (ext_exp / "runs").rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(ext_exp).as_posix())
        zf.writestr("__MACOSX/runs/mock_run_a/._metrics.json", "junk")

    zip_exp = tmp_path / "zip_exp"
    assert sync_runs_from_zip_bytes(zip_path.read_bytes(), zip_exp) == ["mock_run_a"]
    assert sync_runs_from_directory(zip_path, tmp_path / "zip_path_exp") == ["mock_run_a"]

    # Manual copy into experiments/runs/ must auto-reconcile on load_ledger()
    manual_exp = tmp_path / "manual_exp"
    (manual_exp / "runs" / "mock_run_a").mkdir(parents=True)
    for fn in ("config.json", "metrics.json", "history.csv"):
        (manual_exp / "runs" / "mock_run_a" / fn).write_bytes((ext_exp / "runs" / "mock_run_a" / fn).read_bytes())
    assert len(load_ledger(manual_exp)) == 1


def test_models_forward_and_masked_loss() -> None:
    s2 = torch.randn(2, 9, 128, 128)
    s1 = torch.randn(2, 9, 128, 128)
    ax = torch.randn(2, 15, 128, 128)
    y = torch.randint(0, 3, (2, 25))
    y[0, 0] = -1  # Verify missing mask does not produce NaN

    loss_fn = RSNAWeightedOrdinalLoss(ordinal_weight=0.15)
    for arch in ("simple_cnn", "timm:resnet34d"):
        model = build_model(arch, pretrained=False)
        logits = model(s2, s1, ax)
        assert logits.shape == (2, 25, 3)
        loss = loss_fn(logits, y)
        assert torch.isfinite(loss) and float(loss.item()) > 0.0

    # Adversarial edge case: all labels missing (-1) must produce finite 0 loss, never NaN
    y_all_missing = torch.full((2, 25), -1, dtype=torch.long)
    loss_empty = loss_fn(logits, y_all_missing)
    assert torch.isfinite(loss_empty) and float(loss_empty.item()) == 0.0


def test_metrics_handles_all_missing_spinal_study() -> None:
    """Adversarial check: a study missing all 5 spinal canal labels must yield finite metrics."""
    y_true = np.zeros((4, 25), dtype=np.int64)
    y_true[0, :5] = -1  # All 5 spinal_canal_stenosis targets missing on study 0
    y_true[1, 0] = 2
    y_prob = np.full((4, 25, 3), 1.0 / 3.0, dtype=np.float64)
    m = compute_rsna_metrics(y_true, y_prob, ["s0", "s1", "s2", "s3"])
    assert np.isfinite(m["rsna_weighted_log_loss"])
    assert np.isfinite(m["plain_log_loss"])
    assert np.isfinite(m["ece"])
