"""Unified PyTorch trainer for Colab Pro (CUDA) & M4 Pro (MPS) with Drive checkpointing & W&B."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.core.runtime import detect_runtime
from src.ml.datasets import LumbarMultiViewDataset, load_split_labels
from src.ml.ledger import DEFAULT_EXPERIMENTS_DIR, save_run_artifacts
from src.ml.metrics import RSNA_CLASS_WEIGHTS, compute_rsna_metrics, predictions_to_dataframe
from src.ml.models import ConstantPriorBaseline, build_model, count_parameters_m


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RSNAWeightedOrdinalLoss(nn.Module):
    """Masked RSNA sample-weighted cross-entropy + mild ordinal distance penalty."""

    def __init__(self, ordinal_weight: float = 0.15) -> None:
        super().__init__()
        self.ordinal_weight = float(ordinal_weight)
        self.register_buffer("class_weights", torch.tensor(RSNA_CLASS_WEIGHTS, dtype=torch.float32))
        self.register_buffer("class_idx", torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, 25, 3), targets: (B, 25) with -1 = missing
        valid = targets >= 0
        if not torch.any(valid):
            return logits.sum() * 0.0

        flat_logits = logits[valid]  # (M, 3)
        flat_y = targets[valid]      # (M,)
        w = self.class_weights[flat_y]  # type: ignore[index]

        ce = F.cross_entropy(flat_logits, flat_y, reduction="none")
        weighted_ce = (ce * w).sum() / w.sum().clamp_min(1e-6)

        if self.ordinal_weight <= 0.0:
            return weighted_ce

        probs = F.softmax(flat_logits, dim=-1)
        exp_grade = (probs * self.class_idx).sum(dim=-1)  # type: ignore[operator]
        ord_mse = ((exp_grade - flat_y.float()) ** 2) * (w / w.mean().clamp_min(1e-6))
        return weighted_ce + self.ordinal_weight * ord_mse.mean()


@dataclass
class TrainConfig:
    run_id: str
    arch: str = "simple_cnn"  # "simple_cnn" | "timm:resnet34d" | "timm:convnext_tiny.fb_in22k_ft_in1k"
    model_family: str = "baseline_simple_cnn"
    stage: str = "baseline"
    cache_dir: str = "data/ml_cache/rsna_lumbar_v1"
    experiments_dir: str = "experiments"
    checkpoint_dir: str = "experiments/checkpoints"
    epochs: int = 12
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-2
    dropout: float = 0.25
    ordinal_weight: float = 0.15
    pretrained: bool = True
    freeze_epochs: int = 0
    preload_ram: bool = True
    num_workers: int | None = None
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "mri-lumbar-analysis"
    resume: bool = True
    notes: str = ""


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[dict[str, Any], pd.DataFrame, float]:
    """Run full validation inference and return `(metrics_dict, val_preds_df, ms_per_study)`."""
    model.eval()
    all_ids: list[str] = []
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []

    t0 = time.perf_counter()
    for batch in loader:
        s2 = batch["sag_t2"].to(device, non_blocking=True)
        s1 = batch["sag_t1"].to(device, non_blocking=True)
        ax = batch["ax_t2"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(s2, s1, ax)
            probs = F.softmax(logits.float(), dim=-1)
        all_ids.extend(batch["study_id"])
        all_y.append(batch["labels"].numpy())
        all_p.append(probs.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true = np.concatenate(all_y, axis=0)
    y_prob = np.concatenate(all_p, axis=0)
    metrics = compute_rsna_metrics(y_true, y_prob, all_ids)
    preds_df = predictions_to_dataframe(all_ids, y_true, y_prob)
    ms_per_study = round(elapsed_ms / max(len(all_ids), 1), 2)
    return metrics, preds_df, ms_per_study


def run_overfit_sanity_check(
    arch: str,
    cache_dir: Path,
    steps: int = 40,
    pretrained: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    """Mandatory Stage-4 sanity gate: prove model memorizes 1 small batch to near-zero loss."""
    seed_everything(seed)
    rt = detect_runtime()
    device = torch.device(rt.device)

    ds = LumbarMultiViewDataset(cache_dir, split="train", augment=False, preload_ram=True, max_samples=4)
    batch = next(iter(DataLoader(ds, batch_size=min(4, len(ds)), shuffle=False)))
    s2 = batch["sag_t2"].to(device)
    s1 = batch["sag_t1"].to(device)
    ax = batch["ax_t2"].to(device)
    y = batch["labels"].to(device)

    model = build_model(arch, pretrained=pretrained, dropout=0.0).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = RSNAWeightedOrdinalLoss(ordinal_weight=0.0).to(device)

    init_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(s2, s1, ax)
        loss = loss_fn(logits, y)
        if step == 0:
            init_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    return {"initial_loss": round(init_loss, 4), "final_loss": round(final_loss, 4), "steps": float(steps)}


def run_trivial_prior_baseline(
    cache_dir: Path = Path("data/ml_cache/rsna_lumbar_v1"),
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> dict[str, Any]:
    """Run & log Baseline 0 (analytical training-set class priors) on frozen `val` (`120` studies)."""
    _, y_train = load_split_labels(cache_dir, "train")
    val_ids, y_val = load_split_labels(cache_dir, "val")

    t0 = time.perf_counter()
    model = ConstantPriorBaseline(smoothing=1.0).fit(y_train)
    probs = model.predict_proba(len(val_ids))
    ms_per_study = round(((time.perf_counter() - t0) * 1000.0) / max(len(val_ids), 1), 4)

    metrics = compute_rsna_metrics(y_val, probs, val_ids)
    preds_df = predictions_to_dataframe(val_ids, y_val, probs)
    history = [
        {
            "epoch": 1,
            "train_loss": metrics["rsna_weighted_log_loss"],
            "val_rsna_wll": metrics["rsna_weighted_log_loss"],
            "val_plain_ll": metrics["plain_log_loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_severe_recall": metrics["severe_recall"],
            "lr": 0.0,
            "epoch_sec": 0.01,
        }
    ]
    cfg = {
        "run_id": "baseline0_trivial_prior",
        "model_family": "0_trivial_prior",
        "arch": "constant_class_prior",
        "stage": "baseline",
        "split_eval": "val",
        "device": "cpu",
        "accelerator_name": "Analytical Prior Floor",
        "num_params_m": 0.0,
        "best_epoch": 1,
        "train_time_sec": 0.01,
        "infer_ms_per_study": ms_per_study,
        "notes": "Zero-complexity floor predicting per-target training-set class frequencies (Laplace smoothing=1.0).",
    }
    save_run_artifacts(
        run_id="baseline0_trivial_prior",
        config=cfg,
        metrics=metrics,
        history_rows=history,
        val_preds_df=preds_df,
        experiments_dir=experiments_dir,
    )
    return metrics


def train_model(cfg: TrainConfig) -> dict[str, Any]:
    """Train a modular neural model with atomic checkpointing, auto-resume, W&B & LEDGER export."""
    seed_everything(cfg.seed)
    rt = detect_runtime()
    device = torch.device(rt.device)
    amp_dtype = getattr(torch, rt.amp_dtype, torch.float32)
    use_amp = device.type == "cuda" and rt.amp_dtype in ("float16", "bfloat16")
    use_scaler = device.type == "cuda" and rt.amp_dtype == "float16"

    cache_path = Path(cfg.cache_dir)
    train_ds = LumbarMultiViewDataset(cache_path, split="train", augment=True, preload_ram=cfg.preload_ram, seed=cfg.seed)
    val_ds = LumbarMultiViewDataset(cache_path, split="val", augment=False, preload_ram=cfg.preload_ram, seed=cfg.seed)

    # Hard leakage assertion before touching weights (AGENTS.md Rule 2)
    assert set(train_ds.study_ids).isdisjoint(set(val_ds.study_ids)), "Patient leakage between train and val!"

    effective_workers = (
        cfg.num_workers
        if cfg.num_workers is not None
        else (0 if (cfg.preload_ram and device.type != "cuda") else rt.recommended_num_workers)
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=effective_workers,
        pin_memory=rt.pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=effective_workers,
        pin_memory=rt.pin_memory,
    )

    model = build_model(
        cfg.arch,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
        freeze_backbone=(cfg.freeze_epochs > 0),
    ).to(device)
    num_params_m = count_parameters_m(model)

    loss_fn = RSNAWeightedOrdinalLoss(ordinal_weight=cfg.ordinal_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.run_id
    last_ckpt = ckpt_dir / "checkpoint_last.pt"
    best_ckpt = ckpt_dir / "checkpoint_best.pt"

    start_epoch = 1
    best_wll = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    best_preds_df: pd.DataFrame | None = None
    best_infer_ms = 0.0
    history_rows: list[dict[str, Any]] = []
    total_train_sec = 0.0

    # Automatic resume after Google Colab disconnect!
    if cfg.resume and last_ckpt.is_file():
        saved = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch = int(saved["epoch"]) + 1
        best_wll = float(saved["best_wll"])
        best_epoch = int(saved["best_epoch"])
        history_rows = list(saved.get("history_rows", []))
        total_train_sec = float(saved.get("total_train_sec", 0.0))
        print(f"[RESUME] Loaded {last_ckpt} -> resuming from epoch {start_epoch}/{cfg.epochs} (best_wll={best_wll:.4f})", flush=True)

    wandb_run = None
    wandb_url = ""
    if cfg.use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=cfg.wandb_project,
                name=cfg.run_id,
                id=cfg.run_id,
                resume="allow",
                config={**asdict(cfg), **rt.to_dict(), "num_params_m": num_params_m},
            )
            wandb_url = str(getattr(wandb_run, "url", "") or "")
        except Exception as exc:  # noqa: BLE001
            print(f"[W&B] Disabled due to init error: {exc}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        if cfg.freeze_epochs > 0 and epoch == cfg.freeze_epochs + 1 and hasattr(model, "unfreeze_backbone"):
            model.unfreeze_backbone()
            print(f"[Epoch {epoch}] Unfroze pretrained backbone for full fine-tuning.", flush=True)

        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            s2 = batch["sag_t2"].to(device, non_blocking=True)
            s1 = batch["sag_t1"].to(device, non_blocking=True)
            ax = batch["ax_t2"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(s2, s1, ax)
                loss = loss_fn(logits, y)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0
        total_train_sec += ep_sec
        train_loss = running_loss / max(n_batches, 1)

        val_metrics, val_preds_df, infer_ms = evaluate_model(model, val_loader, device, use_amp, amp_dtype)
        cur_wll = float(val_metrics["rsna_weighted_log_loss"])
        cur_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_rsna_wll": cur_wll,
            "val_plain_ll": val_metrics["plain_log_loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_severe_recall": val_metrics["severe_recall"],
            "lr": round(cur_lr, 7),
            "epoch_sec": round(ep_sec, 2),
        }
        history_rows.append(row)

        improved = cur_wll < best_wll
        if improved:
            best_wll = cur_wll
            best_epoch = epoch
            best_metrics = val_metrics
            best_preds_df = val_preds_df
            best_infer_ms = infer_ms
            _atomic_torch_save({"epoch": epoch, "best_wll": best_wll, "model_state": model.state_dict()}, best_ckpt)

        # Atomic checkpoint every epoch so Colab disconnects never lose work!
        _atomic_torch_save(
            {
                "epoch": epoch,
                "best_wll": best_wll,
                "best_epoch": best_epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history_rows": history_rows,
                "total_train_sec": total_train_sec,
            },
            last_ckpt,
        )

        # Persist live LEDGER & history after every epoch so dashboards update immediately
        run_cfg_out = {
            **asdict(cfg),
            **rt.to_dict(),
            "num_params_m": num_params_m,
            "best_epoch": best_epoch,
            "train_time_sec": round(total_train_sec, 1),
            "infer_ms_per_study": best_infer_ms or infer_ms,
            "wandb_url": wandb_url,
            "checkpoint_path": str(best_ckpt),
        }
        save_run_artifacts(
            run_id=cfg.run_id,
            config=run_cfg_out,
            metrics=best_metrics or val_metrics,
            history_rows=history_rows,
            val_preds_df=best_preds_df if best_preds_df is not None else val_preds_df,
            experiments_dir=Path(cfg.experiments_dir),
        )

        if wandb_run is not None:
            wandb_run.log(row)

        mark = " ★ BEST" if improved else ""
        print(
            f"[Epoch {epoch:02d}/{cfg.epochs}] train_loss={train_loss:.4f} | "
            f"val_rsna_wll={cur_wll:.4f} | acc={val_metrics['accuracy']:.3f} | "
            f"macro_f1={val_metrics['macro_f1']:.3f} | sev_rec={val_metrics['severe_recall']:.3f} | "
            f"{ep_sec:.1f}s{mark}",
            flush=True,
        )

    if wandb_run is not None:
        wandb_run.finish()

    if best_metrics is None:
        # Already finished all epochs on a resumed run -> evaluate best checkpoint cleanly
        if best_ckpt.is_file():
            model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False)["model_state"])
        best_metrics, _, _ = evaluate_model(model, val_loader, device, use_amp, amp_dtype)
    return best_metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Train/evaluate modular lumbar MRI baselines.")
    p.add_argument("--baseline0", action="store_true", help="Run & log Baseline 0 (Trivial Prior).")
    p.add_argument("--overfit-check", action="store_true", help="Run mandatory Stage-4 overfit-1-batch gate.")
    p.add_argument("--run-id", default="baseline1_simple_cnn")
    p.add_argument("--arch", default="simple_cnn")
    p.add_argument("--model-family", default="1_simple_25d_cnn")
    p.add_argument("--cache-dir", default="data/ml_cache/rsna_lumbar_v1")
    p.add_argument("--experiments-dir", default="experiments")
    p.add_argument("--checkpoint-dir", default="experiments/checkpoints")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--freeze-epochs", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    if args.baseline0:
        m = run_trivial_prior_baseline(Path(args.cache_dir), Path(args.experiments_dir))
        print(json.dumps({k: m[k] for k in ("rsna_weighted_log_loss", "accuracy", "macro_f1", "severe_recall", "ece")}, indent=2))
        return

    if args.overfit_check:
        res = run_overfit_sanity_check(args.arch, Path(args.cache_dir), pretrained=not args.no_pretrained)
        print(json.dumps(res, indent=2))
        return

    cfg = TrainConfig(
        run_id=args.run_id,
        arch=args.arch,
        model_family=args.model_family,
        cache_dir=args.cache_dir,
        experiments_dir=args.experiments_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=not args.no_pretrained,
        freeze_epochs=args.freeze_epochs,
        use_wandb=args.wandb,
        notes=args.notes,
    )
    m = train_model(cfg)
    print(json.dumps({k: m[k] for k in ("rsna_weighted_log_loss", "accuracy", "macro_f1", "severe_recall", "ece")}, indent=2))


if __name__ == "__main__":
    main()
