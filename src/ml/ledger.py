"""Single-source-of-truth experiment ledger (`experiments/LEDGER.jsonl`) & Colab run sync."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_EXPERIMENTS_DIR = Path("experiments")


def save_run_artifacts(
    run_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    history_rows: list[dict[str, Any]],
    val_preds_df: pd.DataFrame | None = None,
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> Path:
    """Persist all run artifacts atomically and upsert the run summary in `LEDGER.jsonl`."""
    exp_dir = Path(experiments_dir)
    run_dir = exp_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(history_rows).to_csv(run_dir / "history.csv", index=False)
    if val_preds_df is not None and not val_preds_df.empty:
        val_preds_df.to_parquet(run_dir / "val_predictions.parquet", index=False)

    entry: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_family": config.get("model_family", "unknown"),
        "arch": config.get("arch", "unknown"),
        "stage": config.get("stage", "baseline"),
        "split_eval": config.get("split_eval", "val"),
        "device": config.get("device", "cpu"),
        "accelerator_name": config.get("accelerator_name", ""),
        "num_params_m": config.get("num_params_m", 0.0),
        "epochs_completed": len(history_rows),
        "best_epoch": config.get("best_epoch", len(history_rows)),
        "train_time_sec": config.get("train_time_sec", 0.0),
        "infer_ms_per_study": config.get("infer_ms_per_study", 0.0),
        "rsna_weighted_log_loss": metrics["rsna_weighted_log_loss"],
        "plain_log_loss": metrics["plain_log_loss"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "severe_recall": metrics["severe_recall"],
        "moderate_recall": metrics["moderate_recall"],
        "ece": metrics["ece"],
        "wandb_url": config.get("wandb_url", ""),
        "checkpoint_path": config.get("checkpoint_path", ""),
        "notes": config.get("notes", ""),
    }

    ledger_path = exp_dir / "LEDGER.jsonl"
    existing: list[dict[str, Any]] = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("run_id") != run_id:
                    existing.append(rec)
    existing.append(entry)
    tmp = ledger_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in existing) + "\n", encoding="utf-8")
    tmp.replace(ledger_path)
    return run_dir


def load_ledger(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> pd.DataFrame:
    """Load `experiments/LEDGER.jsonl` into a clean DataFrame sorted by RSNA weighted log-loss."""
    ledger_path = Path(experiments_dir) / "LEDGER.jsonl"
    if not ledger_path.is_file():
        return pd.DataFrame()
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("rsna_weighted_log_loss", ascending=True).reset_index(drop=True)


def load_run_details(
    run_id: str,
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> dict[str, Any]:
    """Load full config, metrics, epoch history, and val predictions for a single run."""
    run_dir = Path(experiments_dir) / "runs" / run_id
    out: dict[str, Any] = {"run_id": run_id, "exists": run_dir.is_dir()}
    if not run_dir.is_dir():
        return out

    cfg_p = run_dir / "config.json"
    met_p = run_dir / "metrics.json"
    his_p = run_dir / "history.csv"
    prd_p = run_dir / "val_predictions.parquet"

    out["config"] = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    out["metrics"] = json.loads(met_p.read_text(encoding="utf-8")) if met_p.is_file() else {}
    out["history"] = pd.read_csv(his_p) if his_p.is_file() and his_p.stat().st_size > 2 else pd.DataFrame()
    out["val_predictions"] = pd.read_parquet(prd_p) if prd_p.is_file() else pd.DataFrame()
    return out


def sync_runs_from_directory(
    external_runs_dir: Path,
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> list[str]:
    """Import completed/in-progress Colab Drive runs cleanly into local `experiments/LEDGER.jsonl`."""
    ext = Path(external_runs_dir)
    if not ext.is_dir():
        return []
    imported: list[str] = []
    for child in sorted(ext.iterdir()):
        if not child.is_dir():
            continue
        cfg_p = child / "config.json"
        met_p = child / "metrics.json"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        run_id = child.name
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        met = json.loads(met_p.read_text(encoding="utf-8"))
        his_p = child / "history.csv"
        his_rows = pd.read_csv(his_p).to_dict(orient="records") if his_p.is_file() and his_p.stat().st_size > 2 else []
        prd_p = child / "val_predictions.parquet"
        prd_df = pd.read_parquet(prd_p) if prd_p.is_file() else None
        save_run_artifacts(
            run_id=run_id,
            config=cfg,
            metrics=met,
            history_rows=his_rows,
            val_preds_df=prd_df,
            experiments_dir=experiments_dir,
        )
        # Copy optional best checkpoint reference metadata if small
        extra_png = child / "worst_k_failures.png"
        if extra_png.is_file():
            shutil.copyfile(extra_png, Path(experiments_dir) / "runs" / run_id / "worst_k_failures.png")
        imported.append(run_id)
    return imported
