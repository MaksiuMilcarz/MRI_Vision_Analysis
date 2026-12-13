"""Single-source-of-truth experiment ledger (`experiments/LEDGER.jsonl`) & Colab run sync."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_EXPERIMENTS_DIR = Path("experiments")


def _clean_user_path(raw: str | Path, repo_root: Path | None = None) -> Path:
    """Normalize pasted paths (strips Finder/Terminal quotes, escaped spaces, expands `~`)."""
    if isinstance(raw, Path):
        p = raw.expanduser()
    else:
        s = raw.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            s = s[1:-1].strip()
        s = s.replace("\\ ", " ")
        p = Path(s).expanduser()

    if not p.is_absolute() and not p.exists() and repo_root is not None:
        candidate = (repo_root / p).resolve()
        if candidate.exists():
            return candidate
    return p


def _upsert_ledger_entry(
    run_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    epochs_completed: int,
    experiments_dir: Path,
) -> dict[str, Any]:
    exp_dir = Path(experiments_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    entry: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": str(config.get("timestamp_utc") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")),
        "model_family": config.get("model_family", "unknown"),
        "arch": config.get("arch", "unknown"),
        "stage": config.get("stage", "baseline"),
        "split_eval": config.get("split_eval", "val"),
        "device": config.get("device", "cpu"),
        "accelerator_name": config.get("accelerator_name", ""),
        "num_params_m": config.get("num_params_m", 0.0),
        "epochs_completed": int(epochs_completed),
        "best_epoch": config.get("best_epoch", int(epochs_completed)),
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
    return entry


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

    _upsert_ledger_entry(run_id, config, metrics, len(history_rows), exp_dir)
    return run_dir


def reconcile_local_runs(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> list[str]:
    """Ensure every run folder under `experiments/runs/` is indexed in `LEDGER.jsonl`."""
    exp_dir = Path(experiments_dir)
    runs_dir = exp_dir / "runs"
    if not runs_dir.is_dir():
        return []

    ledger_path = exp_dir / "LEDGER.jsonl"
    indexed: set[str] = set()
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                indexed.add(str(json.loads(line).get("run_id", "")))

    added: list[str] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        cfg_p = child / "config.json"
        met_p = child / "metrics.json"
        if not (cfg_p.is_file() and met_p.is_file()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        run_id = str(cfg.get("run_id") or child.name)
        if run_id in indexed:
            continue
        met = json.loads(met_p.read_text(encoding="utf-8"))
        his_p = child / "history.csv"
        n_ep = len(pd.read_csv(his_p)) if his_p.is_file() and his_p.stat().st_size > 2 else 1
        _upsert_ledger_entry(run_id, cfg, met, n_ep, exp_dir)
        added.append(run_id)
    return added


def load_ledger(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> pd.DataFrame:
    """Load `experiments/LEDGER.jsonl` (auto-reconciling local `runs/` folders) sorted by WLL."""
    exp_dir = Path(experiments_dir)
    reconcile_local_runs(exp_dir)
    ledger_path = exp_dir / "LEDGER.jsonl"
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


def _discover_run_dirs(root: Path) -> list[Path]:
    """Recursively locate all valid run directories (`config.json` + `metrics.json`) at any depth."""
    found: list[Path] = []
    seen: set[Path] = set()
    for met_p in sorted(root.rglob("metrics.json")):
        if "__MACOSX" in met_p.parts or met_p.name.startswith("._"):
            continue
        run_dir = met_p.parent
        if any(part.startswith(".") for part in run_dir.relative_to(root).parts if part != "."):
            continue
        if (run_dir / "config.json").is_file():
            resolved = run_dir.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(run_dir)
    return found


def _import_run_dir(run_dir: Path, experiments_dir: Path) -> str:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_id = str(cfg.get("run_id") or run_dir.name)
    his_p = run_dir / "history.csv"
    his_rows = pd.read_csv(his_p).to_dict(orient="records") if his_p.is_file() and his_p.stat().st_size > 2 else []
    prd_p = run_dir / "val_predictions.parquet"
    prd_df = pd.read_parquet(prd_p) if prd_p.is_file() else None

    target_dir = (Path(experiments_dir) / "runs" / run_id).resolve()
    if run_dir.resolve() == target_dir:
        _upsert_ledger_entry(run_id, cfg, met, len(his_rows), Path(experiments_dir))
    else:
        save_run_artifacts(
            run_id=run_id,
            config=cfg,
            metrics=met,
            history_rows=his_rows,
            val_preds_df=prd_df,
            experiments_dir=experiments_dir,
        )
        extra_png = run_dir / "worst_k_failures.png"
        if extra_png.is_file():
            shutil.copyfile(extra_png, Path(experiments_dir) / "runs" / run_id / "worst_k_failures.png")
    return run_id


def sync_runs_from_zip_bytes(
    zip_bytes: bytes,
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> list[str]:
    """Import all Colab runs directly from an uploaded `.zip` archive in memory."""
    imported: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mri_sync_zip_") as td:
        root = Path(td)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            zf.extractall(root)
        for rdir in _discover_run_dirs(root):
            imported.append(_import_run_dir(rdir, experiments_dir))
    return imported


def sync_runs_from_directory(
    external_runs_dir: Path | str,
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
    repo_root: Path | None = None,
) -> list[str]:
    """Import Colab Drive runs from ANY path: `.zip` file, single run dir, `runs/`, or parent folder."""
    ext = _clean_user_path(external_runs_dir, repo_root=repo_root)
    if not ext.exists():
        return []
    if ext.is_file() and ext.suffix.lower() == ".zip":
        return sync_runs_from_zip_bytes(ext.read_bytes(), experiments_dir=experiments_dir)
    if not ext.is_dir():
        return []

    imported: list[str] = []
    for rdir in _discover_run_dirs(ext):
        imported.append(_import_run_dir(rdir, experiments_dir))
    return imported
