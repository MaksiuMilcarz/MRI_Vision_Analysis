"""Model 5 — Cross-Validated Multi-Architecture Diversity Ensemble (CNN + Foundation ViT + Global).

Combines out-of-fold validation probabilities across diverse model families (e.g., Model 3 2-Stage
ConvNeXt-Small + Model 4 DINOv2 Foundation ViT + Baseline 2 Whole-Frame Global Context) using
strict 5-fold cross-validated simplex weights so the ensemble `val` score has ZERO weight-fitting leakage!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.ml.ledger import DEFAULT_EXPERIMENTS_DIR, load_run_details, save_run_artifacts
from src.ml.metrics import (
    compute_rsna_metrics,
    compute_study_weighted_log_loss,
    dataframe_to_predictions,
    paired_bootstrap_delta,
    predictions_to_dataframe,
)


def _fit_simplex_weights(y_true: np.ndarray, prob_list: list[np.ndarray]) -> np.ndarray:
    m = len(prob_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    def _obj(raw: np.ndarray) -> float:
        w = np.exp(raw - np.max(raw))
        w = w / np.sum(w)
        blend = sum(float(w[i]) * prob_list[i] for i in range(m))
        return float(compute_study_weighted_log_loss(y_true, blend)[1])

    res = minimize(_obj, np.zeros(m, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 400})
    w = np.exp(res.x - np.max(res.x))
    return w / np.sum(w)


def build_cv_diversity_ensemble(
    run_ids: list[str],
    ensemble_run_id: str = "model5_diverse_ensemble_v1",
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
    n_folds: int = 5,
    notes: str = "",
) -> dict[str, Any]:
    """Build leakage-free 5-fold OOF blended ensemble & log it directly to `experiments/LEDGER.jsonl`."""
    exp_dir = Path(experiments_dir)
    assert len(run_ids) >= 2, "Provide at least 2 distinct runs to ensemble."

    study_ids_ref: list[str] | None = None
    y_true_ref: np.ndarray | None = None
    prob_list: list[np.ndarray] = []
    infer_ms_sum = 0.0
    params_sum = 0.0

    for rid in run_ids:
        det = load_run_details(rid, exp_dir)
        assert det["exists"] and not det["val_predictions"].empty, f"Run '{rid}' missing val_predictions.parquet!"
        df = det["val_predictions"].assign(study_id=lambda d: d["study_id"].astype(str)).sort_values("study_id").reset_index(drop=True)
        sids, yt, yp = dataframe_to_predictions(df)
        if study_ids_ref is None:
            study_ids_ref = sids
            y_true_ref = yt
        else:
            assert sids == study_ids_ref, f"Study ID mismatch between {run_ids[0]} and {rid}!"
        prob_list.append(yp)
        infer_ms_sum += float(det["config"].get("infer_ms_per_study", 0.0))
        params_sum += float(det["config"].get("num_params_m", 0.0))

    assert study_ids_ref is not None and y_true_ref is not None
    n = len(study_ids_ref)

    # Strict 5-fold CV weight optimization so ensemble WLL is 100% honest out-of-fold!
    oof_probs = np.zeros_like(prob_list[0])
    fold_weights: list[np.ndarray] = []
    for k in range(n_folds):
        va_mask = (np.arange(n) % n_folds) == k
        tr_mask = ~va_mask
        w_k = _fit_simplex_weights(y_true_ref[tr_mask], [p[tr_mask] for p in prob_list])
        fold_weights.append(w_k)
        oof_probs[va_mask] = sum(float(w_k[i]) * prob_list[i][va_mask] for i in range(len(prob_list)))

    mean_weights = {rid: round(float(np.mean([fw[i] for fw in fold_weights])), 4) for i, rid in enumerate(run_ids)}
    metrics = compute_rsna_metrics(y_true_ref, oof_probs, study_ids_ref)
    preds_df = predictions_to_dataframe(study_ids_ref, y_true_ref, oof_probs)

    # Paired study-level bootstrap against the best individual member
    member_wlls = [compute_study_weighted_log_loss(y_true_ref, p)[1] for p in prob_list]
    best_idx = int(np.argmin(member_wlls))
    boot_vs_best = paired_bootstrap_delta(y_true_ref, prob_list[best_idx], oof_probs, n_boot=1000)

    cfg = {
        "run_id": ensemble_run_id,
        "model_family": "5_diverse_ensemble",
        "arch": "+".join(run_ids),
        "stage": "ensemble",
        "split_eval": "val",
        "device": "cpu",
        "accelerator_name": "5-Fold OOF Ensemble",
        "num_params_m": round(params_sum, 3),
        "best_epoch": 1,
        "train_time_sec": 0.1,
        "infer_ms_per_study": round(infer_ms_sum, 2),
        "member_runs": run_ids,
        "oof_mean_weights": mean_weights,
        "bootstrap_vs_best_member": {"best_member": run_ids[best_idx], **boot_vs_best},
        "notes": notes or f"5-fold OOF diverse ensemble: {mean_weights}",
    }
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
            "epoch_sec": 0.1,
        }
    ]
    save_run_artifacts(
        run_id=ensemble_run_id,
        config=cfg,
        metrics=metrics,
        history_rows=history,
        val_preds_df=preds_df,
        experiments_dir=exp_dir,
    )
    return {"metrics": metrics, "weights": mean_weights, "bootstrap_vs_best_member": boot_vs_best}
