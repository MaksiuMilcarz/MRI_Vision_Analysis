"""Verifier-first RSNA 2024 evaluation metrics, calibration, error slicing & paired bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.preprocess.curate import CONDITIONS, LEVELS, TARGET_COLUMNS

# Official RSNA 2024 severity sample weights (Normal/Mild=1, Moderate=2, Severe=4)
RSNA_CLASS_WEIGHTS = np.array([1.0, 2.0, 4.0], dtype=np.float64)
EPS = 1e-7


def _clip_renorm_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    return p / np.sum(p, axis=-1, keepdims=True)


def compute_study_weighted_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute per-study and overall RSNA sample-weighted log-loss + any_severe_spinal term.

    Args:
        y_true: `(N, 25)` ints in `{-1, 0, 1, 2}` (`-1` = missing/masked).
        y_prob: `(N, 25, 3)` predicted class probabilities.

    Returns:
        `(per_study_wll, official_rsna_wll, plain_log_loss)`.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = _clip_renorm_probs(y_prob)
    n, t = y.shape
    assert t == 25 and p.shape == (n, 25, 3)

    valid = y >= 0
    y_safe = np.where(valid, y, 0)
    p_true = np.take_along_axis(p, y_safe[..., None], axis=-1)[..., 0]
    ce = -np.log(p_true)
    weights = np.where(valid, RSNA_CLASS_WEIGHTS[y_safe], 0.0)

    # Per-study sample-weighted log loss across its 25 targets
    study_num = np.sum(ce * weights, axis=1)
    study_den = np.maximum(np.sum(weights, axis=1), EPS)
    per_study_wll = study_num / study_den

    # Global per-target weighted log loss (across 25 targets) + official any_severe_spinal term
    spinal_idx = [i for i, col in enumerate(TARGET_COLUMNS) if col.startswith("spinal_canal_stenosis_")]
    any_sev_valid = np.any(y[:, spinal_idx] >= 0, axis=1)
    any_sev_true = np.any(y[:, spinal_idx] == 2, axis=1).astype(np.float64)
    # Probability that at least one lumbar level has severe central spinal canal stenosis
    p_not_sev = np.prod(1.0 - p[:, spinal_idx, 2], axis=1)
    any_sev_prob = np.clip(1.0 - p_not_sev, EPS, 1.0 - EPS)
    any_sev_ce = -(any_sev_true * np.log(any_sev_prob) + (1.0 - any_sev_true) * np.log(1.0 - any_sev_prob))
    any_sev_w = np.where(any_sev_valid, np.where(any_sev_true > 0.5, 4.0, 1.0), 0.0)

    total_num = float(np.sum(ce * weights) + np.sum(any_sev_ce * any_sev_w))
    total_den = float(np.sum(weights) + np.sum(any_sev_w))
    official_rsna_wll = total_num / max(total_den, EPS)

    plain_ll = float(np.sum(ce[valid]) / max(int(np.sum(valid)), 1))
    return per_study_wll, official_rsna_wll, plain_ll


def compute_ece(y_true_flat: np.ndarray, y_prob_flat: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    confs = np.max(y_prob_flat, axis=1)
    preds = np.argmax(y_prob_flat, axis=1)
    correct = (preds == y_true_flat).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float]] = []
    n_total = max(len(y_true_flat), 1)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append({"bin_mid": round(float((lo + hi) / 2), 3), "avg_conf": 0.0, "avg_acc": 0.0, "count": 0})
            continue
        avg_conf = float(np.mean(confs[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (cnt / n_total) * abs(avg_acc - avg_conf)
        bins_out.append(
            {
                "bin_mid": round(float((lo + hi) / 2), 3),
                "avg_conf": round(avg_conf, 4),
                "avg_acc": round(avg_acc, 4),
                "count": cnt,
            }
        )
    return float(ece), bins_out


def compute_rsna_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    study_ids: list[str],
    top_k_worst: int = 20,
) -> dict[str, Any]:
    """Compute comprehensive RSNA 2024 diagnostic metrics, breakdowns, calibration & worst-K failures."""
    y = np.asarray(y_true, dtype=np.int64)
    p = _clip_renorm_probs(y_prob)
    per_study_wll, official_wll, plain_ll = compute_study_weighted_log_loss(y, p)

    valid = y >= 0
    y_flat = y[valid]
    p_flat = p[valid]
    pred_flat = np.argmax(p_flat, axis=1)

    overall_acc = float(np.mean(pred_flat == y_flat))
    macro_f1 = float(f1_score(y_flat, pred_flat, labels=[0, 1, 2], average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_flat, pred_flat, labels=[0, 1, 2], average="weighted", zero_division=0))
    recalls = recall_score(y_flat, pred_flat, labels=[0, 1, 2], average=None, zero_division=0)
    precs = precision_score(y_flat, pred_flat, labels=[0, 1, 2], average=None, zero_division=0)
    f1s = f1_score(y_flat, pred_flat, labels=[0, 1, 2], average=None, zero_division=0)
    cm = confusion_matrix(y_flat, pred_flat, labels=[0, 1, 2]).tolist()
    ece, cal_bins = compute_ece(y_flat, p_flat, n_bins=10)

    # Per-target (25) detailed table
    per_target: list[dict[str, Any]] = []
    for t_idx, col in enumerate(TARGET_COLUMNS):
        cond = next(c for c in CONDITIONS if col.startswith(c + "_"))
        lvl = col[len(cond) + 1 :]
        m = valid[:, t_idx]
        yt = y[m, t_idx]
        pt = p[m, t_idx]
        if len(yt) == 0:
            continue
        pr = np.argmax(pt, axis=1)
        p_corr = np.take_along_axis(pt, yt[:, None], axis=1)[:, 0]
        wt = RSNA_CLASS_WEIGHTS[yt]
        t_wll = float(np.sum(-np.log(p_corr) * wt) / np.maximum(np.sum(wt), EPS))
        sev_mask = yt == 2
        sev_rec = float(np.mean(pr[sev_mask] == 2)) if np.any(sev_mask) else np.nan
        per_target.append(
            {
                "target": col,
                "condition": cond,
                "level": lvl,
                "n_valid": int(len(yt)),
                "n_severe": int(np.sum(sev_mask)),
                "accuracy": round(float(np.mean(pr == yt)), 4),
                "macro_f1": round(float(f1_score(yt, pr, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
                "severe_recall": None if np.isnan(sev_rec) else round(sev_rec, 4),
                "weighted_log_loss": round(t_wll, 4),
            }
        )

    # Per-condition (5) summary
    per_condition: dict[str, dict[str, float]] = {}
    for cond in CONDITIONS:
        c_idx = [i for i, col in enumerate(TARGET_COLUMNS) if col.startswith(cond + "_")]
        m = valid[:, c_idx]
        yc = y[:, c_idx][m]
        pc = p[:, c_idx][m]
        prc = np.argmax(pc, axis=1)
        p_corr = np.take_along_axis(pc, yc[:, None], axis=1)[:, 0]
        wc = RSNA_CLASS_WEIGHTS[yc]
        c_wll = float(np.sum(-np.log(p_corr) * wc) / np.maximum(np.sum(wc), EPS))
        c_rec = recall_score(yc, prc, labels=[0, 1, 2], average=None, zero_division=0)
        per_condition[cond] = {
            "accuracy": round(float(np.mean(prc == yc)), 4),
            "macro_f1": round(float(f1_score(yc, prc, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
            "severe_recall": round(float(c_rec[2]), 4),
            "moderate_recall": round(float(c_rec[1]), 4),
            "weighted_log_loss": round(c_wll, 4),
        }

    # Per-level (5) summary
    per_level: dict[str, dict[str, float]] = {}
    for lvl in LEVELS:
        l_idx = [i for i, col in enumerate(TARGET_COLUMNS) if col.endswith("_" + lvl)]
        m = valid[:, l_idx]
        yl = y[:, l_idx][m]
        pl = p[:, l_idx][m]
        prl = np.argmax(pl, axis=1)
        p_corr = np.take_along_axis(pl, yl[:, None], axis=1)[:, 0]
        wl = RSNA_CLASS_WEIGHTS[yl]
        l_wll = float(np.sum(-np.log(p_corr) * wl) / np.maximum(np.sum(wl), EPS))
        l_rec = recall_score(yl, prl, labels=[0, 1, 2], average=None, zero_division=0)
        per_level[lvl] = {
            "accuracy": round(float(np.mean(prl == yl)), 4),
            "macro_f1": round(float(f1_score(yl, prl, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
            "severe_recall": round(float(l_rec[2]), 4),
            "weighted_log_loss": round(l_wll, 4),
        }

    # Worst-K studies table for rapid error analysis
    order = np.argsort(-per_study_wll)[:top_k_worst]
    worst_studies: list[dict[str, Any]] = []
    for idx in order:
        yi = y[idx]
        pi = p[idx]
        pri = np.argmax(pi, axis=1)
        vi = yi >= 0
        # Find worst single target on this study
        ce_i = np.zeros(25, dtype=np.float64)
        for t_i in range(25):
            if vi[t_i]:
                ce_i[t_i] = -np.log(pi[t_i, yi[t_i]]) * RSNA_CLASS_WEIGHTS[yi[t_i]]
        top_t = int(np.argmax(ce_i))
        sev_true = int(np.sum(yi == 2))
        sev_missed = int(np.sum((yi == 2) & (pri != 2)))
        worst_studies.append(
            {
                "study_id": str(study_ids[idx]),
                "weighted_log_loss": round(float(per_study_wll[idx]), 4),
                "n_severe_true": sev_true,
                "n_severe_missed": sev_missed,
                "worst_target": TARGET_COLUMNS[top_t],
                "worst_true_class": int(yi[top_t]),
                "worst_pred_class": int(pri[top_t]),
            }
        )

    return {
        "n_studies": int(len(study_ids)),
        "rsna_weighted_log_loss": round(float(official_wll), 5),
        "plain_log_loss": round(float(plain_ll), 5),
        "accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "normal_recall": round(float(recalls[0]), 4),
        "moderate_recall": round(float(recalls[1]), 4),
        "severe_recall": round(float(recalls[2]), 4),
        "normal_precision": round(float(precs[0]), 4),
        "moderate_precision": round(float(precs[1]), 4),
        "severe_precision": round(float(precs[2]), 4),
        "normal_f1": round(float(f1s[0]), 4),
        "moderate_f1": round(float(f1s[1]), 4),
        "severe_f1": round(float(f1s[2]), 4),
        "ece": round(ece, 4),
        "confusion_matrix": cm,
        "calibration_bins": cal_bins,
        "per_condition": per_condition,
        "per_level": per_level,
        "per_target": per_target,
        "worst_studies": worst_studies,
    }


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired study-level bootstrap on RSNA weighted log-loss (`delta = B - A`; < 0 means B wins)."""
    loss_a, _, _ = compute_study_weighted_log_loss(y_true, prob_a)
    loss_b, _, _ = compute_study_weighted_log_loss(y_true, prob_b)
    diff = loss_b - loss_a
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = np.mean(diff[idx], axis=1)
    return {
        "mean_delta": round(float(np.mean(diff)), 5),
        "ci95_low": round(float(np.percentile(boot_deltas, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_deltas, 97.5)), 5),
        "prob_b_better": round(float(np.mean(boot_deltas < 0.0)), 4),
    }


def predictions_to_dataframe(
    study_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """Serialize validation predictions cleanly to a compact flat DataFrame for Parquet storage."""
    rows: list[dict[str, Any]] = []
    for i, stid in enumerate(study_ids):
        row: dict[str, Any] = {"study_id": str(stid)}
        for t_i, col in enumerate(TARGET_COLUMNS):
            row[f"y_{col}"] = int(y_true[i, t_i])
            row[f"p0_{col}"] = round(float(y_prob[i, t_i, 0]), 5)
            row[f"p1_{col}"] = round(float(y_prob[i, t_i, 1]), 5)
            row[f"p2_{col}"] = round(float(y_prob[i, t_i, 2]), 5)
        rows.append(row)
    return pd.DataFrame(rows)


def dataframe_to_predictions(df: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Reconstruct `(study_ids, y_true, y_prob)` arrays from a saved `val_predictions.parquet`."""
    study_ids = df["study_id"].astype(str).tolist()
    n = len(df)
    y_true = np.zeros((n, 25), dtype=np.int64)
    y_prob = np.zeros((n, 25, 3), dtype=np.float64)
    for t_i, col in enumerate(TARGET_COLUMNS):
        y_true[:, t_i] = df[f"y_{col}"].to_numpy(dtype=np.int64)
        y_prob[:, t_i, 0] = df[f"p0_{col}"].to_numpy(dtype=np.float64)
        y_prob[:, t_i, 1] = df[f"p1_{col}"].to_numpy(dtype=np.float64)
        y_prob[:, t_i, 2] = df[f"p2_{col}"].to_numpy(dtype=np.float64)
    return study_ids, y_true, y_prob
