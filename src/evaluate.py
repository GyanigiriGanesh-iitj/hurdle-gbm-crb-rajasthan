"""
AeroCast :: Evaluation & Verification Suite
===========================================
Implements scale-free headline metrics (MASE vs persistence), baseline comparisons,
extreme zero-inflation verification scores, R2 with strict undefined-null policy,
and block-bootstrap 95% confidence intervals.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, precision_recall_curve, auc, f1_score,
    precision_score, recall_score, brier_score_loss
)


def compute_contingency_scores(y_true_binary: np.ndarray, y_pred_binary: np.ndarray) -> dict:
    """POD (hit rate), FAR (false alarm ratio), and CSI (critical success index / threat score)."""
    hits = int(np.sum((y_true_binary == 1) & (y_pred_binary == 1)))
    misses = int(np.sum((y_true_binary == 1) & (y_pred_binary == 0)))
    false_alarms = int(np.sum((y_true_binary == 0) & (y_pred_binary == 1)))
    correct_negs = int(np.sum((y_true_binary == 0) & (y_pred_binary == 0)))

    pod = float(hits / (hits + misses)) if (hits + misses) > 0 else 0.0
    far = float(false_alarms / (hits + false_alarms)) if (hits + false_alarms) > 0 else 0.0
    csi = float(hits / (hits + misses + false_alarms)) if (hits + misses + false_alarms) > 0 else 0.0

    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_negs,
        "POD": round(pod, 4),
        "FAR": round(far, 4),
        "CSI": round(csi, 4)
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persistence: np.ndarray,
    p_occurrence: np.ndarray = None,
    threshold: float = 0.5
) -> dict:
    """Compute comprehensive scale-dependent and scale-free metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_persistence = np.asarray(y_persistence, dtype=np.float64)
    n = len(y_true)

    # 1. Scale-dependent metrics
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mse = float(mean_squared_error(y_true, y_pred))

    # 2. Persistence baseline metrics
    mae_pers = float(mean_absolute_error(y_true, y_persistence))
    mse_pers = float(mean_squared_error(y_true, y_persistence))

    # 3. MASE (Mean Absolute Scaled Error)
    # If persistence error is 0 (e.g. constant zero district)
    if mae_pers < 1e-12:
        mase = 1.0 if mae < 1e-12 else 999.0
    else:
        mase = float(mae / mae_pers)

    # 4. Skill score vs persistence: 1 - MSE_model / MSE_persistence
    if mse_pers < 1e-12:
        skill_score = 0.0 if mse < 1e-12 else -999.0
    else:
        skill_score = float(1.0 - (mse / mse_pers))

    model_beats_persistence = bool(mae < mae_pers)

    # 5. R2 with strict undefined-as-null rule
    var_y = float(np.var(y_true))
    if var_y < 1e-12:
        r2 = None  # Undefined by mathematical definition
    else:
        r2 = float(r2_score(y_true, y_pred))

    # 6. R2 on non-zero days only
    pos_mask = y_true > 0
    if pos_mask.sum() > 2:
        y_true_pos = y_true[pos_mask]
        y_pred_pos = y_pred[pos_mask]
        var_pos = float(np.var(y_true_pos))
        if var_pos > 1e-12:
            r2_nonzero = float(r2_score(y_true_pos, y_pred_pos))
            mae_nonzero = float(mean_absolute_error(y_true_pos, y_pred_pos))
        else:
            r2_nonzero = None
            mae_nonzero = float(mean_absolute_error(y_true_pos, y_pred_pos))
    else:
        r2_nonzero = None
        mae_nonzero = None

    # 7. Occurrence classification metrics
    true_active = (y_true > 0).astype(int)
    pred_active = (y_pred > 0).astype(int)

    f1 = float(f1_score(true_active, pred_active, zero_division=0))
    prec = float(precision_score(true_active, pred_active, zero_division=0))
    rec = float(recall_score(true_active, pred_active, zero_division=0))
    contingency = compute_contingency_scores(true_active, pred_active)
    pod = contingency["POD"]
    far = contingency["FAR"]
    csi = contingency["CSI"]

    # Hard rule: If positive emission days occurred but POD == 0, the model has no operational skill
    # (declined to forecast / constant-zero degeneracy).
    n_true_pos = int(true_active.sum())
    no_operational_skill = bool(n_true_pos > 0 and (pod is None or pod == 0.0))
    if n_true_pos == 0:
        no_operational_skill = True  # Quiescent regime (zero events present)

    # If probability of occurrence was provided
    roc_auc = None
    pr_auc = None
    brier = None
    if p_occurrence is not None:
        p_occ = np.clip(np.asarray(p_occurrence, dtype=np.float64), 0.0, 1.0)
        brier = float(brier_score_loss(true_active, p_occ))
        if len(np.unique(true_active)) > 1:
            try:
                roc_auc = float(roc_auc_score(true_active, p_occ))
                pr_p, pr_r, _ = precision_recall_curve(true_active, p_occ)
                pr_auc = float(auc(pr_r, pr_p))
            except Exception:
                pass

    return {
        "n_samples": n,
        "target_variance": round(var_y, 8),
        "target_mean": round(float(np.mean(y_true)), 6),
        "zero_fraction": round(float((y_true == 0).sum() / n), 4),
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "MAE_persistence": round(mae_pers, 6),
        "RMSE_persistence": round(float(np.sqrt(mse_pers)), 6),
        "MASE": round(mase, 4),
        "skill_score_vs_persistence": round(skill_score, 4),
        "beats_persistence": model_beats_persistence,
        "no_operational_skill": no_operational_skill,
        "R2": round(r2, 4) if r2 is not None else None,
        "R2_nonzero": round(r2_nonzero, 4) if r2_nonzero is not None else None,
        "MAE_nonzero": round(mae_nonzero, 6) if mae_nonzero is not None else None,
        "F1_occurrence": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "ROC_AUC": round(roc_auc, 4) if roc_auc is not None else None,
        "PR_AUC": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score": round(brier, 6) if brier is not None else None,
        "POD": pod,
        "FAR": far,
        "CSI": csi
    }


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persistence: np.ndarray,
    block_size: int = 30,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42
) -> dict:
    """Compute block-bootstrap 95% confidence intervals (respecting autocorrelation)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))

    boot_mase = []
    boot_mae = []
    boot_rmse = []
    boot_r2 = []

    for _ in range(n_bootstraps):
        start_indices = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        indices = np.concatenate([np.arange(idx, min(n, idx + block_size)) for idx in start_indices])[:n]

        yt_b = y_true[indices]
        yp_b = y_pred[indices]
        y_pers_b = y_persistence[indices]

        mae_b = np.mean(np.abs(yt_b - yp_b))
        mae_pers_b = np.mean(np.abs(yt_b - y_pers_b))
        rmse_b = np.sqrt(np.mean((yt_b - yp_b) ** 2))

        mase_b = mae_b / mae_pers_b if mae_pers_b > 1e-12 else 1.0

        var_b = np.var(yt_b)
        r2_b = r2_score(yt_b, yp_b) if var_b > 1e-12 else np.nan

        boot_mase.append(mase_b)
        boot_mae.append(mae_b)
        boot_rmse.append(rmse_b)
        if not np.isnan(r2_b):
            boot_r2.append(r2_b)

    low_p = (alpha / 2.0) * 100
    high_p = (1.0 - alpha / 2.0) * 100

    ci_res = {
        "MASE_ci": [round(float(np.percentile(boot_mase, low_p)), 4), round(float(np.percentile(boot_mase, high_p)), 4)],
        "MAE_ci": [round(float(np.percentile(boot_mae, low_p)), 6), round(float(np.percentile(boot_mae, high_p)), 6)],
        "RMSE_ci": [round(float(np.percentile(boot_rmse, low_p)), 6), round(float(np.percentile(boot_rmse, high_p)), 6)]
    }

    if boot_r2:
        ci_res["R2_ci"] = [round(float(np.percentile(boot_r2, low_p)), 4), round(float(np.percentile(boot_r2, high_p)), 4)]
    else:
        ci_res["R2_ci"] = None

    return ci_res
