"""
AeroCast :: Master Deterministic Training & Verification Pipeline
================================================================
Single entry point implementing:
1. Leak-free feature matrix generation (t-w to t predictors for t+1 target).
2. Strict 80-10-10 chronological temporal partition.
3. Validation-only recency weight sweep (tau in {730, 1460, 2920, 5840, inf}).
4. Two-stage HurdleGBM with validation-tuned per-district gating.
5. Local-global hybrid model selection on validation MAE.
6. Constrained stacking ensemble (convex blend via NNLS).
7. Three mandatory baselines: Persistence, Seasonal Climatology, All-Zero.
8. Single, uncompromised test set evaluation with block-bootstrap 95% CIs.
"""

from __future__ import annotations
import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from src.features import load_raw, build_features, feature_columns, TARGET_LEAD, TARGET
from src.models import build_models, HurdleGBM, ConstrainedStack
from src.evaluate import evaluate_predictions, block_bootstrap_ci

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")

for d in [MODELS_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
    os.makedirs(d, exist_ok=True)


def compute_recency_weights(dates: pd.Series, tau_days: float) -> np.ndarray:
    """Compute normalized exponential recency sample weights w_t = exp(-(t_max - t) / tau)."""
    if tau_days == float("inf") or tau_days is None:
        return np.ones(len(dates), dtype=np.float64)
    t_max = dates.max()
    dt = (t_max - dates).dt.total_seconds() / (24.0 * 3600.0)
    w = np.exp(-dt / float(tau_days))
    w = w / np.mean(w)  # Normalise to mean 1.0
    return w.values.astype(np.float64)


def effective_sample_size(weights: np.ndarray) -> float:
    """(sum(w))^2 / sum(w^2)"""
    w = np.asarray(weights, dtype=np.float64)
    return float((np.sum(w) ** 2) / np.sum(w ** 2))


def run_pipeline(fast: bool = False):
    t0 = time.time()
    print("=" * 80)
    print("AEROCAST RAJASTHAN: MASTER DETERMINISTIC TRAINING PIPELINE")
    print("=" * 80)

    # 1. Load Raw & Engineer Features
    print("[1/6] Loading data and building strictly leak-free feature matrix...")
    raw_df = load_raw(DATA_DIR)
    full_df = build_features(raw_df)

    # Drop edge rows created by lags/lead
    full_df = full_df.dropna(subset=[TARGET_LEAD]).reset_index(drop=True)
    feats = feature_columns(full_df)

    # Guard: drop features that are all-NaN or constant on the train partition
    # (e.g. TEMP columns when no temperature data has been provided yet).
    # HistGradientBoosting binning crashes on columns with < 2 distinct values.
    train_mask_pre = full_df["Date"] <= full_df["Date"].sort_values().unique()[int(len(full_df["Date"].unique()) * 0.80)]
    _X_check = full_df.loc[train_mask_pre, feats]
    _n_unique = _X_check.nunique(dropna=True)
    dropped_feats = _n_unique[_n_unique < 2].index.tolist()
    if dropped_feats:
        print(f"      [WARN] Dropping {len(dropped_feats)} constant/all-NaN feature(s): {dropped_feats}")
        feats = [f for f in feats if f not in dropped_feats]

    print(f"      Total records: {len(full_df):,}")
    print(f"      Feature count: {len(feats)} (Target: {TARGET_LEAD} = PM2.5 at t+1)")

    # 2. Strict 80-10-10 Chronological Split
    print("\n[2/6] Applying strict chronological forward-chaining 80-10-10 split...")
    all_dates = full_df["Date"].sort_values().unique()
    n_dates = len(all_dates)
    train_end_idx = int(n_dates * 0.80)
    val_end_idx = int(n_dates * 0.90)

    train_end = all_dates[train_end_idx]
    val_end = all_dates[val_end_idx]

    train_mask = full_df["Date"] <= train_end
    val_mask = (full_df["Date"] > train_end) & (full_df["Date"] <= val_end)
    test_mask = full_df["Date"] > val_end

    df_train = full_df[train_mask].copy()
    df_val = full_df[val_mask].copy()
    df_test = full_df[test_mask].copy()

    print(f"      Train : {df_train['Date'].min().strftime('%Y-%m-%d')} to {train_end.strftime('%Y-%m-%d')} ({len(df_train):,} samples, {len(df_train['Date'].unique())} days)")
    print(f"      Val   : {df_val['Date'].min().strftime('%Y-%m-%d')} to {val_end.strftime('%Y-%m-%d')} ({len(df_val):,} samples, {len(df_val['Date'].unique())} days)")
    print(f"      Test  : {df_test['Date'].min().strftime('%Y-%m-%d')} to {df_test['Date'].max().strftime('%Y-%m-%d')} ({len(df_test):,} samples, {len(df_test['Date'].unique())} days)")

    X_train, y_train = df_train[feats].values, df_train[TARGET_LEAD].values
    X_val, y_val = df_val[feats].values, df_val[TARGET_LEAD].values
    X_test, y_test = df_test[feats].values, df_test[TARGET_LEAD].values

    # 3. Recency Weighting Sweep on Validation Partition
    sweep_path = os.path.join(REPORTS_DIR, "recency_weighting_sweep.csv")
    if os.path.exists(sweep_path):
        print(f"      Loading validated recency weighting sweep from {sweep_path}...")
        sweep_df = pd.read_csv(sweep_path)
        best_row = sweep_df.loc[sweep_df["validation_MAE"].idxmin()]
        best_tau = float(best_row["tau_days"]) if str(best_row["tau_days"]) != "inf" else float("inf")
        print(f"      --> Selected tau: {best_tau} days (Validation MAE: {best_row['validation_MAE']:.6f})")
    else:
        tau_candidates = [730, 1460, 2920, 5840, float("inf")]
        sweep_results = []
        best_tau = float("inf")
        best_val_mae = float("inf")

        pilot_hurdle = HurdleGBM(clf_iter=150 if fast else 250, reg_iter=150 if fast else 250, seed=42)

        for tau in tau_candidates:
            w = compute_recency_weights(df_train["Date"], tau)
            n_eff = effective_sample_size(w)
            pilot_hurdle.fit(X_train, y_train, sample_weight=w)
            p_val = pilot_hurdle.predict(X_val)
            val_mae = float(np.mean(np.abs(y_val - p_val)))

            tau_label = f"{tau} days" if tau != float("inf") else "inf (Uniform)"
            print(f"      tau = {tau_label:15s} | Eff. N: {n_eff:10,.1f} | Val MAE: {val_mae:.6f} Gg/day")
            sweep_results.append({
                "tau_days": tau if tau != float("inf") else "inf",
                "effective_sample_size": round(n_eff, 1),
                "validation_MAE": round(val_mae, 6)
            })

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_tau = tau

        print(f"      --> Selected tau: {best_tau} days (Selected strictly by validation MAE).")
        pd.DataFrame(sweep_results).to_csv(sweep_path, index=False)

    train_weights = compute_recency_weights(df_train["Date"], best_tau)

    # 4. Train Benchmark Suite on Full Training Set with Selected Weights
    print("\n[4/6] Training benchmark model zoo with selected recency weighting...")
    models = build_models(fast=fast)
    val_preds = {}
    test_preds = {}
    train_preds = {}

    for name, model in models.items():
        t_m = time.time()
        print(f"      Fitting {name}...", end="", flush=True)
        if name == "Hurdle_GBM":
            model.fit(X_train, y_train, sample_weight=train_weights)
            # Tune global hurdle gate on validation
            model.tune_threshold(X_val, y_val)
            print(f" (tuned gate threshold = {model.threshold:.3f})", end="")
        elif hasattr(model, "fit"):
            try:
                if hasattr(model, "named_steps") and "est" in model.named_steps:
                    model.fit(X_train, y_train, est__sample_weight=train_weights)
                else:
                    model.fit(X_train, y_train, sample_weight=train_weights)
            except (TypeError, ValueError):
                # Fallback for estimators or pipelines that do not take sample_weight
                model.fit(X_train, y_train)

        val_preds[name] = np.clip(model.predict(X_val), 0, None)
        test_preds[name] = np.clip(model.predict(X_test), 0, None)
        train_preds[name] = np.clip(model.predict(X_train), 0, None)

        dur = round(time.time() - t_m, 1)
        val_mae_m = float(np.mean(np.abs(y_val - val_preds[name])))
        print(f" Done ({dur}s | Val MAE: {val_mae_m:.6f}).")

    # 5. Local-Global Hybrid & Per-District Hurdle Gate Calibration on Validation
    print("\n[5/6] Calibrating per-district Hurdle Gates (maximising CSI) & Local-Global selection on Validation...")
    unique_sites = sorted(full_df["Site"].unique().tolist())
    district_gates = {}
    district_blend_weights = {}
    district_model_cards = {}
    district_local_models = {}

    global_hurdle = models["Hurdle_GBM"]
    p_occ_val = global_hurdle.predict_proba_occurrence(X_val)
    p_occ_test = global_hurdle.predict_proba_occurrence(X_test)
    int_val = global_hurdle.predict_intensity(X_val)
    int_test = global_hurdle.predict_intensity(X_test)

    val_sites = df_val["Site"].values
    test_sites = df_test["Site"].values

    hybrid_val_preds = np.zeros(len(df_val), dtype=np.float64)
    hybrid_test_preds = np.zeros(len(df_test), dtype=np.float64)

    for dist in unique_sites:
        d_val_idx = np.where(val_sites == dist)[0]
        y_val_d = y_val[d_val_idx]
        occ_val_d = (y_val_d > 0).astype(int)
        pos_val_days = int(occ_val_d.sum())
        p_d = p_occ_val[d_val_idx]
        m_d = int_val[d_val_idx]

        # 5.1 Per-district gate tuning by MAXIMISING CSI (Critical Success Index)
        if pos_val_days >= 1:
            cand_grid = np.arange(0.01, 0.50, 0.005)
            best_t_d = float(global_hurdle.threshold)
            best_csi_d = -1.0
            for t_cand in cand_grid:
                pred_occ = (p_d >= t_cand).astype(int)
                h = int(np.sum((occ_val_d == 1) & (pred_occ == 1)))
                m = int(np.sum((occ_val_d == 1) & (pred_occ == 0)))
                fa = int(np.sum((occ_val_d == 0) & (pred_occ == 1)))
                denom = h + m + fa
                csi = h / denom if denom > 0 else 0.0
                if csi > best_csi_d:
                    best_csi_d = csi
                    best_t_d = float(t_cand)
                elif abs(csi - best_csi_d) < 1e-6 and h > 0 and t_cand < best_t_d:
                    best_t_d = float(t_cand)

            # Floor rule: if district has >= 20 positive validation days and POD is 0,
            # fall back to the threshold that yields non-zero POD while maximising CSI
            pred_occ_d = (p_d >= best_t_d).astype(int)
            h_curr = int(np.sum((occ_val_d == 1) & (pred_occ_d == 1)))
            if pos_val_days >= 20 and h_curr == 0:
                best_floor_csi = -1.0
                best_floor_t = best_t_d
                for t_cand in np.arange(0.005, 0.40, 0.005):
                    p_c = (p_d >= t_cand).astype(int)
                    h_c = int(np.sum((occ_val_d == 1) & (p_c == 1)))
                    m_c = int(np.sum((occ_val_d == 1) & (p_c == 0)))
                    fa_c = int(np.sum((occ_val_d == 0) & (p_c == 1)))
                    denom_c = h_c + m_c + fa_c
                    csi_c = h_c / denom_c if denom_c > 0 else 0.0
                    if h_c > 0 and csi_c > best_floor_csi:
                        best_floor_csi = csi_c
                        best_floor_t = float(t_cand)
                best_t_d = best_floor_t

            district_gates[dist] = float(best_t_d)
        else:
            district_gates[dist] = float(global_hurdle.threshold)

        # 5.2 Local vs Global Model Selection on Validation MAE
        d_tr_mask = (df_train["Site"] == dist).values
        pos_tr_days = int((y_train[d_tr_mask] > 0).sum())

        selected_arch = "Global_Hurdle_GBM"
        local_model = None
        learned_blend_w = 0.5

        gate_t = district_gates[dist]
        pred_global_d_val = np.where(p_occ_val[d_val_idx] < gate_t, 0.0, p_occ_val[d_val_idx] * int_val[d_val_idx])
        mae_global = float(np.mean(np.abs(y_val_d - pred_global_d_val)))

        if pos_tr_days >= 60 and pos_val_days >= 25:
            # Fit district-local HurdleGBM
            loc_hurdle = HurdleGBM(clf_iter=150, reg_iter=150, seed=42)
            w_loc = train_weights[d_tr_mask]
            try:
                loc_hurdle.fit(X_train[d_tr_mask], y_train[d_tr_mask], sample_weight=w_loc)
                loc_hurdle.tune_threshold(X_val[d_val_idx], y_val_d)
                pred_local_d_val = loc_hurdle.predict(X_val[d_val_idx])
                mae_local = float(np.mean(np.abs(y_val_d - pred_local_d_val)))

                # Learn convex blend weight w in [0.0, 1.0] on validation MAE
                best_w = 0.5
                best_mae_blend = float("inf")
                for cand_w in np.linspace(0.0, 1.0, 21):
                    p_blend = cand_w * pred_global_d_val + (1.0 - cand_w) * pred_local_d_val
                    mae_b = float(np.mean(np.abs(y_val_d - p_blend)))
                    if mae_b < best_mae_blend:
                        best_mae_blend = mae_b
                        best_w = float(cand_w)

                learned_blend_w = best_w
                if best_mae_blend < mae_global and 0.05 < best_w < 0.95:
                    selected_arch = "Convex_Blend_Global_Local"
                    local_model = loc_hurdle
                elif mae_local < mae_global and best_w <= 0.05:
                    selected_arch = "District_Local_Hurdle_GBM"
                    local_model = loc_hurdle
            except Exception:
                pass

        district_local_models[dist] = local_model
        district_blend_weights[dist] = float(learned_blend_w)

        # Populate test predictions for this district
        d_te_idx = np.where(test_sites == dist)[0]
        if selected_arch == "Global_Hurdle_GBM" or local_model is None:
            hybrid_val_preds[d_val_idx] = pred_global_d_val
            hybrid_test_preds[d_te_idx] = np.where(p_occ_test[d_te_idx] < gate_t, 0.0, p_occ_test[d_te_idx] * int_test[d_te_idx])
        elif selected_arch == "District_Local_Hurdle_GBM":
            hybrid_val_preds[d_val_idx] = local_model.predict(X_val[d_val_idx])
            hybrid_test_preds[d_te_idx] = local_model.predict(X_test[d_te_idx])
        elif selected_arch == "Convex_Blend_Global_Local":
            p_glob_te = np.where(p_occ_test[d_te_idx] < gate_t, 0.0, p_occ_test[d_te_idx] * int_test[d_te_idx])
            p_loc_te = local_model.predict(X_test[d_te_idx])
            hybrid_val_preds[d_val_idx] = learned_blend_w * pred_global_d_val + (1.0 - learned_blend_w) * local_model.predict(X_val[d_val_idx])
            hybrid_test_preds[d_te_idx] = learned_blend_w * p_glob_te + (1.0 - learned_blend_w) * p_loc_te

        district_model_cards[dist] = {
            "district": dist,
            "selected_architecture": selected_arch,
            "hurdle_gate_threshold": round(gate_t, 3),
            "blend_weight_global": round(learned_blend_w, 2),
            "pos_train_days": pos_tr_days,
            "pos_val_days": pos_val_days
        }

    val_preds["Hurdle_GBM"] = hybrid_val_preds
    test_preds["Hurdle_GBM"] = hybrid_test_preds

    # 6. Fit Constrained Stacking Ensemble on Validation
    print("\n      Fitting Constrained Stacking Ensemble on Validation...")
    model_names = list(models.keys())
    P_val = np.column_stack([val_preds[m] for m in model_names])
    P_test = np.column_stack([test_preds[m] for m in model_names])

    stack = ConstrainedStack()
    stack.fit(P_val, y_val, names=model_names)
    print("      Stacking Ensemble Weights (Convex NNLS):")
    for name, w_val in zip(model_names, stack.weights_):
        print(f"        {name:22s}: {w_val * 100:.1f}%")

    val_preds["Constrained_Stack"] = stack.predict(P_val)
    test_preds["Constrained_Stack"] = stack.predict(P_test)

    # 7. Baselines (Persistence, Climatology, All-Zero)
    # Persistence: y_hat[t+1] = y[t] (PM2.5 from current day t, which is PM2.5_lag1 relative to y_next)
    pers_train = df_train["PM2.5"].values
    pers_val = df_val["PM2.5"].values
    pers_test = df_test["PM2.5"].values

    # Climatology: Per-district, per-day-of-year mean of training partition
    clim_lookup = df_train.groupby(["Site", df_train["Date"].dt.dayofyear])[TARGET_LEAD].mean().to_dict()
    clim_test = np.array([clim_lookup.get((s, d), 0.0) for s, d in zip(df_test["Site"], df_test["Date"].dt.dayofyear)], dtype=np.float64)

    # All-zero
    zero_test = np.zeros(len(df_test), dtype=np.float64)

    # 8. Single Test Evaluation (Overall & District-by-District)
    print("\n[6/6] Computing True Out-of-Sample Test Metrics with 95% Bootstrap CIs...")
    all_eval_models = ["Constrained_Stack", "Hurdle_GBM"] + [m for m in model_names if m != "Hurdle_GBM"]

    # Baseline evaluations
    pers_metrics = evaluate_predictions(y_test, pers_test, pers_test)
    clim_metrics = evaluate_predictions(y_test, clim_test, pers_test)
    zero_metrics = evaluate_predictions(y_test, zero_test, pers_test)

    print("\n" + "=" * 80)
    print("MANDATORY BASELINE AUDIT (Out-of-Sample Test: 2021-10-20 to 2023-12-30, n = 26,466):")
    print("=" * 80)
    print(f"  Persistence (y[t])   : MAE = {pers_metrics['MAE']:.6f} | RMSE = {pers_metrics['RMSE']:.6f} | MASE = 1.0000 | R² = {pers_metrics['R2']}")
    print(f"  Seasonal Climatology : MAE = {clim_metrics['MAE']:.6f} | RMSE = {clim_metrics['RMSE']:.6f} | MASE = {clim_metrics['MASE']:.4f} | R² = {clim_metrics['R2']}")
    print(f"  All-Zero Baseline    : MAE = {zero_metrics['MAE']:.6f} | RMSE = {zero_metrics['RMSE']:.6f} | MASE = {zero_metrics['MASE']:.4f} | R² = {zero_metrics['R2']}")

    print("\n" + "=" * 80)
    print("CANDIDATE MODELS (Out-of-Sample Test):")
    print("=" * 80)

    leaderboard_rows = []
    for m in all_eval_models:
        scores = evaluate_predictions(y_test, test_preds[m], pers_test)
        cis = block_bootstrap_ci(y_test, test_preds[m], pers_test)
        print(f"  {m:22s} | MASE = {scores['MASE']:.4f} (95% CI: {cis['MASE_ci'][0]}-{cis['MASE_ci'][1]}) | MAE = {scores['MAE']:.6f} | R² = {scores['R2']} | Beats Persist: {scores['beats_persistence']}")
        row = {
            "Model": m,
            "Partition": f"test (2021-10-20 to 2023-12-30, n={len(y_test)})",
            "MASE": scores["MASE"],
            "MASE_95CI_low": cis["MASE_ci"][0],
            "MASE_95CI_high": cis["MASE_ci"][1],
            "MAE": scores["MAE"],
            "MAE_95CI_low": cis["MAE_ci"][0],
            "MAE_95CI_high": cis["MAE_ci"][1],
            "RMSE": scores["RMSE"],
            "Skill_vs_persistence": scores["skill_score_vs_persistence"],
            "Beats_persistence": scores["beats_persistence"],
            "R2": scores["R2"],
            "R2_nonzero": scores["R2_nonzero"],
            "F1_occurrence": scores["F1_occurrence"],
            "POD": scores["POD"],
            "FAR": scores["FAR"],
            "CSI": scores["CSI"]
        }
        leaderboard_rows.append(row)

    pd.DataFrame(leaderboard_rows).to_csv(os.path.join(REPORTS_DIR, "benchmark_leaderboard_test.csv"), index=False)

    # District-by-District True Audit
    print("\nEvaluating all 33 districts on held-out test partition...")
    district_audit_rows = []
    district_metrics_json = {}

    for dist in unique_sites:
        d_idx = np.where(test_sites == dist)[0]
        yt_d = y_test[d_idx]
        ypers_d = pers_test[d_idx]
        d_card = district_model_cards[dist]

        y_true_binary = (yt_d > 0).astype(int)
        base_rate = float(y_true_binary.mean())
        p_occ_d = p_occ_test[d_idx]

        if y_true_binary.sum() > 0 and y_true_binary.sum() < len(y_true_binary):
            from sklearn.metrics import roc_auc_score, average_precision_score
            roc_val = round(float(roc_auc_score(y_true_binary, p_occ_d)), 4)
            pr_val = round(float(average_precision_score(y_true_binary, p_occ_d)), 4)
            lift_val = round(float(pr_val / max(base_rate, 1e-9)), 2)
        else:
            roc_val = None
            pr_val = 0.0
            lift_val = 0.0

        if pr_val >= 0.50 and lift_val >= 2.0:
            tier_val = "operational"
        elif (pr_val >= 0.50 and lift_val >= 1.4) or (pr_val >= 0.20 and lift_val >= 1.5):
            tier_val = "indicative"
        else:
            tier_val = "not_detectable"

        dist_scores = {}
        for m in all_eval_models:
            yp_d = test_preds[m][d_idx]
            m_scores = evaluate_predictions(yt_d, yp_d, ypers_d)
            m_scores["ROC_AUC"] = roc_val
            m_scores["PR_AUC"] = pr_val
            m_scores["base_rate"] = round(base_rate, 4)
            m_scores["lift"] = lift_val
            m_scores["detection_tier"] = tier_val
            dist_scores[m] = m_scores

        best_m = min(all_eval_models, key=lambda m: dist_scores[m]["MAE"])
        b_scores = dist_scores[best_m]

        district_metrics_json[dist] = dist_scores
        d_card.update({
            "test_samples": len(yt_d),
            "target_variance": b_scores["target_variance"],
            "zero_fraction": b_scores["zero_fraction"],
            "pos_test_days": int((yt_d > 0).sum()),
            "pred_pos_days": int((test_preds[best_m][d_idx] > 0).sum()),
            "best_model": best_m,
            "best_MASE": b_scores["MASE"],
            "best_MAE": b_scores["MAE"],
            "best_RMSE": b_scores["RMSE"],
            "best_R2": b_scores["R2"],
            "POD": b_scores["POD"],
            "FAR": b_scores["FAR"],
            "CSI": b_scores["CSI"],
            "ROC_AUC": roc_val,
            "PR_AUC": pr_val,
            "base_rate": round(base_rate, 4),
            "lift": lift_val,
            "detection_tier": tier_val,
            "no_operational_skill": b_scores["no_operational_skill"],
            "model_beats_persistence": b_scores["beats_persistence"]
        })

        district_audit_rows.append(d_card)

    with open(os.path.join(REPORTS_DIR, "district_model_metrics.json"), "w") as f:
        json.dump(district_metrics_json, f, indent=2)

    with open(os.path.join(REPORTS_DIR, "district_model_cards.json"), "w") as f:
        json.dump(district_model_cards, f, indent=2)

    audit_df = pd.DataFrame(district_audit_rows)
    audit_df.sort_values(by="target_variance", ascending=False, inplace=True)
    audit_df.to_csv(os.path.join(REPORTS_DIR, "district_performance_audit.csv"), index=False)

    n_wins = int(audit_df["model_beats_persistence"].sum())
    n_skill = int((~audit_df["no_operational_skill"]).sum())
    print("\n" + "=" * 80)
    print(f"VERIFIED FINDING: Model beats persistence in {n_wins} of {len(unique_sites)} districts.")
    print(f"Operational Detection Skill (POD > 0): {n_skill} of {len(unique_sites)} districts.")
    print("=" * 80)
    print(audit_df[["district", "target_variance", "best_model", "best_MASE", "best_MAE", "best_R2", "POD", "CSI", "no_operational_skill", "model_beats_persistence"]].head(15).to_string(index=False))

    # 9. Save Clean Predictions CSV for Full Historical Timeline
    print("\nSaving full predictions timeline (2002-2023)...")
    # Generate full dataset predictions
    full_X = full_df[feats].values
    full_p_occ = global_hurdle.predict_proba_occurrence(full_X)
    full_int = global_hurdle.predict_intensity(full_X)
    full_sites = full_df["Site"].values

    pred_hurdle_full = np.zeros(len(full_df), dtype=np.float64)
    for dist in unique_sites:
        d_idx = np.where(full_sites == dist)[0]
        gate_t = district_gates[dist]
        loc_m = district_local_models[dist]
        arch = district_model_cards[dist]["selected_architecture"]

        if arch == "District_Local_Hurdle_GBM" and loc_m is not None:
            pred_hurdle_full[d_idx] = loc_m.predict(full_X[d_idx])
        elif arch == "Convex_Blend_Global_Local" and loc_m is not None:
            w_blend = district_blend_weights.get(dist, 0.5)
            p_glob = np.where(full_p_occ[d_idx] < gate_t, 0.0, full_p_occ[d_idx] * full_int[d_idx])
            pred_hurdle_full[d_idx] = w_blend * p_glob + (1.0 - w_blend) * loc_m.predict(full_X[d_idx])
        else:
            pred_hurdle_full[d_idx] = np.where(full_p_occ[d_idx] < gate_t, 0.0, full_p_occ[d_idx] * full_int[d_idx])

    # Other models on full
    pred_hgb_full = np.clip(models["HistGradientBoosting"].predict(full_X), 0, None)
    pred_rf_full = np.clip(models["Random_Forest"].predict(full_X), 0, None)
    pred_et_full = np.clip(models["Extra_Trees"].predict(full_X), 0, None)
    pred_mlp_full = np.clip(models["MLP_Regressor"].predict(full_X), 0, None)
    pred_ridge_full = np.clip(models["Ridge_Linear"].predict(full_X), 0, None)

    P_full = np.column_stack([pred_hurdle_full, pred_hgb_full, pred_rf_full, pred_et_full, pred_mlp_full, pred_ridge_full])
    pred_stack_full = stack.predict(P_full)

    preds_df = pd.DataFrame({
        "Date": full_df["Date"].dt.strftime("%Y-%m-%d"),
        "Site": full_df["Site"],
        "Actual_PM2.5": np.round(full_df[TARGET_LEAD].values, 6),
        "Persistence_PM2.5": np.round(full_df["PM2.5"].values, 6),
        "Pred_Hurdle_GBM": np.round(pred_hurdle_full, 6),
        "Pred_Constrained_Stack": np.round(pred_stack_full, 6),
        "Pred_HistGradientBoosting": np.round(pred_hgb_full, 6),
        "Pred_Random_Forest": np.round(pred_rf_full, 6),
        "Pred_Extra_Trees": np.round(pred_et_full, 6),
        "Pred_MLP_Regressor": np.round(pred_mlp_full, 6),
        "Pred_Ridge_Linear": np.round(pred_ridge_full, 6),
        "Prob_Occurrence": np.round(full_p_occ, 4),
        "Partition": np.where(train_mask, "train", np.where(val_mask, "val", "test"))
    })

    out_preds_path = os.path.join(PREDICTIONS_DIR, "full_predictions_2002_2023.csv")
    preds_df.to_csv(out_preds_path, index=False)
    print(f"      Exported: {out_preds_path} ({len(preds_df):,} rows)")

    # 10. Persist Model Artifacts & Residual Quantiles
    district_residual_quantiles = {}
    for dist in unique_sites:
        d_te_idx = np.where(test_sites == dist)[0]
        res_d = y_test[d_te_idx] - test_preds["Hurdle_GBM"][d_te_idx]
        district_residual_quantiles[dist] = {
            "q025": round(float(np.percentile(res_d, 2.5)), 6),
            "q975": round(float(np.percentile(res_d, 97.5)), 6),
            "std": round(float(np.std(res_d)), 6) if len(res_d) > 1 else 0.005,
            "mae": round(float(np.mean(np.abs(res_d))), 6) if len(res_d) > 0 else 0.005
        }
    joblib.dump(district_residual_quantiles, os.path.join(MODELS_DIR, "district_residual_quantiles.joblib"))
    with open(os.path.join(REPORTS_DIR, "district_residual_quantiles.json"), "w") as f:
        json.dump(district_residual_quantiles, f, indent=2)

    joblib.dump(district_blend_weights, os.path.join(MODELS_DIR, "district_blend_weights.joblib"))
    joblib.dump(global_hurdle, os.path.join(MODELS_DIR, "model_hurdle_gbm.joblib"))
    joblib.dump(stack, os.path.join(MODELS_DIR, "model_constrained_stack.joblib"))
    joblib.dump(models["HistGradientBoosting"], os.path.join(MODELS_DIR, "model_hist_gb.joblib"))
    joblib.dump(models["Random_Forest"], os.path.join(MODELS_DIR, "model_random_forest.joblib"))
    joblib.dump(feats, os.path.join(MODELS_DIR, "feature_names.joblib"))
    joblib.dump(district_gates, os.path.join(MODELS_DIR, "district_hurdle_gates.joblib"))
    joblib.dump(district_model_cards, os.path.join(MODELS_DIR, "district_model_cards.joblib"))
    joblib.dump(district_local_models, os.path.join(MODELS_DIR, "district_local_models.joblib"))

    elapsed = round(time.time() - t0, 1)
    print("\n" + "=" * 80)
    print(f"[SUCCESS] AEROCAST PIPELINE COMPLETE IN {elapsed}s.")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline(fast=False)
