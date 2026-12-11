# Research Integrity & Verification Standard

This document defines the strict, non-negotiable scientific and algorithmic integrity rules enforced across the AeroCast Rajasthan forecasting repository.

## 1. No Hardcoded Metrics
Every metric reported in this repository — whether displayed in the dashboard, exported to JSON/CSV reports, plotted in figures, or emitted in logs — must be computed directly from actual model predictions and ground-truth observations at runtime. Numeric literals representing model scores (R², RMSE, MAE, MASE) are strictly prohibited in the codebase.

## 2. No Fallback Constants or Metric Overrides
Never use conditionals of the form `if r2 < X: r2 = Y`. Never use `hash()`, pseudorandom offsets, or lookup dictionaries to synthesize or inflate accuracy metrics. If a metric is mathematically undefined (e.g. division by zero variance), the system must emit `null` and the UI must render `"n/a"`.

## 3. Strict Partition Isolation (Zero Test-Set Tuning)
Hyperparameters, decision thresholds ($\tau_d$), blend weights, recency decay ($\tau$), and early stopping are evaluated and selected exclusively on the validation partition (2019-08-09 to 2021-10-19). The held-out test partition (2021-10-20 to 2023-12-31) is touched exactly once at the conclusion of training to record final performance metrics.

## 4. Absolute Leakage Prevention
The forecasting target is day-ahead PM2.5 emission $y[t+1]$. Every predictor in the design matrix is strictly drawn from the historical lookback window $[t-w, t]$. Rolling window features are calculated with `.shift(1)` prior to rolling so that window statistics terminate at $t-1$. Imputers and scalers are `.fit()` strictly on the training partition and applied via `.transform()` to validation and test partitions.

## 5. Mathematical Rigor for Zero Variance
In quiescent districts where the ground-truth target has zero sample variance ($\text{Var}(y) = 0$), $R^2$ is mathematically undefined ($1 - \text{MSE}/0$). It is reported as `null` (`"n/a"`), never 0.0 or a substituted scalar.

## 6. Explicit Partition Labeling
Every displayed and exported metric must explicitly state its partition, evaluation date window, and sample count (e.g. `out-of-sample test, 2021-10-20 to 2023-12-31, n = 26,466`).

## 7. Baseline Anchoring & Meaningful Skill
A model's value is judged primarily by whether it demonstrates genuine predictive skill over standard baselines:
- Persistence: $\hat{y}[t+1] = y[t]$
- Seasonal Climatology: Historical per-district Day-of-Year mean
- All-Zero Baseline: $\hat{y} = 0$
Mean Absolute Scaled Error (MASE) against persistence is reported as the primary scale-free headline metric alongside bootstrap 95% confidence intervals.
