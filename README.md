Hurdle-GBM PM2.5 Forecasting & Emission Projection Pipeline (Rajasthan, 2002–2023)

Reproducible Python pipeline for district-level day-ahead (t+1) zero-inflated PM2.5 crop residue burning (CRB) forecasting and multi-year (2024–2028) emission projection across 33 districts in Rajasthan, India.

1. Repository Structure

• data/: Input atmospheric, fire activity, and meteorological datasets (33 districts × 8,035 days, 2002–2023).
• src/: Core preprocessing, feature engineering (137 leakage-free predictors), Hurdle-GBM and six comparator models, and evaluation modules.
• outputs/figures/: Publication figures (fig01–fig25).
• outputs/reports/: District performance audits (district_performance_audit.csv), benchmark leaderboards, and evaluation metrics.
• outputs/predictions/: Held-out test predictions and 2024–2028 monthly/annual projections.
• app.py, eda_and_data_prep.py, export_origin_data.py: Application dashboard, exploratory data analysis, and data export scripts.
• config.yaml: Model hyperparameters, chronological partition boundaries, and projection settings.
• INTEGRITY.md: Algorithmic integrity, leakage-prevention, and partition isolation standards.
• requirements.txt: Required Python dependencies.

2. Quickstart & Partition Protocol

bash
pip install -r requirements.txt
• Training Partition: 2002-01-01 to 2019-08-08
• Validation Partition: 2019-08-09 to 2021-10-19 (used exclusively for hyperparameter tuning, threshold selection, and recency weighting)
• Held-Out Test Partition: 2021-10-20 to 2023-12-31 (n = 26,466 district-days; evaluated strictly once)
See INTEGRITY.md and config.yaml for full leakage-prevention and reproducibility rules.

3. Long-Horizon Emission Projection Engine (2024–2028)

• SeasonalTrendProjector: Combines district-specific seasonal climatology envelopes with damped linear secular trends.
• Regime Boundary Windowing (clim_start_year=2012): Restricts climatology to the modern post-break detection regime (≥ 2012). Pre-2012 data has a 0.98–0.99 zero fraction; unbounded inclusion drags the seasonal baseline down by ~ 40%. Secular trend is bounded to a 10-year window with annual damping factor 0.5.
• Strict Horizon Resolution: Projections are strictly emitted at monthly and annual resolutions in outputs/predictions/projections_2024_2028_{annual,monthly}.csv. Daily rollout beyond 2023-12-30 is prohibited to prevent compounding fixed-point collapse.
• Backtest Validation (Train ≤ 2018, Score Unseen 2019--2023):
	• Monthly R² = 0.745
	• Annual R² = 0.792
	• Residual Level Bias = −19.8% (Known conservative property; unadjusted by design)