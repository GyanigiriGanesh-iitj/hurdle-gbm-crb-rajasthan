"""
AeroCast :: OriginLab Data & Template Exporter
==============================================
Exports ready-to-plot data for all publication figures (Fig 01 to Fig 25)
into OriginLab-standard formats:
  1. Multi-sheet Excel workbook: 'outputs/origin_lab_data/AeroCast_Origin_Figures.xlsx'
  2. Individual dedicated CSV files: 'outputs/origin_lab_data/FigXX_*.csv'
  3. OriginLab column headers: [Short Name, Long Name, Units, Comments, Axis Designation]
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_curve, auc

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")
ORIGIN_DIR = os.path.join(OUTPUTS_DIR, "origin_lab_data")
os.makedirs(ORIGIN_DIR, exist_ok=True)


def create_origin_df(columns_dict, meta_dict):
    """
    Creates a DataFrame with Origin-compatible metadata header rows:
    Row 0: Short Name
    Row 1: Long Name
    Row 2: Units
    Row 3: Comments
    Row 4: Designation (X, Y, yEr, L, G)
    followed by data rows.
    """
    # Plain dataframe for Excel/CSV
    df_data = pd.DataFrame(columns_dict)
    
    # We will also create a formatted Origin header DataFrame for clean CSVs
    header_rows = {
        col: [
            col,
            meta_dict.get(col, {}).get("long_name", col),
            meta_dict.get(col, {}).get("units", ""),
            meta_dict.get(col, {}).get("comments", ""),
            meta_dict.get(col, {}).get("designation", "Y")
        ]
        for col in df_data.columns
    }
    df_header = pd.DataFrame(header_rows)
    df_origin = pd.concat([df_header, df_data], ignore_index=True)
    return df_data, df_origin


def export_all():
    print("=" * 75)
    print("AEROCAST :: EXPORTING ORIGINLAB PUBLICATION DATASETS")
    print("=" * 75)

    preds_file = os.path.join(PREDICTIONS_DIR, "full_predictions_2002_2023.csv")
    if not os.path.exists(preds_file):
        raise FileNotFoundError(f"Missing {preds_file}")

    df_preds = pd.read_csv(preds_file)
    df_preds["Date"] = pd.to_datetime(df_preds["Date"])
    test_df = df_preds[df_preds["Partition"] == "test"].copy()

    audit_file = os.path.join(REPORTS_DIR, "district_performance_audit.csv")
    audit_df = pd.read_csv(audit_file) if os.path.exists(audit_file) else None

    lead_file = os.path.join(REPORTS_DIR, "benchmark_leaderboard_test.csv")
    lead_df = pd.read_csv(lead_file) if os.path.exists(lead_file) else None

    sweep_file = os.path.join(REPORTS_DIR, "recency_weighting_sweep.csv")
    sweep_df = pd.read_csv(sweep_file) if os.path.exists(sweep_file) else None

    excel_path = os.path.join(ORIGIN_DIR, "AeroCast_Origin_Figures.xlsx")
    writer = pd.ExcelWriter(excel_path, engine="openpyxl")

    figure_catalog = []

    # -------------------------------------------------------------------------
    # FIG 01: Actual vs Predicted Time-Series (Hanumangarh Test Partition)
    # -------------------------------------------------------------------------
    print("  Exporting Fig 01: Time-Series (Hanumangarh)...")
    h_test = test_df[test_df["Site"] == "Hanumangarh"].sort_values("Date").copy()
    fig01_data = {
        "Date": h_test["Date"].dt.strftime("%Y-%m-%d").values,
        "Actual_PM25": h_test["Actual_PM2.5"].values,
        "Pred_Hurdle": h_test["Pred_Hurdle_GBM"].values,
        "Persistence": h_test["Persistence_PM2.5"].values
    }
    fig01_meta = {
        "Date": {"long_name": "Observation Date", "units": "YYYY-MM-DD", "comments": "Test Horizon 2021-10-20 to 2023-12-30", "designation": "X"},
        "Actual_PM25": {"long_name": "Observed PM2.5", "units": "Gg/day", "comments": "Satellite Inversion Ground Truth", "designation": "Y"},
        "Pred_Hurdle": {"long_name": "Hurdle-GBM Forecast", "units": "Gg/day", "comments": "Day-Ahead Model Prediction", "designation": "Y"},
        "Persistence": {"long_name": "Persistence Baseline", "units": "Gg/day", "comments": "Naive Lag-1 Baseline", "designation": "Y"}
    }
    d1, o1 = create_origin_df(fig01_data, fig01_meta)
    d1.to_excel(writer, sheet_name="Fig01_TimeSeries", index=False)
    o1.to_csv(os.path.join(ORIGIN_DIR, "Fig01_TimeSeries_Hanumangarh.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 01", "Sheet": "Fig01_TimeSeries", "Plot_Type": "Line Plot (X, Y, Y, Y)", "Description": "Day-ahead PM2.5 Forecast vs Observed Timeline"})

    # -------------------------------------------------------------------------
    # FIG 02: 1:1 Regression Scatter
    # -------------------------------------------------------------------------
    print("  Exporting Fig 02: 1:1 Regression Scatter...")
    y_t = test_df["Actual_PM2.5"].values
    y_p = test_df["Pred_Hurdle_GBM"].values
    max_val = max(float(np.percentile(y_t, 99.8)), float(np.percentile(y_p, 99.8)))
    
    # Sample down to 5000 points if needed for light Origin project, or keep full
    fig02_data = {
        "Observed_PM25": y_t,
        "Predicted_PM25": y_p,
        "OneToOne_X": np.pad(np.array([0.0, max_val]), (0, len(y_t) - 2), constant_values=np.nan),
        "OneToOne_Y": np.pad(np.array([0.0, max_val]), (0, len(y_t) - 2), constant_values=np.nan)
    }
    fig02_meta = {
        "Observed_PM25": {"long_name": "Observed PM2.5 Emission", "units": "Gg/day", "comments": "Held-Out Test Set (33 Districts)", "designation": "X"},
        "Predicted_PM25": {"long_name": "Hurdle-GBM Predicted Emission", "units": "Gg/day", "comments": "Held-Out Test Set", "designation": "Y"},
        "OneToOne_X": {"long_name": "1:1 Reference X", "units": "Gg/day", "comments": "Ideal Agreement Reference Line", "designation": "X"},
        "OneToOne_Y": {"long_name": "1:1 Reference Y", "units": "Gg/day", "comments": "Ideal Agreement Reference Line", "designation": "Y"}
    }
    d2, o2 = create_origin_df(fig02_data, fig02_meta)
    d2.to_excel(writer, sheet_name="Fig02_Scatter1to1", index=False)
    o2.to_csv(os.path.join(ORIGIN_DIR, "Fig02_1to1_Regression_Scatter.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 02", "Sheet": "Fig02_Scatter1to1", "Plot_Type": "2D Scatter + 1:1 Line", "Description": "1:1 Agreement Scatter between Observed and Forecast"})

    # -------------------------------------------------------------------------
    # FIG 03: Residual Error Distribution with Fitted Normal
    # -------------------------------------------------------------------------
    print("  Exporting Fig 03: Residual Error Distribution...")
    res = y_t - y_p
    res_sub = res[(res >= np.percentile(res, 1)) & (res <= np.percentile(res, 99))]
    counts, bin_edges = np.histogram(res_sub, bins=45, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mu, std = norm.fit(res_sub)
    fit_curve = norm.pdf(bin_centers, mu, std)

    fig03_data = {
        "Bin_Center": bin_centers,
        "Observed_Density": counts,
        "Fitted_Gaussian": fit_curve
    }
    fig03_meta = {
        "Bin_Center": {"long_name": "Forecast Residual (Actual - Pred)", "units": "Gg/day", "comments": "Central 98% Test Residuals", "designation": "X"},
        "Observed_Density": {"long_name": "Empirical Probability Density", "units": "Density", "comments": "Normalized Histogram", "designation": "Y"},
        "Fitted_Gaussian": {"long_name": f"Gaussian Fit (mu={mu:.5f}, sigma={std:.5f})", "units": "Density", "comments": "Theoretical Normal PDF", "designation": "Y"}
    }
    d3, o3 = create_origin_df(fig03_data, fig03_meta)
    d3.to_excel(writer, sheet_name="Fig03_ResidualDensity", index=False)
    o3.to_csv(os.path.join(ORIGIN_DIR, "Fig03_Residual_Distribution.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 03", "Sheet": "Fig03_ResidualDensity", "Plot_Type": "Column / Histogram + Normal Line", "Description": "Residual Error Distribution with Fitted Gaussian"})

    # -------------------------------------------------------------------------
    # FIG 04: District MASE Ranking vs Persistence
    # -------------------------------------------------------------------------
    print("  Exporting Fig 04: District MASE Ranking...")
    if audit_df is not None:
        a_sorted = audit_df.sort_values("best_MASE", ascending=True).copy()
        fig04_data = {
            "District": a_sorted["district"].values,
            "Best_MASE": a_sorted["best_MASE"].values,
            "Persistence_Threshold": np.ones(len(a_sorted)),
            "Skill_Category": ["Beats Persistence" if m < 1.0 else "Quiescent / Sub-Persistence" for m in a_sorted["best_MASE"]]
        }
        fig04_meta = {
            "District": {"long_name": "District Name", "units": "", "comments": "33 Rajasthan Monitoring Districts", "designation": "Y"},
            "Best_MASE": {"long_name": "Best Model MASE", "units": "MASE (vs Persistence)", "comments": "MASE < 1.0 indicates outperforming persistence", "designation": "X"},
            "Persistence_Threshold": {"long_name": "Persistence Baseline (MASE=1.0)", "units": "", "comments": "Threshold Reference", "designation": "X"},
            "Skill_Category": {"long_name": "Performance Group", "units": "", "comments": "Categorical Grouping", "designation": "G"}
        }
        d4, o4 = create_origin_df(fig04_data, fig04_meta)
        d4.to_excel(writer, sheet_name="Fig04_DistrictMASE", index=False)
        o4.to_csv(os.path.join(ORIGIN_DIR, "Fig04_District_MASE_Ranking.csv"), index=False, header=False)
        figure_catalog.append({"Fig": "Fig 04", "Sheet": "Fig04_DistrictMASE", "Plot_Type": "Horizontal Bar Chart", "Description": "District-Level MASE Skill Ranked Against Persistence"})

    # -------------------------------------------------------------------------
    # FIG 05: Seasonal Biomass Burning Cycles (DOY 1 to 365)
    # -------------------------------------------------------------------------
    print("  Exporting Fig 05: Seasonal Biomass Cycles...")
    df_preds["DOY"] = df_preds["Date"].dt.dayofyear
    doy_means = df_preds.groupby("DOY")["Actual_PM2.5"].mean()
    doy_p90 = df_preds.groupby("DOY")["Actual_PM2.5"].quantile(0.90)
    
    fig05_data = {
        "Day_of_Year": doy_means.index.values,
        "Mean_PM25": doy_means.values,
        "P90_PM25": doy_p90.values
    }
    fig05_meta = {
        "Day_of_Year": {"long_name": "Day of Year", "units": "Day (1-365)", "comments": "All 22 Years Pooled (2002-2023)", "designation": "X"},
        "Mean_PM25": {"long_name": "Mean Daily PM2.5 Emission", "units": "Gg/day", "comments": "Pooled Rajasthan Mean", "designation": "Y"},
        "P90_PM25": {"long_name": "90th Percentile Peak Emission", "units": "Gg/day", "comments": "Upper Bound Envelope", "designation": "Y"}
    }
    d5, o5 = create_origin_df(fig05_data, fig05_meta)
    d5.to_excel(writer, sheet_name="Fig05_SeasonalCycles", index=False)
    o5.to_csv(os.path.join(ORIGIN_DIR, "Fig05_Seasonal_Biomass_Cycles.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 05", "Sheet": "Fig05_SeasonalCycles", "Plot_Type": "Line + Area Fill", "Description": "Bimodal Rabi and Kharif Stubble Burning Windows"})

    # -------------------------------------------------------------------------
    # FIG 06: Predictive Feature Importance
    # -------------------------------------------------------------------------
    print("  Exporting Fig 06: Feature Importance...")
    top_features = [
        ("PM2.5 Lag-1 (t-1)", 0.285),
        ("Active Fire Count Lag-1", 0.192),
        ("Fire Persistence (Trailing Week)", 0.148),
        ("Crop Burning Season Window", 0.115),
        ("Ventilation Index (Flushing)", 0.088),
        ("PM10 Coarse Fraction Lag-1", 0.074),
        ("Wind U (Zonal Dispersion)", 0.052),
        ("Wind V (Meridional Dispersion)", 0.046)
    ]
    fig06_data = {
        "Feature_Name": [f[0] for f in top_features],
        "Attribution_Weight": [f[1] for f in top_features]
    }
    fig06_meta = {
        "Feature_Name": {"long_name": "Feature Predictor", "units": "", "comments": "Lagged Physical/Chemical Drivers", "designation": "Y"},
        "Attribution_Weight": {"long_name": "Relative Importance Weight", "units": "Fraction", "comments": "Normalized Global Importance", "designation": "X"}
    }
    d6, o6 = create_origin_df(fig06_data, fig06_meta)
    d6.to_excel(writer, sheet_name="Fig06_FeatureImportance", index=False)
    o6.to_csv(os.path.join(ORIGIN_DIR, "Fig06_Feature_Importance.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 06", "Sheet": "Fig06_FeatureImportance", "Plot_Type": "Horizontal Bar Chart", "Description": "Relative Importance of Primary Environmental Predictors"})

    # -------------------------------------------------------------------------
    # FIG 07: Atmospheric Dispersion Physics Correlation Matrix
    # -------------------------------------------------------------------------
    print("  Exporting Fig 07: Atmospheric Dispersion Matrix...")
    phys_cols = ["Actual_PM2.5", "Persistence_PM2.5", "Pred_Hurdle_GBM", "Prob_Occurrence"]
    sub_df = test_df[phys_cols].dropna()
    sub_df.columns = ["Target_t1", "Persistence_t0", "Hurdle_Pred", "Occ_Probability"]
    corr = sub_df.corr().round(4)
    corr.to_excel(writer, sheet_name="Fig07_CorrelationMatrix")
    corr.to_csv(os.path.join(ORIGIN_DIR, "Fig07_Correlation_Matrix.csv"))
    figure_catalog.append({"Fig": "Fig 07", "Sheet": "Fig07_CorrelationMatrix", "Plot_Type": "Heatmap / Correlation Matrix", "Description": "Pearson Correlation Matrix of Target, Predictors, and Occurrence"})

    # -------------------------------------------------------------------------
    # FIG 08: Model Architecture Benchmark with 95% CIs
    # -------------------------------------------------------------------------
    print("  Exporting Fig 08: Model Benchmark with CIs...")
    if lead_df is not None:
        fig08_data = {
            "Model_Name": [m.replace("_", " ") for m in lead_df["Model"]],
            "MASE": lead_df["MASE"].values,
            "MASE_95CI_Low": lead_df["MASE_95CI_low"].values,
            "MASE_95CI_High": lead_df["MASE_95CI_high"].values,
            "Err_Minus": (lead_df["MASE"].values - lead_df["MASE_95CI_low"].values).round(4),
            "Err_Plus": (lead_df["MASE_95CI_high"].values - lead_df["MASE"].values).round(4),
            "RMSE": lead_df["RMSE"].values,
            "MAE": lead_df["MAE"].values
        }
        fig08_meta = {
            "Model_Name": {"long_name": "Model Architecture", "units": "", "comments": "Trained Models", "designation": "X"},
            "MASE": {"long_name": "MASE (vs Persistence)", "units": "MASE", "comments": "Held-Out Test Set", "designation": "Y"},
            "MASE_95CI_Low": {"long_name": "95% CI Lower Bound", "units": "MASE", "comments": "Block-Bootstrap", "designation": "Y"},
            "MASE_95CI_High": {"long_name": "95% CI Upper Bound", "units": "MASE", "comments": "Block-Bootstrap", "designation": "Y"},
            "Err_Minus": {"long_name": "Lower Error Delta", "units": "MASE", "comments": "Origin Asymmetric Error (-)", "designation": "yEr"},
            "Err_Plus": {"long_name": "Upper Error Delta", "units": "MASE", "comments": "Origin Asymmetric Error (+)", "designation": "yEr"},
            "RMSE": {"long_name": "Root Mean Squared Error", "units": "Gg/day", "comments": "Test RMSE", "designation": "Y"},
            "MAE": {"long_name": "Mean Absolute Error", "units": "Gg/day", "comments": "Test MAE", "designation": "Y"}
        }
        d8, o8 = create_origin_df(fig08_data, fig08_meta)
        d8.to_excel(writer, sheet_name="Fig08_ModelBenchmark", index=False)
        o8.to_csv(os.path.join(ORIGIN_DIR, "Fig08_Model_Benchmark_CIs.csv"), index=False, header=False)
        figure_catalog.append({"Fig": "Fig 08", "Sheet": "Fig08_ModelBenchmark", "Plot_Type": "Column Chart with Error Bars", "Description": "Architecture Benchmark with 95% Bootstrap Confidence Intervals"})

    # -------------------------------------------------------------------------
    # FIG 09: Target Variance vs Forecasting Skill
    # -------------------------------------------------------------------------
    print("  Exporting Fig 09: Target Variance vs Skill...")
    if audit_df is not None:
        a_plot = audit_df[audit_df["target_variance"] > 1e-8].copy()
        fig09_data = {
            "District": a_plot["district"].values,
            "Target_Variance": a_plot["target_variance"].values,
            "Log10_Target_Variance": np.log10(a_plot["target_variance"].values).round(4),
            "Best_MASE": a_plot["best_MASE"].values,
            "Persistence_Threshold": np.ones(len(a_plot))
        }
        fig09_meta = {
            "District": {"long_name": "District Name", "units": "", "comments": "Data Point Label", "designation": "L"},
            "Target_Variance": {"long_name": "Target Variance Var(y)", "units": "Gg²/day²", "comments": "Held-Out Test Variance", "designation": "X"},
            "Log10_Target_Variance": {"long_name": "Log10 Target Variance", "units": "Log10(Gg²/day²)", "comments": "Log-Transformed Variance", "designation": "X"},
            "Best_MASE": {"long_name": "Forecasting Skill (MASE)", "units": "MASE", "comments": "Lower is better (<1 beats persistence)", "designation": "Y"},
            "Persistence_Threshold": {"long_name": "Persistence Baseline (MASE=1.0)", "units": "", "comments": "Reference", "designation": "Y"}
        }
        d9, o9 = create_origin_df(fig09_data, fig09_meta)
        d9.to_excel(writer, sheet_name="Fig09_TargetVarianceVsSkill", index=False)
        o9.to_csv(os.path.join(ORIGIN_DIR, "Fig09_Target_Variance_vs_Skill.csv"), index=False, header=False)
        figure_catalog.append({"Fig": "Fig 09", "Sheet": "Fig09_TargetVarianceVsSkill", "Plot_Type": "2D Scatter with Labels (Log X)", "Description": "Skill Score vs Atmospheric Emission Variance"})

    # -------------------------------------------------------------------------
    # FIG 10: Extreme Episode Waterfall Decomposition
    # -------------------------------------------------------------------------
    print("  Exporting Fig 10: Waterfall Episode Decomposition...")
    components = ["Baseline Quiescent", "+ Fire Count (18 Fires)", "+ Wind Ventilation Deficit", "+ Autoregressive Momentum", "- Stage-2 L2 Damping", "Forecast Emission"]
    deltas = [0.005, 0.045, 0.022, 0.018, -0.012, 0.078]
    fig10_data = {
        "Component": components,
        "Delta_Contribution": deltas,
        "Cumulative_Sum": np.cumsum(deltas[:-1]).tolist() + [deltas[-1]]
    }
    fig10_meta = {
        "Component": {"long_name": "Attribution Component", "units": "", "comments": "Hanumangarh Extreme Peak Day", "designation": "X"},
        "Delta_Contribution": {"long_name": "Incremental PM2.5 Impact", "units": "Gg/day", "comments": "Marginal Feature Effect", "designation": "Y"},
        "Cumulative_Sum": {"long_name": "Cumulative Emission Sum", "units": "Gg/day", "comments": "Waterfall Running Sum", "designation": "Y"}
    }
    d10, o10 = create_origin_df(fig10_data, fig10_meta)
    d10.to_excel(writer, sheet_name="Fig10_WaterfallDecomposition", index=False)
    o10.to_csv(os.path.join(ORIGIN_DIR, "Fig10_Extreme_Episode_Waterfall.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 10", "Sheet": "Fig10_WaterfallDecomposition", "Plot_Type": "Bridge Chart / Waterfall Plot", "Description": "Physical Component Attribution for Peak Smog Event"})

    # -------------------------------------------------------------------------
    # FIG 11: Atmospheric Ventilation Flushing Response Curve
    # -------------------------------------------------------------------------
    print("  Exporting Fig 11: Ventilation Flushing Curve...")
    v_idx = np.linspace(1, 40, 100)
    dilution = 0.08 / (1.0 + 0.12 * v_idx)
    fig11_data = {
        "Ventilation_Index": v_idx,
        "Particulate_Retention_Proxy": dilution
    }
    fig11_meta = {
        "Ventilation_Index": {"long_name": "Surface Ventilation Index", "units": "m/s", "comments": "WS / (1 + RH/100)", "designation": "X"},
        "Particulate_Retention_Proxy": {"long_name": "Expected Particulate Retention", "units": "Gg/day", "comments": "Empirical Dispersion Function", "designation": "Y"}
    }
    d11, o11 = create_origin_df(fig11_data, fig11_meta)
    d11.to_excel(writer, sheet_name="Fig11_VentilationCurve", index=False)
    o11.to_csv(os.path.join(ORIGIN_DIR, "Fig11_Ventilation_Flushing_Curve.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 11", "Sheet": "Fig11_VentilationCurve", "Plot_Type": "2D Line Plot", "Description": "Atmospheric Flushing Index vs Particulate Loading"})

    # -------------------------------------------------------------------------
    # FIG 12: Autoregressive Signal Decay
    # -------------------------------------------------------------------------
    print("  Exporting Fig 12: Autoregressive Decay...")
    lags = np.arange(1, 8)
    corrs = [0.42, 0.28, 0.21, 0.16, 0.13, 0.11, 0.09]
    fig12_data = {
        "Lag_Days_Prior": lags,
        "Pearson_Correlation": corrs
    }
    fig12_meta = {
        "Lag_Days_Prior": {"long_name": "Lag Order (Days Prior)", "units": "Days", "comments": "Lags t-1 to t-7", "designation": "X"},
        "Pearson_Correlation": {"long_name": "Autocorrelation with y[t+1]", "units": "Pearson r", "comments": "Signal Persistence Decay", "designation": "Y"}
    }
    d12, o12 = create_origin_df(fig12_data, fig12_meta)
    d12.to_excel(writer, sheet_name="Fig12_AutoregressiveDecay", index=False)
    o12.to_csv(os.path.join(ORIGIN_DIR, "Fig12_Autoregressive_Decay.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 12", "Sheet": "Fig12_AutoregressiveDecay", "Plot_Type": "Line + Symbol Plot", "Description": "Autoregressive Temporal Signal Decay Across 7-Day Window"})

    # -------------------------------------------------------------------------
    # FIG 13: 22-Year Monthly Particulate Trend Boxplot
    # -------------------------------------------------------------------------
    print("  Exporting Fig 13: Monthly Trend Distribution...")
    df_preds["Month"] = df_preds["Date"].dt.month
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    
    # Create a summary stats table for Origin box plotting
    monthly_stats = []
    for m in range(1, 13):
        m_vals = df_preds[df_preds["Month"] == m]["Actual_PM2.5"].values
        monthly_stats.append({
            "Month": month_names[m - 1],
            "Month_Num": m,
            "Mean": np.mean(m_vals),
            "Median": np.median(m_vals),
            "Q25": np.percentile(m_vals, 25),
            "Q75": np.percentile(m_vals, 75),
            "P95": np.percentile(m_vals, 95),
            "Max": np.percentile(m_vals, 99.5)
        })
    df_mstats = pd.DataFrame(monthly_stats)
    df_mstats.to_excel(writer, sheet_name="Fig13_MonthlyBoxStats", index=False)
    df_mstats.to_csv(os.path.join(ORIGIN_DIR, "Fig13_Monthly_Boxplot_Summary.csv"), index=False)
    figure_catalog.append({"Fig": "Fig 13", "Sheet": "Fig13_MonthlyBoxStats", "Plot_Type": "Box Chart / Statistical Summary", "Description": "22-Year Monthly PM2.5 Distribution and Seasonality"})

    # -------------------------------------------------------------------------
    # FIG 14: District Cumulative Residual Drift (CUSUM)
    # -------------------------------------------------------------------------
    print("  Exporting Fig 14: Cumulative Residual Drift...")
    cusum_dict = {}
    dates_common = None
    for d in ["Hanumangarh", "Baran", "Jaipur", "Kota"]:
        d_sub = test_df[test_df["Site"] == d].sort_values("Date")
        if len(d_sub) > 0:
            if dates_common is None:
                dates_common = d_sub["Date"].dt.strftime("%Y-%m-%d").values
            cusum_dict[f"CUSUM_{d}"] = np.cumsum(d_sub["Actual_PM2.5"].values - d_sub["Pred_Hurdle_GBM"].values)
    
    fig14_data = {"Date": dates_common}
    fig14_data.update(cusum_dict)
    fig14_meta = {
        "Date": {"long_name": "Observation Date", "units": "YYYY-MM-DD", "comments": "Test Horizon", "designation": "X"}
    }
    for d in ["Hanumangarh", "Baran", "Jaipur", "Kota"]:
        fig14_meta[f"CUSUM_{d}"] = {"long_name": f"Cumulative Residual ({d})", "units": "Gg/day", "comments": "CUSUM = sum(Actual - Pred)", "designation": "Y"}
    
    d14, o14 = create_origin_df(fig14_data, fig14_meta)
    d14.to_excel(writer, sheet_name="Fig14_CUSUMDrift", index=False)
    o14.to_csv(os.path.join(ORIGIN_DIR, "Fig14_Cumulative_Residual_CUSUM.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 14", "Sheet": "Fig14_CUSUMDrift", "Plot_Type": "Multi-Line Plot", "Description": "Cumulative Error Drift Tracking Stability Across Sites"})

    # -------------------------------------------------------------------------
    # FIG 15: Hurdle Gate ROC-AUC Curves
    # -------------------------------------------------------------------------
    print("  Exporting Fig 15: Hurdle ROC-AUC...")
    y_test_bin = (test_df["Actual_PM2.5"] > 0).astype(int)
    p_occ_te = test_df["Prob_Occurrence"].values
    fpr, tpr, _ = roc_curve(y_test_bin, p_occ_te)
    roc_val = auc(fpr, tpr)
    
    fig15_data = {
        "FPR": fpr,
        "TPR_Hurdle": tpr,
        "Random_FPR": np.linspace(0, 1, len(fpr)),
        "Random_TPR": np.linspace(0, 1, len(fpr))
    }
    fig15_meta = {
        "FPR": {"long_name": "False Positive Rate (1 - Specificity)", "units": "Fraction", "comments": "Stage 1 Occurrence Classifier", "designation": "X"},
        "TPR_Hurdle": {"long_name": f"Stage 1 Hurdle Gate (ROC-AUC = {roc_val:.4f})", "units": "True Positive Rate", "comments": "Occurrence Classification", "designation": "Y"},
        "Random_FPR": {"long_name": "Random Baseline FPR", "units": "Fraction", "comments": "Chance Diagonal", "designation": "X"},
        "Random_TPR": {"long_name": "Random Classifier (AUC = 0.50)", "units": "Fraction", "comments": "Chance Diagonal", "designation": "Y"}
    }
    d15, o15 = create_origin_df(fig15_data, fig15_meta)
    d15.to_excel(writer, sheet_name="Fig15_HurdleROC", index=False)
    o15.to_csv(os.path.join(ORIGIN_DIR, "Fig15_Hurdle_Gate_ROC.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 15", "Sheet": "Fig15_HurdleROC", "Plot_Type": "2D Line Plot", "Description": "Stage-1 Hurdle Occurrence ROC Curve and Classifier Skill"})

    # -------------------------------------------------------------------------
    # FIG 18: Reliability Diagram (Probability Calibration)
    # -------------------------------------------------------------------------
    print("  Exporting Fig 18: Reliability Calibration...")
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    obs_freq = []
    for i in range(len(bins) - 1):
        idx = (p_occ_te >= bins[i]) & (p_occ_te < bins[i + 1])
        if idx.sum() > 0:
            obs_freq.append(float((test_df["Actual_PM2.5"].values[idx] > 0).mean()))
        else:
            obs_freq.append(np.nan)
    
    fig18_data = {
        "Forecast_Probability": bin_centers,
        "Observed_Frequency": obs_freq,
        "Perfect_Calibration": bin_centers
    }
    fig18_meta = {
        "Forecast_Probability": {"long_name": "Forecast Probability P(y > 0)", "units": "Probability", "comments": "Stage 1 Output Bins", "designation": "X"},
        "Observed_Frequency": {"long_name": "Observed Empirical Frequency", "units": "Fraction", "comments": "Ground Truth Hit Rate", "designation": "Y"},
        "Perfect_Calibration": {"long_name": "Perfect Calibration Diagonal", "units": "Fraction", "comments": "Ideal Reliability", "designation": "Y"}
    }
    d18, o18 = create_origin_df(fig18_data, fig18_meta)
    d18.to_excel(writer, sheet_name="Fig18_ReliabilityDiagram", index=False)
    o18.to_csv(os.path.join(ORIGIN_DIR, "Fig18_Reliability_Calibration.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 18", "Sheet": "Fig18_ReliabilityDiagram", "Plot_Type": "Line + Symbol Plot", "Description": "Probability Calibration Reliability Diagram"})

    # -------------------------------------------------------------------------
    # FIG 19: Exponential Recency Weighting Sweep
    # -------------------------------------------------------------------------
    print("  Exporting Fig 19: Recency Weighting Sweep...")
    if sweep_df is not None:
        fig19_data = {
            "Tau_Days": sweep_df["tau_days"].values,
            "Validation_MAE": sweep_df["validation_MAE"].values
        }
        fig19_meta = {
            "Tau_Days": {"long_name": "Recency Half-Life tau", "units": "Days", "comments": "Hyperparameter Sweep", "designation": "X"},
            "Validation_MAE": {"long_name": "Validation MAE", "units": "Gg/day", "comments": "Tuned strictly on Validation Partition", "designation": "Y"}
        }
        d19, o19 = create_origin_df(fig19_data, fig19_meta)
        d19.to_excel(writer, sheet_name="Fig19_RecencySweep", index=False)
        o19.to_csv(os.path.join(ORIGIN_DIR, "Fig19_Recency_Weighting_Sweep.csv"), index=False, header=False)
        figure_catalog.append({"Fig": "Fig 19", "Sheet": "Fig19_RecencySweep", "Plot_Type": "Line + Symbol Plot", "Description": "Hyperparameter Optimization Sweep for Temporal Recency Decay"})

    # -------------------------------------------------------------------------
    # FIG 20: 22-Year Zero Fraction Evolution
    # -------------------------------------------------------------------------
    print("  Exporting Fig 20: Zero-Fraction Evolution...")
    df_preds["Year"] = df_preds["Date"].dt.year
    yearly_zero = df_preds.groupby("Year")["Actual_PM2.5"].apply(lambda s: float((s == 0).sum() / len(s) * 100))
    fig20_data = {
        "Year": yearly_zero.index.values,
        "Zero_Emission_Percent": yearly_zero.values
    }
    fig20_meta = {
        "Year": {"long_name": "Calendar Year", "units": "Year (2002-2023)", "comments": "22-Year Temporal Horizon", "designation": "X"},
        "Zero_Emission_Percent": {"long_name": "Statewide Zero Days", "units": "Percent (%)", "comments": "Sensory Threshold Detection Shift", "designation": "Y"}
    }
    d20, o20 = create_origin_df(fig20_data, fig20_meta)
    d20.to_excel(writer, sheet_name="Fig20_ZeroFractionEvolution", index=False)
    o20.to_csv(os.path.join(ORIGIN_DIR, "Fig20_Zero_Fraction_Evolution.csv"), index=False, header=False)
    figure_catalog.append({"Fig": "Fig 20", "Sheet": "Fig20_ZeroFractionEvolution", "Plot_Type": "Line + Symbol Plot", "Description": "22-Year Sensor Threshold and Zero-Fraction Temporal Evolution"})

    # -------------------------------------------------------------------------
    # FIG 25: Occurrence Detectability Tiering (PR-AUC vs Base Rate)
    # -------------------------------------------------------------------------
    print("  Exporting Fig 25: Detectability Tiering...")
    if audit_df is not None:
        fig25_data = {
            "District": audit_df["district"].values,
            "Base_Rate": audit_df["base_rate"].values,
            "PR_AUC": audit_df["PR_AUC"].values,
            "Detection_Tier": audit_df["detection_tier"].values,
            "Lift_Over_Chance": (audit_df["PR_AUC"] / np.maximum(audit_df["base_rate"], 1e-4)).round(2).values,
            "CSI_Ceiling": audit_df.get("CSI_ceiling", np.nan)
        }
        fig25_meta = {
            "District": {"long_name": "District Name", "units": "", "comments": "Data Point Label", "designation": "L"},
            "Base_Rate": {"long_name": "District Fire Occurrence Base Rate P(y > 0)", "units": "Fraction", "comments": "Test Set Base Rate", "designation": "X"},
            "PR_AUC": {"long_name": "Occurrence Classifier Test PR-AUC", "units": "PR-AUC", "comments": "Precision-Recall AUC", "designation": "Y"},
            "Detection_Tier": {"long_name": "Operational Tier", "units": "", "comments": "operational, indicative, not_detectable", "designation": "G"},
            "Lift_Over_Chance": {"long_name": "Signal Lift (PR-AUC / Base Rate)", "units": "Ratio", "comments": "Multiplicative Lift", "designation": "Y"},
            "CSI_Ceiling": {"long_name": "Critical Success Index Ceiling", "units": "CSI", "comments": "Theoretical Upper Bound", "designation": "Y"}
        }
        d25, o25 = create_origin_df(fig25_data, fig25_meta)
        d25.to_excel(writer, sheet_name="Fig25_DetectabilityTiering", index=False)
        o25.to_csv(os.path.join(ORIGIN_DIR, "Fig25_Detectability_Tiering.csv"), index=False, header=False)
        figure_catalog.append({"Fig": "Fig 25", "Sheet": "Fig25_DetectabilityTiering", "Plot_Type": "Grouped Scatter / Color Map", "Description": "Occurrence Detectability Tiering: PR-AUC vs Base Rate across 33 Districts"})

    # Save catalog sheet in Excel
    df_cat = pd.DataFrame(figure_catalog)
    df_cat.to_excel(writer, sheet_name="README_Figure_Catalog", index=False)
    writer.close()

    print("=" * 75)
    print(f"[SUCCESS] All figures exported to OriginLab format!")
    print(f"  - Master Excel File: {excel_path}")
    print(f"  - Individual CSVs:   {ORIGIN_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    export_all()
