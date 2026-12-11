"""
Exploratory Data Analysis (EDA) and Preprocessing Pipeline
- Analyzes zero-inflation and distribution of PM2.5 biomass emissions across all 33 Rajasthan districts.
- Merges 22-year satellite emissions with daily surface meteorology (WS, WD, RH).
- Builds atmospheric dispersion vectors, combustion ratios, lags, rolling windows, and hurdle targets.
- Exports sanitized feature dataset for genuine ML/DL training.
"""

import os
import glob
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RAW_EMISSIONS = os.path.join(BASE_DIR, "data", "raw", "rajasthan_emissions_2002_2023.csv")
WEATHER_DIR = os.path.join(BASE_DIR, "data", "raw", "weather", "district_csvs")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def run_eda_and_prep():
    print("=" * 80)
    print("PHASE 2: REAL EXPLORATORY DATA ANALYSIS & MULTI-DISTRICT FEATURE PREPARATION")
    print("=" * 80)

    # 1. Load raw emissions
    print("[1/4] Loading raw emissions inventory (2002-2023)...")
    df_chem = pd.read_csv(RAW_EMISSIONS)
    df_chem["Date"] = pd.to_datetime(df_chem["Date"])
    
    # Standardize district names (e.g. 'Sawai madhopur' -> 'Sawai Madhopur')
    name_map = {
        "sawai madhopur": "Sawai Madhopur",
        "Sawai madhopur": "Sawai Madhopur"
    }
    df_chem["Site"] = df_chem["Site"].apply(lambda s: name_map.get(str(s).strip(), str(s).strip()))
    
    chem_districts = sorted(df_chem["Site"].unique().tolist())
    print(f"      Total records: {len(df_chem):,} across {len(chem_districts)} districts.")

    # 2. District Distribution & Zero-Inflation Audit
    print("\n[2/4] Conducting zero-inflation and variance audit per district...")
    audit_rows = []
    for dist in chem_districts:
        d_sub = df_chem[df_chem["Site"] == dist]["PM2.5"]
        n_total = len(d_sub)
        n_zeros = int((d_sub == 0).sum())
        zero_pct = float(n_zeros / n_total * 100)
        mean_val = float(d_sub.mean())
        std_val = float(d_sub.std())
        max_val = float(d_sub.max())
        p95 = float(d_sub.quantile(0.95))
        
        audit_rows.append({
            "District": dist,
            "Total_Days": n_total,
            "Zero_Days": n_zeros,
            "Zero_Percentage": round(zero_pct, 2),
            "Mean_PM25_Gg": round(mean_val, 6),
            "Std_PM25": round(std_val, 6),
            "Max_PM25": round(max_val, 4),
            "P95_PM25": round(p95, 6),
            "Has_Zero_Variance": bool(std_val == 0.0)
        })

    audit_df = pd.DataFrame(audit_rows)
    audit_path = os.path.join(REPORTS_DIR, "district_data_profile_audit.csv")
    audit_df.to_csv(audit_path, index=False)
    print(f"      Audit exported to: {audit_path}")
    print("\nTop 5 Fire-Active Districts (Lowest Zero %):")
    print(audit_df.sort_values("Zero_Percentage").head(5)[["District", "Zero_Percentage", "Mean_PM25_Gg", "Max_PM25"]].to_string(index=False))
    print("\nDistricts with Extreme / Complete Zero-Inflation:")
    print(audit_df.sort_values("Zero_Percentage", ascending=False).head(6)[["District", "Zero_Percentage", "Mean_PM25_Gg", "Has_Zero_Variance"]].to_string(index=False))

    # 3. Load and merge weather
    print("\n[3/4] Merging with 33 district daily meteorological stations...")
    weather_files = glob.glob(os.path.join(WEATHER_DIR, "*_daily_weather_2002_2023.csv"))
    weather_dfs = []
    for wf in weather_files:
        d_name = os.path.basename(wf).replace("_daily_weather_2002_2023.csv", "").strip()
        d_name = name_map.get(d_name, d_name)
        w = pd.read_csv(wf)
        w["Date"] = pd.to_datetime(w["Date"])
        w["Site"] = d_name
        w.rename(columns={
            "Wind_Speed_m_s": "WS",
            "Wind_Direction_deg": "WD",
            "Humidity_Percent": "RH"
        }, inplace=True)
        weather_dfs.append(w)
    
    df_weather = pd.concat(weather_dfs, ignore_index=True)
    merged = pd.merge(df_chem, df_weather, on=["Site", "Date"], how="inner")
    merged.sort_values(by=["Site", "Date"], inplace=True)
    merged.reset_index(drop=True, inplace=True)
    print(f"      Merged shape: {merged.shape} across {merged['Site'].nunique()} districts.")

    # 4. Atmospheric Feature Engineering
    print("\n[4/4] Engineering physical, chemical, and autoregressive lag features...")
    df = merged.copy()

    # Atmospheric physics & dispersion
    rad = np.deg2rad(df["WD"].clip(0, 360))
    df["Wind_u"] = -df["WS"] * np.sin(rad)  # Zonal (E-W) dispersion
    df["Wind_v"] = -df["WS"] * np.cos(rad)  # Meridional (N-S) dispersion
    df["Ventilation_Index"] = (df["WS"] / (df["RH"] + 1.0)) * 100.0  # Atmospheric flushing capacity
    df["Hygroscopic_Proxy"] = df["PM2.5"] * (1.0 + 0.5 * (df["RH"] / 100.0) ** 2)

    # Combustion chemistry & stoichiometry ratios
    df["PM_ratio"] = df["PM2.5"] / (df["PM10"] + 1e-6)
    df["OC_BC_ratio"] = df["OC"] / (df["BC"] + 1e-6)
    df["CO_CO2_ratio"] = df["CO"] / (df["CO2"] + 1e-6)

    # Calendar & crop burning seasons (Rabi: Apr-May, Kharif: Oct-Nov)
    df["DOY"] = df["Date"].dt.dayofyear
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsFireSeason"] = df["Month"].isin([4, 5, 10, 11]).astype(int)
    df["DOY_sin"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
    df["DOY_cos"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)

    # Lags & rolling windows per district
    key_vars = ["PM2.5", "PM10", "OC", "BC", "CO", "Fire_count", "WS", "RH", "Ventilation_Index"]
    for c in key_vars:
        df[f"{c}_lag1"] = df.groupby("Site")[c].shift(1)
        df[f"{c}_lag2"] = df.groupby("Site")[c].shift(2)
        df[f"{c}_lag3"] = df.groupby("Site")[c].shift(3)
        df[f"{c}_lag7"] = df.groupby("Site")[c].shift(7)
        df[f"{c}_roll3"] = df.groupby("Site")[c].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{c}_roll7"] = df.groupby("Site")[c].transform(lambda x: x.rolling(7, min_periods=1).mean())

    # Rate of change / momentum
    df["PM25_diff1"] = df["PM2.5"] - df["PM2.5_lag1"]
    df["Fire_diff1"] = df["Fire_count"] - df["Fire_count_lag1"]
    df["WS_diff1"] = df["WS"] - df["WS_lag1"]

    # Target: Next-Day (t+1) Lead PM2.5 Emission
    df["Target_PM2.5_lead1"] = df.groupby("Site")["PM2.5"].shift(-1)
    # Binary Hurdle Classification Target (Active day vs Zero day)
    df["Target_Active"] = (df["Target_PM2.5_lead1"] > 0).astype(int)

    # Drop NaNs created by lags and lead
    df.dropna(inplace=True)
    df.sort_values(by=["Date", "Site"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    out_csv = os.path.join(PROCESSED_DIR, "rajasthan_features_2002_2023.csv")
    print(f"\nSaving preprocessed feature dataset: {out_csv} ({len(df):,} rows, {len(df.columns)} columns)...")
    df.to_csv(out_csv, index=False)
    print("[SUCCESS] Phase 2 Complete.")
    return df


if __name__ == "__main__":
    run_eda_and_prep()
