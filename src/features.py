"""
AeroCast :: Feature Engineering
================================
Builds a strictly leak-free supervised matrix for day-ahead (t+1) PM2.5
emission forecasting across Rajasthan districts.

LEAKAGE POLICY (enforced, not assumed):
  * Target  y_t = PM2.5[t+1]
  * Every predictor is drawn from the window [t-w, t] only.
  * No same-day target value, and no future value, enters the design matrix.
  * Scalers/imputers are fit on the TRAIN partition only (see pipeline.py).
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------
SPECIES = ["PM2.5", "PM10", "BC", "OC", "CO", "CO2",
           "NOx", "SO2", "NH3", "CH4", "N2O", "NMVOC"]
FIRE = "Fire_count"
MET = ["WS", "WD", "RH", "TEMP", "PRCP"]

# Species carrying autoregressive signal worth lagging at daily resolution.
LAG_SPECIES = ["PM2.5", "PM10", "BC", "OC", "CO", "NOx", "SO2", FIRE]
LAG_ORDERS = [1, 2, 3, 4, 5, 6, 7]

# Species for rolling statistics.
ROLL_SPECIES = ["PM2.5", "PM10", "BC", "OC", FIRE]
ROLL_WINDOWS = [7, 14, 30]

TARGET = "PM2.5"
TARGET_LEAD = "y_next"


def load_raw(data_dir: str) -> pd.DataFrame:
    """Load emission inventory and merge per-district daily meteorology.

    Supports two weather data layouts:
      1. Per-district CSVs  : <District>_daily_weather*.csv  (one file per district)
      2. Single master CSV  : any CSV that contains a district/site column alongside
                              weather variables (e.g. rajasthan_weather_2002_2023.csv)
    """
    emis_path = os.path.join(data_dir, "raw", "rajasthan_emissions_2002_2023.csv")
    df = pd.read_csv(emis_path)
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Standardize district capitalization
    name_map = {
        "sawai madhopur": "Sawai Madhopur",
        "Sawai madhopur": "Sawai Madhopur"
    }
    df["Site"] = df["Site"].apply(lambda s: name_map.get(str(s).strip(), str(s).strip()))

    # ------------------------------------------------------------------ #
    # Unified column normaliser — handles both old and new file formats.  #
    # ------------------------------------------------------------------ #
    COL_MAP = {
        # Wind speed
        "Wind_Speed_m_s": "WS", "wind_speed_ms": "WS", "wind_spd": "WS",
        "wind_speed_m_s": "WS",
        # Wind direction
        "Wind_Direction_deg": "WD", "wind_direction_deg": "WD", "wind_dir_deg": "WD",
        "wind_dir": "WD",
        # Humidity
        "Humidity_Percent": "RH", "relative_humidity_pct": "RH", "humidity_pct": "RH",
        "humidity": "RH", "Relative_Humidity": "RH",
        # Temperature
        "temperature_c": "TEMP", "Temperature": "TEMP", "ambient_temp_c": "TEMP",
        "temp": "TEMP", "Temp": "TEMP", "temperature": "TEMP",
        "Temp_C": "TEMP", "temp_c": "TEMP",
        # Precipitation (bonus feature)
        "precipitation_mm": "PRCP", "precip_mm": "PRCP", "rain_mm": "PRCP",
        # Date variants
        "date": "Date", "DATE": "Date", "Timestamp": "Date",
        # District/site variants
        "district": "Site", "District": "Site", "City": "Site",
        "Station": "Site", "city": "Site", "station": "Site",
    }

    wdir = os.path.join(data_dir, "raw", "weather", "district_csvs")
    frames = []
    if os.path.isdir(wdir):
        csv_files = [fn for fn in os.listdir(wdir) if fn.endswith(".csv")]
        for fn in csv_files:
            w = pd.read_csv(os.path.join(wdir, fn))
            w = w.rename(columns=COL_MAP)
            w["Date"] = pd.to_datetime(w["Date"])

            # ---- Determine if this is a per-district or master file ---- #
            is_master = "Site" in w.columns  # after rename, district col → Site

            if is_master:
                # Master CSV: normalise district names then keep all districts
                w["Site"] = w["Site"].apply(
                    lambda s: name_map.get(str(s).strip(), str(s).strip()))
            else:
                # Per-district CSV: derive site name from filename
                site = fn.split("_daily_weather")[0].strip()
                site = name_map.get(site, site)
                w["Site"] = site

            met_cols = [c for c in ["WS", "WD", "RH", "TEMP", "PRCP"] if c in w.columns]
            keep_cols = ["Date", "Site"] + met_cols
            frames.append(w[keep_cols])

    if frames:
        wx = pd.concat(frames, ignore_index=True)
        # Drop any duplicates in weather
        wx = wx.drop_duplicates(subset=["Date", "Site"])
        df = df.merge(wx, on=["Date", "Site"], how="left")
        # If TEMP was not in any file, create NaN column so downstream code is safe
        if "TEMP" not in df.columns:
            df["TEMP"] = np.nan
    else:
        for c in MET:
            df[c] = np.nan

    return df.sort_values(["Site", "Date"]).reset_index(drop=True)


def _cyclical(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar encodings. Deterministic from the date -- known at forecast time."""
    doy = df["Date"].dt.dayofyear
    df["DOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["DOY_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["Month"] = df["Date"].dt.month
    df["MON_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["MON_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DOW"] = df["Date"].dt.dayofweek
    df["Year_idx"] = df["Date"].dt.year - 2002

    # Meteorological season of the Indian subcontinent.
    m = df["Month"]
    df["Season"] = np.select(
        [m.isin([12, 1, 2]), m.isin([3, 4, 5]),
         m.isin([6, 7, 8, 9]), m.isin([10, 11])],
        [0, 1, 2, 3], default=0,
    )
    # Post-monsoon crop-residue burning window (Oct 15 - Nov 30) -- the
    # dominant driver of episodic PM2.5 emission in NW Rajasthan.
    df["Burn_window"] = ((doy >= 288) & (doy <= 334)).astype(int)
    return df


def _wind_vector(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose wind direction into u/v components.

    Raw degrees are discontinuous at 0/360, which tree splits handle badly
    and linear models handle nonsensically. u/v are continuous.
    """
    if "WD" in df.columns and "WS" in df.columns:
        rad = np.deg2rad(df["WD"])
        df["WIND_u"] = -df["WS"] * np.sin(rad)
        df["WIND_v"] = -df["WS"] * np.cos(rad)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the full leak-free design matrix, grouped by district."""
    df = df.sort_values(["Site", "Date"]).reset_index(drop=True)
    df = _cyclical(df)
    df = _wind_vector(df)

    g = df.groupby("Site", sort=False)

    new_cols = {}

    # ---- Autoregressive lags -------------------------------------------
    for c in LAG_SPECIES:
        if c not in df.columns:
            continue
        for L in LAG_ORDERS:
            new_cols[f"{c}_lag{L}"] = g[c].shift(L)

    # Meteorology lags: 1-3 days is the physically relevant dispersion memory.
    # MET now includes TEMP; WIND_u/v are derived from WS/WD.
    for c in MET + ["WIND_u", "WIND_v"]:
        if c not in df.columns:
            continue
        for L in [1, 2, 3]:
            new_cols[f"{c}_lag{L}"] = g[c].shift(L)

    # ---- Rolling statistics --------------------------------------------
    # shift(1) BEFORE rolling: window ends at t-1, never touching t or t+1.
    for c in ROLL_SPECIES:
        if c not in df.columns:
            continue
        s = g[c].shift(1)
        grp = s.groupby(df["Site"], sort=False)
        for W in ROLL_WINDOWS:
            new_cols[f"{c}_roll{W}_mean"] = grp.transform(
                lambda x, w=W: x.rolling(w, min_periods=max(2, w // 3)).mean())
            new_cols[f"{c}_roll{W}_max"] = grp.transform(
                lambda x, w=W: x.rolling(w, min_periods=max(2, w // 3)).max())
        new_cols[f"{c}_roll7_std"] = grp.transform(
            lambda x: x.rolling(7, min_periods=3).std())

    # Rolling 7-day mean for all meteorological variables (including TEMP).
    for c in MET:
        if c not in df.columns:
            continue
        s = g[c].shift(1)
        new_cols[f"{c}_roll7_mean"] = s.groupby(df["Site"], sort=False).transform(
            lambda x: x.rolling(7, min_periods=3).mean())

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # ---- Derived physico-chemical ratios --------------------------------
    eps = 1e-9
    der = {}
    der["ratio_fine_coarse"] = df["PM2.5_lag1"] / (df["PM10_lag1"] + eps)
    der["ratio_OC_BC"] = df["OC_lag1"] / (df["BC_lag1"] + eps)
    der["ratio_CO_CO2"] = df["CO_lag1"] / (df.get("CO2", pd.Series(0, index=df.index)).shift(1) + eps)
    der["biomass_index"] = df["OC_lag1"] + df["BC_lag1"]

    # Short-term tendency: is the signal building or decaying?
    der["PM25_delta_1_2"] = df["PM2.5_lag1"] - df["PM2.5_lag2"]
    der["PM25_delta_1_7"] = df["PM2.5_lag1"] - df["PM2.5_lag7"]
    der["fire_delta_1_2"] = df[f"{FIRE}_lag1"] - df[f"{FIRE}_lag2"]

    # Fire persistence over the trailing week -- fraction of active days.
    fire_lags = [df[f"{FIRE}_lag{L}"] for L in LAG_ORDERS]
    der["fire_active_days_7"] = sum((f > 0).astype(float) for f in fire_lags)
    der["fire_sum_7"] = sum(f.fillna(0) for f in fire_lags)

    # Emission persistence -- fraction of trailing week with non-zero PM2.5.
    pm_lags = [df[f"PM2.5_lag{L}"] for L in LAG_ORDERS]
    der["pm25_active_days_7"] = sum((p > 0).astype(float) for p in pm_lags)

    # Ventilation proxy: wind speed dilutes, humidity promotes growth.
    der["ventilation"] = df["WS_lag1"] * (1.0 - df["RH_lag1"] / 100.0)

    # Temperature × humidity interaction: warm+humid conditions favour secondary
    # aerosol formation and enhance PM2.5 accumulation.
    if "TEMP_lag1" in df.columns:
        der["temp_rh_interaction"] = df["TEMP_lag1"] * df["RH_lag1"]
        # Thermal inversion proxy: low temperatures + high humidity trap pollution.
        der["inversion_proxy"] = (1.0 / (df["TEMP_lag1"].clip(lower=1.0))) * df["RH_lag1"]

    df = pd.concat([df, pd.DataFrame(der, index=df.index)], axis=1)

    # ---- Target: strictly t+1 -------------------------------------------
    df[TARGET_LEAD] = g[TARGET].shift(-1)

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All model-visible columns. Excludes same-day observations and target."""
    banned = set(SPECIES) | {FIRE, TARGET_LEAD, "Date", "Site", "Month", "DOW"} | set(MET) | {"WIND_u", "WIND_v"}
    return [c for c in df.columns
            if c not in banned and pd.api.types.is_numeric_dtype(df[c])]


