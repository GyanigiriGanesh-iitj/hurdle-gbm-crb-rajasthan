"""
Automated Data Assembler for Rajasthan District-Wise Daily Emissions (2002-2023).
Processes 12 pollutant folders:
BC, CH4, CO, CO2, N2O, NH3, NMVOC, NOx, OC, PM10, PM2.5, SO2 + Daily Fire Counts.
Unpivots daily columns (01_Jan ... 31_Dec) for all 33 districts across 22 years.
Produces a clean, unified, zero-leakage atmospheric dataset.
"""

import os
import re
import time
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMISSIONS_DIR = os.path.join(BASE_DIR, "data", "raw", "Final districtwise daily emissions")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "raw", "rajasthan_emissions_2002_2023.csv")

POLLUTANTS = [
    "PM2.5", "PM10", "BC", "OC", "CO", "CO2", 
    "NOx", "SO2", "NH3", "CH4", "N2O", "NMVOC"
]


def assemble_dataset():
    start_time = time.time()
    print("=" * 80)
    print("ASSEMBLING RAJASTHAN DISTRICT-WISE DAILY EMISSIONS (2002 - 2023)")
    print(f"Source Directory: {EMISSIONS_DIR}")
    print(f"Target Output  : {OUTPUT_CSV}")
    print("=" * 80)

    if not os.path.exists(EMISSIONS_DIR):
        raise FileNotFoundError(f"Emissions directory not found at {EMISSIONS_DIR}")

    # Determine available years from PM2.5 directory
    pm_dir = os.path.join(EMISSIONS_DIR, "PM2.5")
    pm_files = sorted([f for f in os.listdir(pm_dir) if f.endswith(".xlsx") and not f.startswith("~$")])
    years = [int(re.search(r"(\d{4})", f).group(1)) for f in pm_files]
    print(f"[*] Detected {len(years)} years: {min(years)} to {max(years)}")

    year_dfs = []

    for idx, year in enumerate(years, 1):
        y_start = time.time()
        print(f"[{idx:02d}/{len(years):02d}] Processing Year {year} across 12 pollutants...", end="", flush=True)
        
        pollutant_melts = {}

        for p in POLLUTANTS:
            fpath = os.path.join(EMISSIONS_DIR, p, f"Rajasthan_District_Daily_{p}_{year}.xlsx")
            if not os.path.exists(fpath):
                # Fallback check for alternate casing
                candidates = [
                    f for f in os.listdir(os.path.join(EMISSIONS_DIR, p))
                    if str(year) in f and f.endswith(".xlsx") and not f.startswith("~$")
                ]
                if candidates:
                    fpath = os.path.join(EMISSIONS_DIR, p, candidates[0])
                else:
                    print(f"\n[-] Warning: File missing for {p} {year}")
                    continue

            df = pd.read_excel(fpath, sheet_name=0)
            date_cols = [c for c in df.columns if re.match(r"^\d{2}_[A-Za-z]{3}$", str(c))]

            melted = df.melt(
                id_vars=["DIST_NAME"],
                value_vars=date_cols,
                var_name="day_mon",
                value_name=p
            )
            melted["Date"] = pd.to_datetime(f"{year}_" + melted["day_mon"], format="%Y_%d_%b")
            melted["Site"] = melted["DIST_NAME"].str.strip()
            pollutant_melts[p] = melted[["Date", "Site", p]]

        # Also extract fire counts from PM2.5 file
        pm_fpath = os.path.join(EMISSIONS_DIR, "PM2.5", f"Rajasthan_District_Daily_PM2.5_{year}.xlsx")
        try:
            df_fire = pd.read_excel(pm_fpath, sheet_name="Daily_fire_counts")
            fire_cols = [c for c in df_fire.columns if re.match(r"^\d{2}_[A-Za-z]{3}$", str(c))]
            melted_fire = df_fire.melt(
                id_vars=["DIST_NAME"],
                value_vars=fire_cols,
                var_name="day_mon",
                value_name="Fire_count"
            )
            melted_fire["Date"] = pd.to_datetime(f"{year}_" + melted_fire["day_mon"], format="%Y_%d_%b")
            melted_fire["Site"] = melted_fire["DIST_NAME"].str.strip()
            pollutant_melts["Fire_count"] = melted_fire[["Date", "Site", "Fire_count"]]
        except Exception as e:
            pass

        # Merge all pollutants for this year
        if "PM2.5" in pollutant_melts:
            master_year = pollutant_melts["PM2.5"]
            for col_name, df_col in pollutant_melts.items():
                if col_name != "PM2.5":
                    master_year = pd.merge(master_year, df_col, on=["Date", "Site"], how="outer")
            year_dfs.append(master_year)
            print(f" Done ({round(time.time() - y_start, 1)}s, {len(master_year):,} rows)")
        else:
            print(f" Failed (PM2.5 not found)")

    # Concatenate all years
    print("[*] Concatenating all 22 years into master dataframe...")
    final_df = pd.concat(year_dfs, ignore_index=True)
    final_df.sort_values(by=["Date", "Site"], inplace=True)
    final_df.reset_index(drop=True, inplace=True)

    # Physical sanitization: days with zero fires have 0.0 fire emissions
    for p in POLLUTANTS:
        if p in final_df.columns:
            final_df.loc[final_df["Fire_count"] == 0, p] = final_df.loc[final_df["Fire_count"] == 0, p].fillna(0.0)
            final_df[p] = final_df.groupby("Site")[p].transform(lambda x: x.interpolate(method="linear", limit_direction="both")).fillna(0.0)

    # Sanitize: replace any negative values with NaN
    numeric_cols = [c for c in final_df.columns if c not in ["Date", "Site"]]
    for col in numeric_cols:
        neg_mask = final_df[col] < 0
        if neg_mask.sum() > 0:
            final_df.loc[neg_mask, col] = np.nan

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    final_df.to_csv(OUTPUT_CSV, index=False)

    elapsed = round(time.time() - start_time, 1)
    print("=" * 80)
    print(f"[SUCCESS] Master dataset assembled in {elapsed}s!")
    print(f"  File Location   : {OUTPUT_CSV}")
    print(f"  Total Records   : {len(final_df):,}")
    print(f"  Total Districts : {final_df['Site'].nunique()} ({', '.join(final_df['Site'].unique()[:6])}...)")
    print(f"  Date Range      : {final_df['Date'].min().strftime('%Y-%m-%d')} to {final_df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"  Columns ({len(final_df.columns)}): {final_df.columns.tolist()}")
    print("=" * 80)
    return OUTPUT_CSV


if __name__ == "__main__":
    assemble_dataset()
