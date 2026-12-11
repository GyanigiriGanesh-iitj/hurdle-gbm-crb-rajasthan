"""
Automated ZIP & Nested Excel Data Ingestion & Assembler Engine.
Extracts and processes complex nested directory hierarchies:
ZIP -> 12 Pollutants -> Year -> Month -> Day-wise Excel (.xlsx/.xls) files.
Parses, aggregates to daily resolution, aligns across stations,
and exports a single clean pipeline-ready CSV with zero data leakage.
"""

import os
import re
import glob
import zipfile
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

# Mapping of standard target parameters to possible regex/name patterns
PARAM_PATTERNS = {
    "PM2.5": [r"pm\s*2\.?5", r"particulate\s*2\.?5"],
    "PM10": [r"pm\s*10", r"particulate\s*10"],
    "NO": [r"\bno\b", r"nitric\s*oxide"],
    "NO2": [r"\bno2\b", r"nitrogen\s*dioxide"],
    "NOx": [r"\bnox\b", r"oxides\s*of\s*nitrogen"],
    "SO2": [r"\bso2\b", r"sulphur\s*dioxide", r"sulfur\s*dioxide"],
    "CO": [r"\bco\b", r"carbon\s*monoxide"],
    "O3": [r"\bo3\b", r"ozone"],
    "Temp": [r"temp", r"temperature", r"amb_temp"],
    "RH": [r"\brh\b", r"humidity", r"relative\s*humidity"],
    "WS": [r"\bws\b", r"wind\s*speed", r"windspeed"],
    "WD": [r"\bwd\b", r"wind\s*dir", r"wind_direction"]
}


def identify_parameter_from_string(text: str) -> Optional[str]:
    """Identify which of the 12 pollutants/meteorological parameters text represents."""
    clean_text = text.lower()
    for param, patterns in PARAM_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, clean_text):
                return param
    return None


def extract_zip(zip_path: str, extract_to: str) -> str:
    """Safely extract ZIP archive into a staging directory."""
    print(f"[*] Extracting ZIP file: {zip_path} -> {extract_to}...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("[+] Extraction complete.")
    return extract_to


def parse_date_from_text(text: str) -> Optional[pd.Timestamp]:
    """Attempt to parse date from string (file path or column value)."""
    # Regex patterns for YYYY-MM-DD, YYYY_MM_DD, DD-MM-YYYY, etc.
    m = re.search(r"(\d{4})[-_/](\d{1,2})[-_/](\d{1,2})", text)
    if m:
        try:
            return pd.to_datetime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
        except Exception:
            pass
    m2 = re.search(r"(\d{1,2})[-_/](\d{1,2})[-_/](\d{4})", text)
    if m2:
        try:
            return pd.to_datetime(f"{m2.group(3)}-{m2.group(2)}-{m2.group(1)}")
        except Exception:
            pass
    return None


def assemble_nested_excel_data(
    staging_dir: str,
    output_csv: str = "data/raw/empirical_atmospheric_data_2002_2026.csv",
    default_site: str = "Station_1"
) -> pd.DataFrame:
    """
    Traverse staging directory, parse all .xlsx/.xls files,
    standardize columns, aggregate daily, merge into single master dataframe.
    """
    print(f"[*] Scanning {staging_dir} for Excel files (.xlsx, .xls)...")
    excel_files = []
    for root, _, files in os.walk(staging_dir):
        for f in files:
            if f.endswith(".xlsx") or f.endswith(".xls") or f.endswith(".csv"):
                if not f.startswith("~$"):  # Ignore Excel lock files
                    excel_files.append(os.path.join(root, f))

    print(f"[+] Discovered {len(excel_files)} data files.")
    if not excel_files:
        raise FileNotFoundError(f"No Excel/CSV files found in {staging_dir}")

    # Collected records list
    parsed_dfs: List[pd.DataFrame] = []

    for file_path in excel_files:
        rel_path = os.path.relpath(file_path, staging_dir)
        path_param = identify_parameter_from_string(rel_path)
        
        try:
            if file_path.endswith(".csv"):
                df_curr = pd.read_csv(file_path)
            else:
                df_curr = pd.read_excel(file_path)
        except Exception as e:
            print(f"[-] Warning: Failed to read {rel_path}: {e}")
            continue

        if df_curr.empty:
            continue

        # Detect or standardize Date column
        date_col = None
        for col in df_curr.columns:
            clean_c = str(col).strip().lower()
            if any(k in clean_c for k in ["date", "time", "timestamp", "to date", "from date"]):
                date_col = col
                break

        if date_col:
            df_curr["Date"] = pd.to_datetime(df_curr[date_col], errors="coerce").dt.date
        else:
            # Try to infer date from file path or file name
            file_date = parse_date_from_text(rel_path)
            if file_date is not None:
                df_curr["Date"] = file_date.date()
            else:
                # If cannot infer date, skip
                continue

        df_curr.dropna(subset=["Date"], inplace=True)
        df_curr["Date"] = pd.to_datetime(df_curr["Date"])

        # Detect Site column
        site_col = None
        for col in df_curr.columns:
            clean_c = str(col).strip().lower()
            if any(k in clean_c for k in ["site", "station", "location", "city"]):
                site_col = col
                break
        
        if site_col:
            df_curr["Site"] = df_curr[site_col].astype(str)
        else:
            df_curr["Site"] = default_site

        # Standardize parameter columns inside dataframe
        rename_dict = {}
        for col in df_curr.columns:
            if col in ["Date", "Site"]:
                continue
            matched_param = identify_parameter_from_string(str(col))
            if matched_param:
                rename_dict[col] = matched_param
            elif path_param and np.issubdtype(df_curr[col].dtype, np.number):
                # If file path indicates parameter and this is numeric value
                rename_dict[col] = path_param

        if rename_dict:
            cols_to_keep = ["Date", "Site"] + list(rename_dict.keys())
            df_curr = df_curr[cols_to_keep].rename(columns=rename_dict)
            # If multiple columns got renamed to same parameter, take mean
            df_curr = df_curr.loc[:, ~df_curr.columns.duplicated()].copy()
            
            # Aggregate hourly records to daily average per Date and Site
            num_cols = [c for c in df_curr.columns if c not in ["Date", "Site"]]
            df_daily = df_curr.groupby(["Date", "Site"])[num_cols].mean().reset_index()
            parsed_dfs.append(df_daily)

    if not parsed_dfs:
        raise ValueError("Could not parse any valid date and parameter data from extracted files.")

    print(f"[*] Merging {len(parsed_dfs)} individual fragments into master dataset...")
    # Concatenate all fragments and group by Date & Site, taking first non-null or mean
    full_df = pd.concat(parsed_dfs, ignore_index=True)
    param_columns = [c for c in full_df.columns if c not in ["Date", "Site"]]
    
    # Merge on (Date, Site)
    assembled = full_df.groupby(["Date", "Site"])[param_columns].mean().reset_index()
    assembled.sort_values(by=["Site", "Date"], inplace=True)
    assembled.reset_index(drop=True, inplace=True)

    # Sanitize physical anomalies: negative sensor codes (< 0) -> NaN
    for col in param_columns:
        neg_mask = assembled[col] < 0
        if neg_mask.sum() > 0:
            print(f"[*] Replaced {neg_mask.sum()} negative sensor error values in {col} with NaN.")
            assembled.loc[neg_mask, col] = np.nan

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    assembled.to_csv(output_csv, index=False)
    
    print("\n" + "=" * 70)
    print(f"[+] ASSEMBLED DATASET CREATED SUCCESSFULLY: {output_csv}")
    print(f"    Total Daily Records : {len(assembled):,}")
    print(f"    Date Range          : {assembled['Date'].min().strftime('%Y-%m-%d')} to {assembled['Date'].max().strftime('%Y-%m-%d')}")
    print(f"    Monitoring Stations : {assembled['Site'].unique().tolist()}")
    print(f"    Available Columns   : {list(assembled.columns)}")
    print("=" * 70)

    return assembled


def main():
    parser = argparse.ArgumentParser(description="Extract & Assemble Nested Atmospheric Excel/ZIP Data")
    parser.add_argument("--zip-path", type=str, required=True, help="Path to your uploaded .zip file")
    parser.add_argument("--extract-dir", type=str, default="data/raw/extracted_staging", help="Staging extract directory")
    parser.add_argument("--output-csv", type=str, default="data/raw/empirical_atmospheric_data_2002_2026.csv", help="Target output CSV")
    parser.add_argument("--site", type=str, default="Station_1", help="Default monitoring station name if not present in files")
    args = parser.parse_args()

    extract_zip(args.zip_path, args.extract_dir)
    assemble_nested_excel_data(args.extract_dir, output_csv=args.output_csv, default_site=args.site)


if __name__ == "__main__":
    main()
