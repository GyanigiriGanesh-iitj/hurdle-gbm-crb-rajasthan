"""
Central Configuration Module for PM2.5 Atmospheric Forecasting Pipeline.
Defines paths, feature definitions, split boundaries, and hyperparameter dataclasses.
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any

# Root paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "predictions")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")


@dataclass
class AtmosphericFeatureConfig:
    """Air Quality, Emissions, and Fire Activity feature schema."""
    target: str = "PM2.5"
    target_lead: str = "PM2.5_lead1"  # Day-ahead t+1 prediction
    
    air_quality_features: List[str] = field(
        default_factory=lambda: [
            "PM2.5", "PM10", "BC", "OC", "CO", "CO2",
            "NOx", "SO2", "NH3", "CH4", "N2O", "NMVOC", "Fire_count"
        ]
    )
    
    meteorological_features: List[str] = field(
        default_factory=lambda: [
            "RH", "WS", "WD", "Temp"
        ]
    )
    
    # Features selected for lag generation (t-1 to t-7)
    lag_features: List[str] = field(
        default_factory=lambda: [
            "PM2.5", "PM10", "BC", "OC", "CO", "NOx", "SO2", "Fire_count"
        ]
    )
    lag_orders: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7])
    
    # Features for rolling statistics (7-day and 30-day)
    rolling_features: List[str] = field(
        default_factory=lambda: [
            "PM2.5", "PM10", "BC", "Fire_count"
        ]
    )
    rolling_windows: List[int] = field(default_factory=lambda: [7, 30])
    
    # Lookback window for sequence models (BiLSTM & Transformer)
    seq_window_size: int = 7


@dataclass
class SplitConfig:
    """Chronological split dates conforming to strict 80-10-10 temporal protocol."""
    start_date: str = "2002-01-01"
    train_end: str = "2019-07-02"       # 80% Earliest Continuous Training Partition
    val_start: str = "2019-07-03"
    val_end: str = "2021-10-01"         # 10% Validation & Early Stopping Partition
    test_start: str = "2021-10-02"
    test_end: str = "2023-12-31"        # 10% Independent Out-of-Sample Test Partition


@dataclass
class PipelineConfig:
    """Master Pipeline Configuration."""
    seed: int = 42
    imputation_method: str = "knn"  # 'knn' or 'missforest'
    knn_neighbors: int = 11
    batch_size: int = 64
    epochs: int = 45
    early_stopping_patience: int = 8
    learning_rate: float = 0.001
    
    features: AtmosphericFeatureConfig = field(default_factory=AtmosphericFeatureConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    
    # Sites configuration for multi-site modeling
    sites: List[str] = field(
        default_factory=lambda: ["Site_Central", "Site_Industrial", "Site_Suburban"]
    )
    
    # Output directories
    raw_data_dir: str = RAW_DATA_DIR
    processed_data_dir: str = PROCESSED_DATA_DIR
    figures_dir: str = FIGURES_DIR
    models_dir: str = MODELS_DIR
    predictions_dir: str = PREDICTIONS_DIR
    reports_dir: str = REPORTS_DIR


def ensure_directories():
    """Ensure all required project directories exist."""
    dirs = [
        RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR,
        FIGURES_DIR, MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
