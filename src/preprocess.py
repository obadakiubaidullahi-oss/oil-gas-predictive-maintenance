# ============================================================
# src/preprocess.py
#
# PURPOSE: Load the raw NASA CMAPSS data, clean it, engineer
# useful features, calculate Remaining Useful Life (RUL), and
# save the processed data ready for model training.
#
# WHAT IS RUL?
#   RUL = Remaining Useful Life = how many cycles until failure
#   Example: if a unit has 300 total cycles and we're at cycle 250,
#   then RUL = 50. This is our PREDICTION TARGET.
#
# HOW TO RUN: python src/preprocess.py
# OUTPUT: Saves files to data/processed/ folder
# ============================================================

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

# ─── Paths ────────────────────────────────────────────────────────────────────
RAW_DATA_DIR       = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR         = "models"

# File names (NASA CMAPSS convention)
TRAIN_FILE = os.path.join(RAW_DATA_DIR, "train_FD001.txt")
TEST_FILE  = os.path.join(RAW_DATA_DIR, "test_FD001.txt")
RUL_FILE   = os.path.join(RAW_DATA_DIR, "RUL_FD001.txt")

# ─── Column Definitions ────────────────────────────────────────────────────────
# The CMAPSS files have NO headers, so we name every column manually.
# Columns: unit_id, cycle, 3 operational settings, 21 sensor measurements.
SENSOR_NAMES     = [f"sensor_{i}" for i in range(1, 22)]
OP_SETTING_NAMES = [f"op_setting_{i}" for i in range(1, 4)]

ALL_COLUMNS = ["unit_id", "cycle"] + OP_SETTING_NAMES + SENSOR_NAMES

# ─── Sensors to KEEP after filtering out noise ────────────────────────────────
# Some sensors barely change at all (near-constant values) — they carry
# no useful signal for predicting failure. We drop them to reduce noise.
# These sensor indices (1-based) showed meaningful variation in the real data.
USEFUL_SENSORS = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_7",  "sensor_8",
    "sensor_9",  "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21"
]

# ─── Maximum RUL cap ───────────────────────────────────────────────────────────
# Early in a machine's life, predicting exact RUL doesn't matter much.
# We cap RUL at 125 cycles to focus the model on the danger zone.
# (Standard practice in CMAPSS literature)
MAX_RUL = 125


# ==============================================================================
# STEP 1: Load Raw Data
# ==============================================================================

def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Reads a raw CMAPSS .txt file into a pandas DataFrame.
    
    The files are space-separated with no column headers.
    We add column names manually.
    
    Args:
        filepath: Path to the .txt file
    
    Returns:
        DataFrame with named columns
    """
    print(f"  Loading: {filepath}")
    
    df = pd.read_csv(
        filepath,
        sep=r"\s+",         # Split on any whitespace (spaces or tabs)
        header=None,        # No header row in the file
        names=ALL_COLUMNS,  # Assign our column names
        engine="python"     # Needed for regex separator
    )
    
    # Drop the last two columns if they're empty (common CMAPSS artifact)
    df = df.dropna(axis=1, how="all")
    
    print(f"  ✅ Loaded {len(df)} rows, {df.shape[1]} columns")
    print(f"     Units: {df['unit_id'].nunique()} | "
          f"Cycles: {df['cycle'].min()}–{df['cycle'].max()}")
    
    return df


# ==============================================================================
# STEP 2: Calculate Remaining Useful Life (RUL) for Training Data
# ==============================================================================

def add_rul_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a 'RUL' column to training data.
    
    For training data, we know WHEN each unit failed (its max cycle).
    So: RUL at cycle t = max_cycle - t
    
    Then we cap it at MAX_RUL because early-life RUL isn't informative.
    
    Args:
        df: Training DataFrame (must have unit_id and cycle columns)
    
    Returns:
        DataFrame with added 'RUL' column
    """
    print("\n  Calculating Remaining Useful Life (RUL)...")
    
    # Find the last cycle for each unit (= the cycle it failed)
    max_cycles = df.groupby("unit_id")["cycle"].max().reset_index()
    max_cycles.columns = ["unit_id", "max_cycle"]
    
    # Merge back so every row knows its unit's total life
    df = df.merge(max_cycles, on="unit_id", how="left")
    
    # RUL = cycles remaining until failure
    df["RUL"] = df["max_cycle"] - df["cycle"]
    
    # Cap RUL so early-life entries don't dominate training
    # A unit with RUL=200 and RUL=125 both mean "healthy" — cap them the same
    df["RUL"] = df["RUL"].clip(upper=MAX_RUL)
    
    # Remove the helper column
    df = df.drop(columns=["max_cycle"])
    
    rul_stats = df["RUL"].describe()
    print(f"  ✅ RUL range: {df['RUL'].min():.0f} to {df['RUL'].max():.0f} cycles")
    print(f"     Mean RUL: {rul_stats['mean']:.1f} | Median: {rul_stats['50%']:.1f}")
    
    return df


# ==============================================================================
# STEP 3: Drop Constant / Low-Variance Sensors
# ==============================================================================

def drop_constant_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes sensor columns that barely change over time.
    
    A sensor with near-zero variance tells us nothing about degradation.
    Keeping such columns adds noise and confuses the model.
    
    Args:
        df: DataFrame with all sensor columns
    
    Returns:
        DataFrame with only informative sensor columns kept
    """
    print("\n  Removing low-signal sensors...")
    
    # Only keep sensors that are in our curated useful list
    cols_to_keep = (
        ["unit_id", "cycle"] 
        + OP_SETTING_NAMES 
        + [s for s in USEFUL_SENSORS if s in df.columns]
    )
    
    # Also keep RUL if it's there (training data only)
    if "RUL" in df.columns:
        cols_to_keep.append("RUL")
    
    removed = [c for c in SENSOR_NAMES if c not in USEFUL_SENSORS]
    print(f"  ✅ Kept {len(USEFUL_SENSORS)} sensors, "
          f"dropped {len(removed)} low-variance sensors")
    
    return df[cols_to_keep]


# ==============================================================================
# STEP 4: Feature Engineering — Rolling Window Statistics
# ==============================================================================

def add_rolling_features(df: pd.DataFrame,
                          window: int = 10) -> pd.DataFrame:
    """
    Creates rolling window statistics for each sensor.
    
    Why? A single sensor reading is noisy. But a TREND over the last
    10 cycles is more informative:
    - Rolling MEAN: smooths noise, shows average condition
    - Rolling STD:  shows how erratic/unstable the sensor has become
                    (increasing variance often signals degradation)
    
    Args:
        df: DataFrame with sensor columns
        window: Number of past cycles to include in the window
    
    Returns:
        DataFrame with new rolling feature columns added
    """
    print(f"\n  Creating rolling window features (window={window} cycles)...")
    
    sensor_cols = [c for c in df.columns 
                   if c.startswith("sensor_")]
    
    new_feature_dfs = []
    
    for unit_id, unit_df in df.groupby("unit_id"):
        unit_df = unit_df.sort_values("cycle").copy()
        
        for col in sensor_cols:
            # Rolling mean: average sensor value over last N cycles
            unit_df[f"{col}_rolling_mean"] = (
                unit_df[col]
                .rolling(window=window, min_periods=1)
                .mean()
            )
            
            # Rolling std: volatility/instability over last N cycles
            unit_df[f"{col}_rolling_std"] = (
                unit_df[col]
                .rolling(window=window, min_periods=1)
                .std()
                .fillna(0)   # First few cycles have no std yet → set to 0
            )
        
        new_feature_dfs.append(unit_df)
    
    result_df = pd.concat(new_feature_dfs, ignore_index=True)
    
    new_cols = [c for c in result_df.columns if "rolling" in c]
    print(f"  ✅ Added {len(new_cols)} rolling features "
          f"({len(sensor_cols)} sensors × 2 stats)")
    
    return result_df


# ==============================================================================
# STEP 5: Normalize Sensor Values (Scale to 0–1 range)
# ==============================================================================

def normalize_features(train_df: pd.DataFrame,
                        test_df: pd.DataFrame) -> tuple[pd.DataFrame,
                                                         pd.DataFrame,
                                                         MinMaxScaler]:
    """
    Scales all sensor and feature values to the [0, 1] range.
    
    Why normalize?
    - Sensor_2 might have values like 641.82 while sensor_14 has 14.78
    - ML models treat large numbers as more important (they're not!)
    - Normalizing puts every feature on equal footing
    
    IMPORTANT: We fit the scaler ONLY on training data, then apply
    it to both train and test. This prevents "data leakage" — where
    the model accidentally sees test information during training.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
    
    Returns:
        Tuple of (scaled_train_df, scaled_test_df, fitted_scaler)
    """
    print("\n  Normalizing feature values to [0, 1] range...")
    
    # Identify columns that need scaling (all sensor/feature columns)
    # We do NOT scale: unit_id, cycle, RUL (these aren't input features)
    exclude_cols = {"unit_id", "cycle", "RUL"}
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]
    
    scaler = MinMaxScaler()
    
    # Fit on training data only, then transform both datasets
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])
    
    print(f"  ✅ Scaled {len(feature_cols)} feature columns")
    print(f"     Scaler fit on {len(train_df)} training rows")
    
    return train_df, test_df, scaler


# ==============================================================================
# STEP 6: Handle Missing Values
# ==============================================================================

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Checks for and fills any NaN (missing) values.
    
    Rolling window calculations can leave NaNs at the start of sequences.
    We fill these forward (use the last known value) then backward.
    
    Args:
        df: DataFrame potentially with NaN values
    
    Returns:
        DataFrame with no missing values
    """
    n_missing = df.isnull().sum().sum()
    
    if n_missing > 0:
        print(f"\n  Found {n_missing} missing values — filling with forward fill...")
        df = df.fillna(method="ffill").fillna(method="bfill").fillna(0)
        print(f"  ✅ All missing values resolved")
    else:
        print(f"\n  ✅ No missing values found")
    
    return df


# ==============================================================================
# MAIN PIPELINE: Run all steps in order
# ==============================================================================

def run_preprocessing_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs the complete preprocessing pipeline from raw files to cleaned data.
    
    Steps:
    1. Load raw data
    2. Add RUL labels (train only)
    3. Remove useless sensors
    4. Add rolling features
    5. Handle missing values
    6. Normalize features
    7. Save outputs
    
    Returns:
        Tuple of (processed_train_df, processed_test_df)
    """
    
    print("\n" + "=" * 60)
    print("  PREPROCESSING PIPELINE")
    print("  Oil & Gas Predictive Maintenance")
    print("=" * 60)
    
    # ── Verify files exist ──────────────────────────────────────────────────
    for fpath in [TRAIN_FILE, TEST_FILE, RUL_FILE]:
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"\n❌ File not found: {fpath}\n"
                "Please run one of:\n"
                "  python src/generate_sample_data.py  (synthetic data)\n"
                "  python src/download_data.py          (real dataset info)"
            )
    
    # ── STEP 1: Load ────────────────────────────────────────────────────────
    print("\n[Step 1/6] Loading raw data...")
    train_df = load_raw_data(TRAIN_FILE)
    test_df  = load_raw_data(TEST_FILE)
    
    # Load RUL values for test set (ground truth for evaluation)
    rul_df = pd.read_csv(RUL_FILE, header=None, names=["RUL"])
    
    print(f"\n  Test set RUL stats:")
    print(f"  Min RUL: {rul_df['RUL'].min()} | "
          f"Max RUL: {rul_df['RUL'].max()} | "
          f"Mean: {rul_df['RUL'].mean():.1f}")
    
    # ── STEP 2: Add RUL to training data ────────────────────────────────────
    print("\n[Step 2/6] Calculating Remaining Useful Life...")
    train_df = add_rul_column(train_df)
    
    # For test data: RUL at the LAST cycle of each unit's sequence
    # We'll add this during evaluation
    
    # ── STEP 3: Drop noisy sensors ──────────────────────────────────────────
    print("\n[Step 3/6] Removing low-signal sensors...")
    train_df = drop_constant_sensors(train_df)
    test_df  = drop_constant_sensors(test_df)
    
    # ── STEP 4: Rolling window features ─────────────────────────────────────
    print("\n[Step 4/6] Engineering rolling features...")
    train_df = add_rolling_features(train_df, window=10)
    test_df  = add_rolling_features(test_df,  window=10)
    
    # ── STEP 5: Handle missing values ───────────────────────────────────────
    print("\n[Step 5/6] Handling missing values...")
    train_df = handle_missing_values(train_df)
    test_df  = handle_missing_values(test_df)
    
    # ── STEP 6: Normalize ───────────────────────────────────────────────────
    print("\n[Step 6/6] Normalizing features...")
    train_df, test_df, scaler = normalize_features(train_df, test_df)
    
    # ── Save outputs ────────────────────────────────────────────────────────
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    train_out = os.path.join(PROCESSED_DATA_DIR, "train_processed.csv")
    test_out  = os.path.join(PROCESSED_DATA_DIR, "test_processed.csv")
    rul_out   = os.path.join(PROCESSED_DATA_DIR, "rul_test.csv")
    scaler_out = os.path.join(MODELS_DIR, "scaler.pkl")
    
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out,   index=False)
    rul_df.to_csv(rul_out,     index=False)
    joblib.dump(scaler, scaler_out)
    
    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\n📁 Saved to {PROCESSED_DATA_DIR}/")
    print(f"   train_processed.csv  → {train_df.shape}")
    print(f"   test_processed.csv   → {test_df.shape}")
    print(f"   rul_test.csv         → {rul_df.shape}")
    print(f"\n📁 Saved to {MODELS_DIR}/")
    print(f"   scaler.pkl           → feature normalizer")
    print(f"\n📊 Feature summary:")
    
    feature_cols = [c for c in train_df.columns 
                    if c not in {"unit_id", "cycle", "RUL"}]
    print(f"   Total input features: {len(feature_cols)}")
    print(f"   Training samples:     {len(train_df)}")
    print(f"   Test samples:         {len(test_df)}")
    
    print("\n🚀 Next step: python src/train.py")
    
    return train_df, test_df


if __name__ == "__main__":
    run_preprocessing_pipeline()
