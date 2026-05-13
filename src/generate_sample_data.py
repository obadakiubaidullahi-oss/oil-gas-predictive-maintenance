# ============================================================
# src/generate_sample_data.py
#
# PURPOSE: Generates realistic SYNTHETIC data in the exact same
# format as the NASA CMAPSS dataset. This lets you run the full
# pipeline WITHOUT needing to download the real dataset first.
#
# HOW TO RUN: python src/generate_sample_data.py
# OUTPUT: Saves files to data/raw/ folder
# ============================================================

import numpy as np
import pandas as pd
import os

# --- Fix random seed so results are reproducible ---
np.random.seed(42)

# --- Configuration ---
RAW_DATA_DIR = "data/raw"
N_UNITS = 100           # Number of equipment units (engines/compressors)
MAX_CYCLES = 300        # Maximum operating cycles before failure
N_SENSORS = 21          # Number of sensor readings (matches real CMAPSS)
N_OP_SETTINGS = 3       # Number of operational condition settings

# --- Column names (matching official CMAPSS format) ---
# These are the exact same sensor names as the NASA dataset
SENSOR_NAMES = [f"sensor_{i}" for i in range(1, N_SENSORS + 1)]
OP_SETTING_NAMES = [f"op_setting_{i}" for i in range(1, N_OP_SETTINGS + 1)]

COLUMNS = ["unit_id", "cycle"] + OP_SETTING_NAMES + SENSOR_NAMES


def generate_sensor_degradation(cycles: np.ndarray, max_cycle: int) -> np.ndarray:
    """
    Simulates sensor degradation over time.
    
    Real equipment sensors show slowly drifting values as the equipment
    wears down. We simulate this with a gradual trend + random noise.
    
    Args:
        cycles: Array of cycle numbers (timesteps)
        max_cycle: Total life of this unit
    
    Returns:
        Array of sensor values showing degradation pattern
    """
    # Normalized time from 0 (new) to 1 (failed)
    time_ratio = cycles / max_cycle
    
    # Degradation signal: starts near 0, increases toward end of life
    # Using a slight curve (power of 1.5) to simulate accelerating wear
    degradation = time_ratio ** 1.5
    
    # Add random noise to simulate real sensor measurement variability
    noise = np.random.normal(0, 0.02, size=len(cycles))
    
    return degradation + noise


def generate_unit_data(unit_id: int) -> pd.DataFrame:
    """
    Generates all sensor data for ONE equipment unit over its lifetime.
    
    Args:
        unit_id: Equipment identifier number
    
    Returns:
        DataFrame with sensor readings for every cycle of this unit's life
    """
    # Each unit has a slightly different total life (random variation)
    max_cycle = np.random.randint(100, MAX_CYCLES)
    cycles = np.arange(1, max_cycle + 1)
    
    rows = []
    for cycle in cycles:
        row = {
            "unit_id": unit_id,
            "cycle": cycle,
        }
        
        # --- Operational settings (environmental conditions) ---
        # These represent altitude, speed, throttle settings, etc.
        for i, op in enumerate(OP_SETTING_NAMES):
            row[op] = np.random.uniform(-0.5, 0.5)
        
        # --- Sensor readings ---
        # Some sensors INCREASE as equipment degrades (like temperature, vibration)
        # Some sensors DECREASE (like efficiency, pressure ratio)
        # Some sensors are mostly noise (unrelated to degradation)
        for j, sensor in enumerate(SENSOR_NAMES):
            base_value = np.random.uniform(20, 100)   # Starting value
            
            if j % 3 == 0:
                # Increasing sensor (e.g., temperature, vibration)
                degradation = generate_sensor_degradation(
                    np.array([cycle]), max_cycle
                )[0]
                row[sensor] = base_value + degradation * 30
            
            elif j % 3 == 1:
                # Decreasing sensor (e.g., efficiency)
                degradation = generate_sensor_degradation(
                    np.array([cycle]), max_cycle
                )[0]
                row[sensor] = base_value - degradation * 20
            
            else:
                # Mostly noise sensor (low signal-to-noise ratio)
                row[sensor] = base_value + np.random.normal(0, 2)
        
        rows.append(row)
    
    return pd.DataFrame(rows, columns=COLUMNS)


def generate_full_dataset(n_units: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generates train data, test data, and true RUL (Remaining Useful Life) labels.
    
    In the CMAPSS format:
    - TRAIN data: Full run-to-failure sequences (we know when each unit died)
    - TEST data: Partial sequences (we must PREDICT when they'll fail)
    - RUL labels: The true remaining life at the END of each test sequence
    
    Args:
        n_units: Number of equipment units to simulate
    
    Returns:
        Tuple of (train_df, test_df, rul_df)
    """
    print(f"Generating data for {n_units} equipment units...")
    
    all_units = []
    for unit_id in range(1, n_units + 1):
        unit_df = generate_unit_data(unit_id)
        all_units.append(unit_df)
    
    full_df = pd.concat(all_units, ignore_index=True)
    
    # --- Split into train and test ---
    # Train units: units 1 to 80 (full run-to-failure)
    # Test units: units 81 to 100 (partial sequences - cut off before failure)
    train_unit_ids = range(1, int(n_units * 0.8) + 1)
    test_unit_ids = range(int(n_units * 0.8) + 1, n_units + 1)
    
    train_df = full_df[full_df["unit_id"].isin(train_unit_ids)].copy()
    
    # For test data: cut each unit's sequence at a random point before failure
    test_rows = []
    rul_values = []
    
    for unit_id in test_unit_ids:
        unit_data = full_df[full_df["unit_id"] == unit_id]
        max_cycle = unit_data["cycle"].max()
        
        # Cut the sequence somewhere between 50% and 90% of full life
        cut_point = int(np.random.uniform(0.5, 0.9) * max_cycle)
        test_rows.append(unit_data[unit_data["cycle"] <= cut_point])
        
        # True RUL = cycles remaining after the cut point
        rul_values.append(max_cycle - cut_point)
    
    test_df = pd.concat(test_rows, ignore_index=True)
    rul_df = pd.DataFrame({"unit_id": list(test_unit_ids), "RUL": rul_values})
    
    return train_df, test_df, rul_df


def save_datasets(train_df: pd.DataFrame,
                  test_df: pd.DataFrame,
                  rul_df: pd.DataFrame) -> None:
    """
    Saves all datasets to disk in the raw data folder.
    
    Args:
        train_df: Training data with full run-to-failure sequences
        test_df: Test data with partial sequences
        rul_df: True remaining useful life values for test units
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    # Save WITHOUT index, separated by spaces (matching real CMAPSS format)
    train_path = os.path.join(RAW_DATA_DIR, "train_FD001.txt")
    test_path  = os.path.join(RAW_DATA_DIR, "test_FD001.txt")
    rul_path   = os.path.join(RAW_DATA_DIR, "RUL_FD001.txt")
    
    train_df.to_csv(train_path, sep=" ", index=False, header=False)
    test_df.to_csv(test_path,   sep=" ", index=False, header=False)
    rul_df["RUL"].to_csv(rul_path, index=False, header=False)
    
    print(f"\n✅ Training data saved:   {train_path}")
    print(f"   Shape: {train_df.shape} "
          f"({train_df['unit_id'].nunique()} units, {len(train_df)} total cycles)")
    
    print(f"\n✅ Test data saved:       {test_path}")
    print(f"   Shape: {test_df.shape} "
          f"({test_df['unit_id'].nunique()} units, {len(test_df)} total cycles)")
    
    print(f"\n✅ RUL labels saved:      {rul_path}")
    print(f"   Contains RUL for {len(rul_df)} test units")


if __name__ == "__main__":
    print("=" * 60)
    print("  Synthetic CMAPSS Data Generator")
    print("  Oil & Gas Predictive Maintenance Project")
    print("=" * 60)
    
    train_df, test_df, rul_df = generate_full_dataset(N_UNITS)
    save_datasets(train_df, test_df, rul_df)
    
    print("\n" + "=" * 60)
    print("✅ All done! You can now run:")
    print("   python src/preprocess.py")
    print("=" * 60)
