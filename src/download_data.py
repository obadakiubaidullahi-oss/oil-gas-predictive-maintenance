# ============================================================
# src/download_data.py
# 
# PURPOSE: Downloads the NASA CMAPSS dataset automatically.
# The dataset simulates jet engine degradation — we use it to
# represent compressors/turbines in oil & gas equipment.
#
# HOW TO RUN: python src/download_data.py
# ============================================================

import urllib.request
import zipfile
import os

# --- Where to save the data ---
RAW_DATA_DIR = "data/raw"

def download_cmapss():
    """
    Downloads and extracts the NASA CMAPSS dataset.
    Dataset URL is from the NASA Prognostics Center of Excellence.
    """

    url = "https://data.nasa.gov/api/views/ff5v-kuh6/rows.csv?accessType=DOWNLOAD"
    zip_filename = os.path.join(RAW_DATA_DIR, "CMAPSSData.zip")

    print("=" * 60)
    print("NASA CMAPSS Dataset Downloader")
    print("=" * 60)
    print("\nThis dataset simulates sensor readings from industrial")
    print("engines over time, recorded until the engine fails.")
    print("\nEach 'engine unit' in the dataset represents a piece")
    print("of oil & gas equipment like a compressor or turbine.\n")

    # --- Make sure the folder exists ---
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    # --- Inform the user where to get the data manually ---
    print("ACTION REQUIRED: Download the dataset manually from:")
    print("  https://www.nasa.gov/intelligent-systems-division/"
          "discovery-and-systems-health/pcoe/pcoe-data-set-repository/")
    print("\nLook for: 'Turbofan Engine Degradation Simulation Data Set'")
    print(f"Extract the ZIP file into: {RAW_DATA_DIR}/")
    print("\nYou should have these files after extraction:")
    print("  - train_FD001.txt")
    print("  - test_FD001.txt")
    print("  - RUL_FD001.txt")
    print("  - (and similar files for FD002, FD003, FD004)\n")
    print("=" * 60)
    print("\nAlternatively, you can generate SYNTHETIC sample data")
    print("by running: python src/generate_sample_data.py")
    print("This lets you test the full pipeline without the real dataset.")


if __name__ == "__main__":
    download_cmapss()
