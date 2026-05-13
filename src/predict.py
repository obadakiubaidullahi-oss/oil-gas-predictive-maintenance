# ============================================================
# src/predict.py
#
# PURPOSE: Use the trained model to predict Remaining Useful Life (RUL)
# and classify failure risk level for each equipment unit in the test set.
#
# RISK LEVELS:
#   🔴 CRITICAL  — RUL ≤ 20 cycles  → Immediate inspection needed
#   🟠 HIGH      — RUL ≤ 50 cycles  → Schedule maintenance soon
#   🟡 MEDIUM    — RUL ≤ 80 cycles  → Monitor closely
#   🟢 LOW       — RUL > 80 cycles  → Normal operation
#
# HOW TO RUN: python src/predict.py
# OUTPUT: Saves predictions to data/processed/predictions.csv
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib

# ─── Paths ────────────────────────────────────────────────────────────────────
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR         = "models"

TEST_FILE    = os.path.join(PROCESSED_DATA_DIR, "test_processed.csv")
RUL_FILE     = os.path.join(PROCESSED_DATA_DIR, "rul_test.csv")
MODEL_FILE   = os.path.join(MODELS_DIR, "rul_model.pkl")
OUTPUT_FILE  = os.path.join(PROCESSED_DATA_DIR, "predictions.csv")

# ─── Risk thresholds (in cycles) ──────────────────────────────────────────────
RISK_THRESHOLDS = {
    "CRITICAL": 20,    # Must act NOW
    "HIGH":     50,    # Act within days
    "MEDIUM":   80,    # Watch carefully
    # Anything above 80 = LOW risk
}


# ==============================================================================
# HELPER: Assign Risk Level based on Predicted RUL
# ==============================================================================

def classify_risk(rul_value: float) -> str:
    """
    Maps a predicted RUL number to a human-readable risk category.
    
    Args:
        rul_value: Predicted Remaining Useful Life (cycles)
    
    Returns:
        Risk level string: 'CRITICAL', 'HIGH', 'MEDIUM', or 'LOW'
    """
    if rul_value <= RISK_THRESHOLDS["CRITICAL"]:
        return "CRITICAL"
    elif rul_value <= RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif rul_value <= RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    else:
        return "LOW"


# ==============================================================================
# HELPER: Get the Last Cycle of Each Unit (Most Recent Reading)
# ==============================================================================

def get_last_cycle_per_unit(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each equipment unit, extracts only its MOST RECENT sensor reading.
    
    In a real deployment, this would be the latest IoT/SCADA reading.
    For evaluation, we use the last row of each unit's test sequence.
    
    Args:
        df: Full test DataFrame (multiple rows per unit)
    
    Returns:
        DataFrame with ONE row per unit (the most recent reading)
    """
    latest = (
        df.sort_values("cycle")
          .groupby("unit_id")
          .last()
          .reset_index()
    )
    
    print(f"  ✅ Extracted last readings for {len(latest)} equipment units")
    return latest


# ==============================================================================
# MAIN: Generate Predictions
# ==============================================================================

def run_predictions() -> pd.DataFrame:
    """
    Runs the prediction pipeline:
    1. Load model and test data
    2. Extract most recent reading per unit
    3. Predict RUL for each unit
    4. Classify risk level
    5. Compare to ground truth (if available)
    6. Save results
    
    Returns:
        DataFrame with predictions for all units
    """
    
    print("\n" + "=" * 60)
    print("  PREDICTION PIPELINE")
    print("  Oil & Gas Predictive Maintenance")
    print("=" * 60)
    
    # ── Load model ───────────────────────────────────────────────────────────
    print("\n[Step 1/4] Loading trained model...")
    
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"\n❌ Model not found: {MODEL_FILE}\n"
            "Please train the model first:\n"
            "  python src/train.py"
        )
    
    payload       = joblib.load(MODEL_FILE)
    model         = payload["model"]
    feature_names = payload["feature_names"]
    
    print(f"  ✅ Model loaded (trained with {len(feature_names)} features)")
    print(f"     Training MAE: {payload['metrics']['MAE']:.2f} cycles")
    
    # ── Load test data ───────────────────────────────────────────────────────
    print("\n[Step 2/4] Loading test data...")
    test_df = pd.read_csv(TEST_FILE)
    print(f"  ✅ Test data: {len(test_df)} rows, "
          f"{test_df['unit_id'].nunique()} units")
    
    # ── Get latest reading per unit ──────────────────────────────────────────
    print("\n[Step 3/4] Extracting most recent reading per unit...")
    latest_df = get_last_cycle_per_unit(test_df)
    
    # ── Predict RUL ──────────────────────────────────────────────────────────
    print("\n[Step 4/4] Predicting RUL and classifying risk...")
    
    # Only pass in the exact features the model was trained on
    available_features = [f for f in feature_names if f in latest_df.columns]
    X_pred = latest_df[available_features].values
    
    predicted_rul = model.predict(X_pred)
    
    # Clip predictions: RUL cannot be negative
    predicted_rul = np.clip(predicted_rul, 0, None)
    
    # Build results DataFrame
    results_df = pd.DataFrame({
        "unit_id":       latest_df["unit_id"].values,
        "last_cycle":    latest_df["cycle"].values,
        "predicted_rul": np.round(predicted_rul, 1),
        "risk_level":    [classify_risk(r) for r in predicted_rul],
    })
    
    # ── Compare to ground truth ──────────────────────────────────────────────
    if os.path.exists(RUL_FILE):
        rul_df = pd.read_csv(RUL_FILE)
        
        if "RUL" in rul_df.columns:
            # Match true RUL values to each test unit (by row order)
            if len(rul_df) == len(results_df):
                results_df["true_rul"] = rul_df["RUL"].values
                results_df["error"]    = (
                    results_df["predicted_rul"] - results_df["true_rul"]
                ).round(1)
                results_df["abs_error"] = results_df["error"].abs()
                
                mae = results_df["abs_error"].mean()
                print(f"\n  📊 Prediction vs Ground Truth:")
                print(f"     Mean Absolute Error: {mae:.2f} cycles")
                print(f"     Max Error: {results_df['abs_error'].max():.2f} cycles")
    
    # ── Print risk summary ───────────────────────────────────────────────────
    print("\n  🚦 Risk Level Distribution:")
    risk_counts = results_df["risk_level"].value_counts()
    
    risk_icons = {
        "CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"
    }
    
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = risk_counts.get(level, 0)
        icon  = risk_icons[level]
        bar   = "█" * count
        print(f"     {icon} {level:<10} {count:3d} units  {bar}")
    
    # ── Save results ─────────────────────────────────────────────────────────
    results_df.to_csv(OUTPUT_FILE, index=False)
    
    print("\n" + "=" * 60)
    print("✅ PREDICTIONS COMPLETE")
    print("=" * 60)
    print(f"\n💾 Results saved to: {OUTPUT_FILE}")
    print(f"\n   {len(results_df)} equipment units assessed")
    
    print("\n🚀 Next step: python src/health_score.py")
    
    return results_df


if __name__ == "__main__":
    results = run_predictions()
    print(f"\n📋 Sample predictions (first 10 units):")
    print(results.head(10).to_string(index=False))
