# ============================================================
# src/health_score.py
#
# PURPOSE: Convert raw RUL predictions into intuitive 0–100
# health scores and generate per-unit equipment health reports.
#
# HEALTH SCORE FORMULA:
#   score = (predicted_RUL / max_RUL) × 100
#   Clipped to [0, 100] range
#
#   100 = Brand new, fully healthy
#     0 = At failure threshold — immediate action required
#
# HOW TO RUN: python src/health_score.py
# OUTPUT: Saves enhanced predictions to data/processed/health_scores.csv
# ============================================================

import os
import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────────
PROCESSED_DATA_DIR = "data/processed"
PREDICTIONS_FILE   = os.path.join(PROCESSED_DATA_DIR, "predictions.csv")
HEALTH_SCORES_FILE = os.path.join(PROCESSED_DATA_DIR, "health_scores.csv")

# ─── Health score thresholds ──────────────────────────────────────────────────
# These define what score range maps to which health label
HEALTH_LABELS = {
    (80, 100): "Excellent",     # Equipment running well
    (60,  80): "Good",          # Minor wear, monitor
    (40,  60): "Fair",          # Notable degradation
    (20,  40): "Poor",          # Significant degradation
    ( 0,  20): "Critical",      # Near failure
}

# Maximum RUL used as denominator for score calculation
# Should match the MAX_RUL used in preprocess.py
MAX_RUL = 125


# ==============================================================================
# CORE: Calculate Health Score from RUL
# ==============================================================================

def rul_to_health_score(rul: float, max_rul: float = MAX_RUL) -> float:
    """
    Converts Remaining Useful Life (cycles) to a 0–100 health score.
    
    Logic:
    - RUL = max_rul → score = 100 (full health)
    - RUL = 0       → score = 0   (at failure)
    - Linear interpolation in between
    
    Args:
        rul: Predicted remaining useful life in cycles
        max_rul: Maximum possible RUL (used as 100% health baseline)
    
    Returns:
        Health score between 0 and 100
    """
    score = (rul / max_rul) * 100
    return float(np.clip(score, 0, 100))


def get_health_label(score: float) -> str:
    """
    Maps a numeric health score to a human-readable label.
    
    Args:
        score: Health score between 0 and 100
    
    Returns:
        Label string like 'Excellent', 'Good', 'Fair', etc.
    """
    for (low, high), label in HEALTH_LABELS.items():
        if low <= score <= high:
            return label
    return "Critical"   # Fallback


def get_maintenance_recommendation(score: float, rul: float) -> str:
    """
    Generates a plain-English maintenance recommendation based on health.
    
    Args:
        score: Health score (0–100)
        rul: Predicted remaining useful life (cycles)
    
    Returns:
        Recommendation string for operators/maintenance team
    """
    rul_int = int(rul)
    
    if score < 20:
        return (f"⛔ IMMEDIATE ACTION REQUIRED. Equipment predicted to fail "
                f"within {rul_int} cycles. Shut down and inspect now.")
    
    elif score < 40:
        return (f"🔧 URGENT MAINTENANCE NEEDED. Schedule inspection within "
                f"{rul_int} cycles. Do not defer.")
    
    elif score < 60:
        return (f"⚠️  PLAN MAINTENANCE. Consider scheduling maintenance "
                f"in the next {rul_int} cycles during a planned shutdown.")
    
    elif score < 80:
        return (f"📊 MONITOR CLOSELY. Equipment is showing early degradation. "
                f"Increase sensor monitoring frequency. ~{rul_int} cycles remaining.")
    
    else:
        return (f"✅ NORMAL OPERATION. Equipment is healthy. "
                f"Continue routine monitoring. ~{rul_int} cycles remaining.")


# ==============================================================================
# MAIN: Generate Health Scores for All Units
# ==============================================================================

def generate_health_scores() -> pd.DataFrame:
    """
    Loads predictions, calculates health scores, and generates recommendations.
    
    Returns:
        DataFrame with health scores and recommendations for all units
    """
    
    print("\n" + "=" * 60)
    print("  HEALTH SCORE GENERATION")
    print("  Oil & Gas Predictive Maintenance")
    print("=" * 60)
    
    # ── Load predictions ─────────────────────────────────────────────────────
    if not os.path.exists(PREDICTIONS_FILE):
        raise FileNotFoundError(
            f"\n❌ Predictions not found: {PREDICTIONS_FILE}\n"
            "Please run predictions first:\n"
            "  python src/predict.py"
        )
    
    print("\n  Loading predictions...")
    df = pd.read_csv(PREDICTIONS_FILE)
    print(f"  ✅ Loaded predictions for {len(df)} units")
    
    # ── Calculate health scores ───────────────────────────────────────────────
    print("\n  Calculating health scores...")
    
    df["health_score"] = df["predicted_rul"].apply(
        lambda rul: rul_to_health_score(rul, MAX_RUL)
    )
    df["health_score"] = df["health_score"].round(1)
    
    df["health_label"] = df["health_score"].apply(get_health_label)
    
    df["recommendation"] = df.apply(
        lambda row: get_maintenance_recommendation(
            row["health_score"], row["predicted_rul"]
        ),
        axis=1
    )
    
    # ── Add urgency rank (1 = most urgent) ──────────────────────────────────
    df["urgency_rank"] = df["health_score"].rank(method="first").astype(int)
    
    # ── Summary statistics ───────────────────────────────────────────────────
    print("\n  📊 Fleet Health Summary:")
    print(f"     Total units assessed:    {len(df)}")
    print(f"     Average health score:    {df['health_score'].mean():.1f}/100")
    print(f"     Lowest health score:     {df['health_score'].min():.1f}/100 "
          f"(Unit {df.loc[df['health_score'].idxmin(), 'unit_id']})")
    print(f"     Highest health score:    {df['health_score'].max():.1f}/100 "
          f"(Unit {df.loc[df['health_score'].idxmax(), 'unit_id']})")
    
    print("\n  🏷️  Health Label Distribution:")
    label_order = ["Critical", "Poor", "Fair", "Good", "Excellent"]
    label_icons = {
        "Critical": "🔴", "Poor": "🟠",
        "Fair": "🟡", "Good": "🟢", "Excellent": "✅"
    }
    
    for label in label_order:
        count = (df["health_label"] == label).sum()
        if count > 0:
            icon = label_icons[label]
            bar  = "█" * count
            print(f"     {icon} {label:<12} {count:3d} units  {bar}")
    
    # ── Print most critical units ─────────────────────────────────────────────
    critical_units = df[df["health_score"] < 40].sort_values("health_score")
    
    if len(critical_units) > 0:
        print(f"\n  🚨 Critical/Poor Units requiring immediate attention:")
        cols_to_show = ["unit_id", "health_score", "health_label",
                        "predicted_rul", "last_cycle"]
        print(critical_units[cols_to_show].head(10).to_string(index=False))
    
    # ── Save ─────────────────────────────────────────────────────────────────
    df.to_csv(HEALTH_SCORES_FILE, index=False)
    
    print("\n" + "=" * 60)
    print("✅ HEALTH SCORES GENERATED")
    print("=" * 60)
    print(f"\n💾 Saved to: {HEALTH_SCORES_FILE}")
    print("\n🚀 Next step: streamlit run dashboard/app.py")
    
    return df


if __name__ == "__main__":
    health_df = generate_health_scores()
