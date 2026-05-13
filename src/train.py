# ============================================================
# src/train.py
#
# PURPOSE: Train a machine learning model to predict RUL
# (Remaining Useful Life) from sensor readings.
#
# MODEL CHOICE: XGBoost (Gradient Boosted Trees)
# - Works extremely well on tabular sensor data
# - Handles feature interactions automatically
# - Fast to train and robust to outliers
# - Industry standard for predictive maintenance
#
# HOW TO RUN: python src/train.py
# OUTPUT: Saves trained model to models/rul_model.pkl
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ─── Paths ────────────────────────────────────────────────────────────────────
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR         = "models"

TRAIN_FILE = os.path.join(PROCESSED_DATA_DIR, "train_processed.csv")
MODEL_OUT  = os.path.join(MODELS_DIR, "rul_model.pkl")
PLOT_OUT   = os.path.join(MODELS_DIR, "training_results.png")

# ─── Columns to exclude from model input ──────────────────────────────────────
# These are identifiers/labels, not input sensor features
NON_FEATURE_COLS = {"unit_id", "cycle", "RUL"}


# ==============================================================================
# HELPER: Load Training Data
# ==============================================================================

def load_training_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Loads the processed training data and separates features (X) from labels (y).
    
    Returns:
        X: 2D array of shape (n_samples, n_features)
        y: 1D array of RUL values (what we want to predict)
        feature_names: List of feature column names
    """
    print(f"  Loading training data from: {TRAIN_FILE}")
    
    df = pd.read_csv(TRAIN_FILE)
    
    # Feature columns = everything except identifiers and target
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    
    X = df[feature_cols].values   # Input features (sensor readings)
    y = df["RUL"].values           # Target variable (remaining life)
    
    print(f"  ✅ Loaded {X.shape[0]} samples with {X.shape[1]} features")
    print(f"     RUL range: {y.min():.0f} – {y.max():.0f} cycles")
    
    return X, y, feature_cols


# ==============================================================================
# HELPER: Evaluate Model Performance
# ==============================================================================

def evaluate_model(model, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    """
    Calculates multiple metrics to measure how well the model predicts RUL.
    
    Metrics explained:
    - MAE (Mean Absolute Error): Average prediction error in cycles.
                                  Lower = better. "Off by X cycles on average."
    - RMSE (Root Mean Square Error): Like MAE but penalizes large errors more.
                                      Lower = better.
    - R² Score: How much variance the model explains.
                1.0 = perfect, 0.0 = no better than guessing the mean.
    
    Args:
        model: Trained XGBoost model
        X_val: Validation features
        y_val: True RUL values
    
    Returns:
        Dictionary with all metrics
    """
    y_pred = model.predict(X_val)
    
    mae  = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2   = r2_score(y_val, y_pred)
    
    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "y_pred": y_pred}
    
    print(f"\n  📊 Validation Metrics:")
    print(f"     MAE  (avg error in cycles): {mae:.2f}")
    print(f"     RMSE (penalizes big errors): {rmse:.2f}")
    print(f"     R²   (explained variance):  {r2:.4f}  "
          f"({'excellent' if r2 > 0.85 else 'good' if r2 > 0.7 else 'fair'})")
    
    return metrics


# ==============================================================================
# HELPER: Plot Training Results
# ==============================================================================

def plot_results(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 feature_names: list[str],
                 model) -> None:
    """
    Creates and saves a 2-panel diagnostic plot:
    1. Predicted vs Actual RUL scatter plot
    2. Top 15 most important features
    
    Args:
        y_true: True RUL values
        y_pred: Model's predicted RUL values
        feature_names: List of feature names (for importance plot)
        model: Trained XGBoost model
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Model Training Results — Oil & Gas Predictive Maintenance",
                 fontsize=13, fontweight="bold")
    
    # ── Panel 1: Predicted vs Actual ────────────────────────────────────────
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    
    # Perfect prediction line (diagonal)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 
             "r--", linewidth=1.5, label="Perfect prediction")
    
    ax1.set_xlabel("Actual RUL (cycles)")
    ax1.set_ylabel("Predicted RUL (cycles)")
    ax1.set_title("Predicted vs Actual RUL")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # ── Panel 2: Feature Importance ─────────────────────────────────────────
    ax2 = axes[1]
    
    importances = model.feature_importances_
    feat_imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    
    sns.barplot(data=feat_imp_df, y="feature", x="importance",
                palette="viridis", ax=ax2)
    ax2.set_title("Top 15 Most Important Features")
    ax2.set_xlabel("Importance Score")
    ax2.set_ylabel("")
    
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=120, bbox_inches="tight")
    plt.close()
    
    print(f"\n  📈 Plot saved to: {PLOT_OUT}")


# ==============================================================================
# MAIN: Train the Model
# ==============================================================================

def train_model() -> None:
    """
    Full training pipeline:
    1. Load processed data
    2. Split into train/validation
    3. Configure and train XGBoost model
    4. Evaluate on validation set
    5. Plot results
    6. Save model to disk
    """
    
    print("\n" + "=" * 60)
    print("  MODEL TRAINING PIPELINE")
    print("  Oil & Gas Predictive Maintenance")
    print("=" * 60)
    
    # ── Check input exists ───────────────────────────────────────────────────
    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(
            f"\n❌ Processed data not found: {TRAIN_FILE}\n"
            "Please run preprocessing first:\n"
            "  python src/preprocess.py"
        )
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # ── Load data ────────────────────────────────────────────────────────────
    print("\n[Step 1/4] Loading processed training data...")
    X, y, feature_names = load_training_data()
    
    # ── Split into training and validation sets ──────────────────────────────
    # We hold out 20% of the data to evaluate the model BEFORE deployment
    # This tells us how well the model generalizes to unseen equipment
    print("\n[Step 2/4] Splitting into train/validation sets (80/20 split)...")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42   # Fixed seed = reproducible results
    )
    
    print(f"  Training samples:   {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    
    # ── Configure XGBoost Model ──────────────────────────────────────────────
    # XGBoost builds many decision trees in sequence, each one correcting
    # the errors of the previous one (gradient boosting).
    print("\n[Step 3/4] Training XGBoost model...")
    print("  This may take 30–60 seconds...\n")
    
    model = XGBRegressor(
        n_estimators=300,        # Number of trees to build (more = slower but usually better)
        max_depth=6,             # Max depth of each tree (6 = moderate complexity)
        learning_rate=0.05,      # How much each tree contributes (smaller = more robust)
        subsample=0.8,           # Use 80% of data per tree (prevents overfitting)
        colsample_bytree=0.8,    # Use 80% of features per tree (adds variety)
        min_child_weight=3,      # Minimum samples in a leaf node (smooths predictions)
        reg_alpha=0.1,           # L1 regularization (forces some weights to zero)
        reg_lambda=1.0,          # L2 regularization (shrinks large weights)
        random_state=42,
        n_jobs=-1,               # Use ALL CPU cores for faster training
        verbosity=0              # Quiet output (we print our own progress)
    )
    
    # Train with early stopping: if validation score doesn't improve for
    # 30 rounds, stop early to avoid overfitting
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    best_iteration = model.best_iteration if hasattr(model, "best_iteration") else 300
    print(f"  ✅ Training complete (used {best_iteration} trees)")
    
    # ── Evaluate ─────────────────────────────────────────────────────────────
    print("\n[Step 4/4] Evaluating model performance...")
    metrics = evaluate_model(model, X_val, y_val)
    
    # ── Save plots ───────────────────────────────────────────────────────────
    plot_results(y_val, metrics["y_pred"], feature_names, model)
    
    # ── Save model ───────────────────────────────────────────────────────────
    model_payload = {
        "model": model,
        "feature_names": feature_names,
        "metrics": {k: v for k, v in metrics.items() if k != "y_pred"},
        "max_rul": 125,   # Cap used during preprocessing
    }
    
    joblib.dump(model_payload, MODEL_OUT)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n💾 Model saved to: {MODEL_OUT}")
    print(f"\n📊 Final Performance Summary:")
    print(f"   MAE:  {metrics['MAE']:.2f} cycles  (average prediction error)")
    print(f"   RMSE: {metrics['RMSE']:.2f} cycles  (error penalizing large misses)")
    print(f"   R²:   {metrics['R2']:.4f}           (1.0 = perfect)")
    
    print("\n🚀 Next step: python src/predict.py")


if __name__ == "__main__":
    train_model()
