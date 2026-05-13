# ⚙️ Oil & Gas Predictive Maintenance System

A complete AI-powered predictive maintenance system that monitors equipment
health and predicts failure risk for industrial compressors and turbines —
built on the NASA CMAPSS dataset using Python and XGBoost.

---

## 🗂️ Project Structure

```
oil_gas_predictive_maintenance/
│
├── data/
│   ├── raw/                    ← Put NASA CMAPSS .txt files here
│   └── processed/              ← Auto-generated cleaned data
│
├── models/                     ← Auto-generated trained models
│
├── src/
│   ├── generate_sample_data.py ← STEP 0: Generate synthetic data (no download needed)
│   ├── download_data.py        ← Instructions for real NASA dataset
│   ├── preprocess.py           ← STEP 1: Clean and feature-engineer the data
│   ├── train.py                ← STEP 2: Train the XGBoost model
│   ├── predict.py              ← STEP 3: Predict failure risk for each unit
│   └── health_score.py         ← STEP 4: Calculate equipment health scores
│
├── dashboard/
│   └── app.py                  ← STEP 5: Launch the interactive dashboard
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (5 commands)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data (no download needed!)
```bash
python src/generate_sample_data.py
```

### 3. Preprocess the data
```bash
python src/preprocess.py
```

### 4. Train the model
```bash
python src/train.py
```

### 5. Generate predictions and health scores
```bash
python src/predict.py
python src/health_score.py
```

### 6. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

Then open **http://localhost:8501** in your browser.

---

## 📊 What Each Script Does

| Script | Input | Output | Purpose |
|--------|-------|--------|---------|
| `generate_sample_data.py` | Nothing | `data/raw/*.txt` | Creates realistic fake sensor data |
| `preprocess.py` | Raw .txt files | `data/processed/*.csv` + `models/scaler.pkl` | Cleans data, engineers features, normalizes values |
| `train.py` | Processed train CSV | `models/rul_model.pkl` + training plot | Trains XGBoost to predict RUL |
| `predict.py` | Processed test CSV + model | `data/processed/predictions.csv` | Predicts RUL and risk level per unit |
| `health_score.py` | Predictions CSV | `data/processed/health_scores.csv` | Converts RUL to 0–100 health score |
| `dashboard/app.py` | Health scores CSV | Web dashboard | Interactive fleet monitoring UI |

---

## 🔬 How the ML Works

### Problem Framing
We treat this as a **regression problem**: given the last N sensor readings
from a piece of equipment, predict how many operating cycles remain before failure.

### Dataset: NASA CMAPSS
- Simulates turbofan engine (= compressor/turbine) degradation
- Each "unit" is one piece of equipment, run until failure
- 21 sensor channels: temperature, pressure, vibration, efficiency metrics
- Includes 3 operational settings (load, altitude, speed)

### Feature Engineering
1. **Sensor selection**: Dropped 7 near-constant sensors (no signal)
2. **Rolling statistics**: For each sensor, computed 10-cycle rolling mean and std
   - Rolling mean = smoothed trend
   - Rolling std = instability/volatility signal
3. **Normalization**: MinMax scaling to [0, 1] range

### Model: XGBoost Regressor
- Gradient boosted decision trees (300 trees)
- Regularization to prevent overfitting
- Trained to minimize MAE (mean absolute error in cycles)

### Output
- `predicted_rul`: Estimated cycles remaining until failure
- `health_score`: 0–100 score (100 = perfect, 0 = at failure)
- `risk_level`: CRITICAL / HIGH / MEDIUM / LOW
- `recommendation`: Plain-English maintenance action

---

## ⚠️ Risk Thresholds

| Risk Level | Predicted RUL | Recommended Action |
|------------|--------------|-------------------|
| 🔴 CRITICAL | ≤ 20 cycles | Immediate shutdown and inspection |
| 🟠 HIGH | ≤ 50 cycles | Schedule maintenance within days |
| 🟡 MEDIUM | ≤ 80 cycles | Plan maintenance at next scheduled stop |
| 🟢 LOW | > 80 cycles | Normal monitoring, no action needed |

---

## 🔧 Using Real NASA Data

1. Visit: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
2. Download "Turbofan Engine Degradation Simulation Data Set"
3. Extract all `.txt` files into `data/raw/`
4. Run the pipeline as normal

The system is pre-configured for the **FD001** dataset subset.

---

## 📦 Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | 2.2.2 | Data manipulation |
| numpy | 1.26.4 | Numerical computing |
| scikit-learn | 1.4.2 | Preprocessing, metrics |
| xgboost | 2.0.3 | Machine learning model |
| streamlit | 1.35.0 | Dashboard UI |
| plotly | 5.22.0 | Interactive charts |
| joblib | 1.4.2 | Model serialization |
| matplotlib | 3.8.4 | Training plots |
| seaborn | 0.13.2 | Statistical visualization |

---

## 📖 Glossary

- **RUL** (Remaining Useful Life): Cycles remaining until failure
- **Cycle**: One complete operating run (e.g., one flight, one pump cycle)
- **Sensor degradation**: Gradual drift in sensor readings as equipment wears
- **Feature engineering**: Creating better input variables from raw data
- **MinMax normalization**: Scaling values to [0, 1] range
- **XGBoost**: Gradient boosted decision trees — excellent for tabular data
- **MAE**: Mean Absolute Error — average prediction error in cycles
- **R²**: How much variance the model explains (1.0 = perfect)
