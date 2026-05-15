# Oil & Gas Predictive Maintenance Dashboard

An AI-powered predictive maintenance dashboard for monitoring industrial equipment health using machine learning and sensor analytics.

## Overview

This project uses NASA CMAPSS turbofan engine degradation data and XGBoost regression to predict Remaining Useful Life (RUL) of equipment units. The dashboard provides real-time monitoring, health scoring, risk analysis, and sensor trend visualization.

## Features

- Real-time equipment health monitoring
- Predictive Remaining Useful Life (RUL) estimation
- Fleet health overview metrics
- Equipment risk classification
- Sensor trend visualization
- Interactive unit drill-down analysis
- Model performance evaluation
- Professional Streamlit dashboard UI

## Technologies Used

- Python
- Streamlit
- XGBoost
- Pandas
- NumPy
- Plotly
- Scikit-learn

## Dataset

NASA CMAPSS Turbofan Engine Degradation Simulation Dataset.

## Machine Learning

The predictive model uses XGBoost regression to estimate remaining operational cycles before equipment failure.

## Dashboard Sections

- Fleet Health Overview
- Health Score Distribution
- Equipment Health Ranking
- Predicted vs True RUL Analysis
- Unit Drill-Down Monitoring

## Installation

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Developer

Developed by Ubaidullahi Obadaki