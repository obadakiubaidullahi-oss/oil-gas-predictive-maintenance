# ============================================================
# dashboard/app.py
#
# PURPOSE: Interactive Streamlit dashboard for monitoring
# equipment health and failure risk across the fleet.
#
# HOW TO RUN: streamlit run dashboard/app.py
# THEN OPEN:  http://localhost:8501 in your browser
#
# FEATURES:
#   - Fleet overview with KPI cards
#   - Equipment health score visualization
#   - Failure risk distribution chart
#   - Per-unit drill-down with maintenance recommendation
#   - Raw sensor trend viewer
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio

pio.templates.default = "plotly_white"
import plotly.graph_objects as go
import streamlit as st
st.set_page_config(
    page_title="Oil & Gas Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #e6e6e6;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}

[data-testid="metric-container"] label {
    font-size: 16px;
    font-weight: 600;
}

[data-testid="metric-container"] div {
    color: #111;
}
            div[data-testid="stPlotlyChart"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
    border: 1px solid #e6e6e6;
}
</style>
""", unsafe_allow_html=True)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─── Ensure imports work whether run from project root or dashboard/ ──────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ─── Paths ────────────────────────────────────────────────────────────────────
PROCESSED_DATA_DIR = "data/processed"
HEALTH_SCORES_FILE = os.path.join(PROCESSED_DATA_DIR, "health_scores.csv")
TEST_DATA_FILE     = os.path.join(PROCESSED_DATA_DIR, "test_processed.csv")
TRAIN_DATA_FILE    = os.path.join(PROCESSED_DATA_DIR, "train_processed.csv")

# ─── Color theme ──────────────────────────────────────────────────────────────
RISK_COLORS = {
    "CRITICAL": "#FF4136",
    "HIGH":     "#FF851B",
    "MEDIUM":   "#FFDC00",
    "LOW":      "#2ECC40",
}
HEALTH_COLORS = {
    "Critical":  "#FF4136",
    "Poor":      "#FF851B",
    "Fair":      "#FFDC00",
    "Good":      "#2ECC40",
    "Excellent": "#0074D9",
}


# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="Oil & Gas Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# HELPER: Load Data with Caching
# ==============================================================================

@st.cache_data
def load_health_data() -> pd.DataFrame | None:
    """
    Loads health score data.
    st.cache_data caches the result so the file isn't re-read on every interaction.
    """
    if not os.path.exists(HEALTH_SCORES_FILE):
        return None
    return pd.read_csv(HEALTH_SCORES_FILE)


@st.cache_data
def load_test_data() -> pd.DataFrame | None:
    """Loads the processed test data for sensor trend charts."""
    if not os.path.exists(TEST_DATA_FILE):
        return None
    return pd.read_csv(TEST_DATA_FILE)


@st.cache_data
def load_train_data() -> pd.DataFrame | None:
    """Loads the training data (has RUL labels for analysis)."""
    if not os.path.exists(TRAIN_DATA_FILE):
        return None
    return pd.read_csv(TRAIN_DATA_FILE)


# ==============================================================================
# HELPER: Metric Card HTML
# ==============================================================================

def metric_card(title: str, value: str, subtitle: str, color: str) -> str:
    """
    Returns HTML for a styled KPI card.
    Streamlit allows custom HTML via st.markdown(html, unsafe_allow_html=True).
    """
    return f"""
    <div style="
        background: linear-gradient(135deg, {color}22, {color}11);
        border-left: 4px solid {color};
        border-radius: 8px;
        padding: 16px 20px;
        margin: 4px 0;
    ">
        <div style="font-size: 0.8em; color: #888; margin-bottom: 4px;">{title}</div>
        <div style="font-size: 2em; font-weight: bold; color: {color};">{value}</div>
        <div style="font-size: 0.75em; color: #aaa; margin-top: 2px;">{subtitle}</div>
    </div>
    """


# ==============================================================================
# SECTION: Sidebar
# ==============================================================================

def render_sidebar(df: pd.DataFrame) -> tuple[str, list[str]]:
    """
    Renders the sidebar with filters.
    
    Returns:
        (selected_risk_filter, selected_units)
    """
    st.sidebar.markdown("## ⚙️ Dashboard Filters")
    st.sidebar.markdown("---")
    
    # Risk level filter
    risk_filter = st.sidebar.selectbox(
        "Filter by Risk Level",
        options=["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"],
        index=0,
    )
    
    # Unit multi-select (shown after risk filter is applied)
    filtered_df = df if risk_filter == "All" else df[df["risk_level"] == risk_filter]
    
    unit_options = sorted(filtered_df["unit_id"].unique().tolist())
    selected_units = st.sidebar.multiselect(
        "Select Specific Units",
        options=unit_options,
        default=unit_options[:5] if len(unit_options) > 5 else unit_options,
        help="Select equipment units to inspect in the drill-down section"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**About this dashboard**\n\n"
        "Predicts equipment failure risk using sensor data "
        "and XGBoost regression on the NASA CMAPSS dataset.\n\n"
        "🔴 CRITICAL: ≤ 20 cycles\n"
        "🟠 HIGH: ≤ 50 cycles\n"
        "🟡 MEDIUM: ≤ 80 cycles\n"
        "🟢 LOW: > 80 cycles"
    )
    
    return risk_filter, selected_units


# ==============================================================================
# SECTION: Fleet Overview KPI Cards
# ==============================================================================

def render_fleet_overview(df: pd.DataFrame) -> None:
    """Renders the top-row KPI summary cards."""
    
    st.header("🏭 Fleet Health Overview")
    
    total          = len(df)
    critical_count = (df["risk_level"] == "CRITICAL").sum()
    high_count     = (df["risk_level"] == "HIGH").sum()
    avg_health     = df["health_score"].mean()
    avg_rul        = df["predicted_rul"].mean()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown(
            metric_card("Total Units", str(total), "in fleet", "#4FC3F7"),
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            metric_card("🔴 Critical", str(critical_count),
                        "immediate action", "#FF4136"),
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            metric_card("🟠 High Risk", str(high_count),
                        "schedule soon", "#FF851B"),
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            metric_card("Avg Health", f"{avg_health:.1f}",
                        "fleet average", "#2ECC40"),
            unsafe_allow_html=True
        )
    with col5:
        st.markdown(
            metric_card("Avg RUL", f"{avg_rul:.0f} cycles",
                        "remaining life", "#9B59B6"),
            unsafe_allow_html=True
        )


# ==============================================================================
# SECTION: Health Score Distribution
# ==============================================================================

def render_health_distribution(df: pd.DataFrame) -> None:
    """Renders health score charts."""
    
    st.subheader("📊 Health Score Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram of health scores
        fig = px.histogram(
            df,
            x="health_score",
            color="health_label",
            title="Fleet Health Score Histogram",
            nbins=20,
            color_discrete_map=HEALTH_COLORS,
            labels={"health_score": "Health Score (0–100)",
                    "count": "Number of Units"},
            category_orders={"health_label": [
                "Critical", "Poor", "Fair", "Good", "Excellent"
            ]}
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ccc"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Donut chart of risk level proportions
        risk_counts = df["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["risk_level", "count"]
        
        fig2 = px.pie(
            risk_counts,
            names="risk_level",
            values="count",
            title="Risk Level Breakdown",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            hole=0.4,    # Makes it a donut chart
        )
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ccc"
        )
        st.plotly_chart(fig2, use_container_width=True)


# ==============================================================================
# SECTION: Equipment Health Ranking Table
# ==============================================================================

def render_equipment_table(df: pd.DataFrame, risk_filter: str) -> None:
    """Renders the sortable equipment table."""
    
    st.subheader("📋 Equipment Health Ranking")
    
    # Apply filter
    display_df = df if risk_filter == "All" else df[df["risk_level"] == risk_filter]
    display_df = display_df.sort_values("health_score")
    
    # Select and rename columns for display
    cols = ["unit_id", "health_score", "health_label",
            "predicted_rul", "risk_level", "last_cycle"]
    
    if "true_rul" in display_df.columns:
        cols.insert(4, "true_rul")
    
    display_df = display_df[cols].copy()
    display_df.columns = (
        ["Unit ID", "Health Score", "Health Status",
         "Predicted RUL", "True RUL", "Risk Level", "Last Cycle"]
        if "true_rul" in df.columns
        else ["Unit ID", "Health Score", "Health Status",
              "Predicted RUL", "Risk Level", "Last Cycle"]
    )
    
    # Color the rows based on health score
    def color_health(val):
        if isinstance(val, (int, float)):
            if val < 20:   return "color: #FF4136"
            elif val < 40: return "color: #FF851B"
            elif val < 60: return "color: #FFDC00"
            elif val < 80: return "color: #2ECC40"
        return ""
    
    styled = (
        display_df.style
        .map(color_health, subset=["Health Score"])
        .format({"Health Score": "{:.1f}", "Predicted RUL": "{:.0f}"})
    )
    
    st.dataframe(styled, use_container_width=True, height=350)
    st.caption(f"Showing {len(display_df)} of {len(df)} units")


# ==============================================================================
# SECTION: Unit Drill-Down
# ==============================================================================

def render_unit_drilldown(df: pd.DataFrame,
                           test_df: pd.DataFrame | None,
                           selected_units: list[int]) -> None:
    """
    Shows detailed info for selected units including sensor trends.
    """
    
    st.subheader("🔍 Unit Drill-Down")
    
    if not selected_units:
        st.info("Select units in the sidebar to view detailed analysis.")
        return
    
    # Unit selector within the drill-down section
    unit_id = st.selectbox(
        "Select unit to inspect:",
        options=selected_units
    )
    
    unit_row = df[df["unit_id"] == unit_id].iloc[0]
    
    # ── Unit summary ─────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        score = unit_row["health_score"]
        color = HEALTH_COLORS.get(unit_row["health_label"], "#888")
        
        # Gauge chart for health score
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": f"Unit {unit_id} Health Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0,  20], "color": "#FF4133"},
                    {"range": [20, 40], "color": "#FF851B"},
                    {"range": [40, 60], "color": "#FFDC00"},
                    {"range": [60, 80], "color": "#2ECC40"},
                    {"range": [80, 100],"color": "#0074D9"},
                ],
            }
        ))
        fig_gauge.update_layout(height=250,
                                 paper_bgcolor="rgba(0,0,0,0)",
                                 font_color="#ccc")
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col2:
        st.markdown(f"**Unit ID:** {unit_id}")
        st.markdown(f"**Health Label:** {unit_row['health_label']}")
        st.markdown(f"**Risk Level:** {unit_row['risk_level']}")
        st.markdown(f"**Predicted RUL:** {unit_row['predicted_rul']:.0f} cycles")
        st.markdown(f"**Last Recorded Cycle:** {unit_row['last_cycle']:.0f}")
        if "true_rul" in unit_row:
            st.markdown(f"**True RUL:** {unit_row['true_rul']:.0f} cycles")
    
    with col3:
        # Maintenance recommendation box
        st.markdown("**Maintenance Recommendation:**")
        rec = unit_row.get("recommendation", "No recommendation available.")
        
        rec_color = {
            "Critical": "#FF4136", "Poor": "#FF851B",
            "Fair": "#FFDC00", "Good": "#2ECC40", "Excellent": "#0074D9"
        }.get(unit_row["health_label"], "#888")
        
        st.markdown(
            f'<div style="background: {rec_color}22; border-left: 4px solid '
            f'{rec_color}; padding: 12px; border-radius: 6px; font-size: 0.9em;">'
            f'{rec}</div>',
            unsafe_allow_html=True
        )
    
    # ── Sensor trend chart ───────────────────────────────────────────────────
    if test_df is not None:
        unit_sensor_df = test_df[test_df["unit_id"] == unit_id]
        
        if len(unit_sensor_df) > 0:
            st.markdown("**Sensor Trends Over Time:**")
            
            # Find available sensor columns
            sensor_cols = [c for c in unit_sensor_df.columns 
                           if c.startswith("sensor_") and "_rolling" not in c]
            
            selected_sensors = st.multiselect(
                "Select sensors to plot:",
                options=sensor_cols,
                default=sensor_cols[:3] if len(sensor_cols) >= 3 else sensor_cols,
                key=f"sensors_{unit_id}"
            )
            
            if selected_sensors:
                fig_trend = go.Figure()
                for sensor in selected_sensors:
                    fig_trend.add_trace(go.Scatter(
                        x=unit_sensor_df["cycle"],
                        y=unit_sensor_df[sensor],
                        mode="lines",
                        name=sensor,
                        line={"width": 1.5}
                    ))
                
                fig_trend.update_layout(
                    title=f"Sensor Readings — Unit {unit_id}",
                    xaxis_title="Operating Cycle",
                    yaxis_title="Normalized Sensor Value",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#ccc",
                    legend={"orientation": "h", "y": -0.2},
                    height=350,
                )
                st.plotly_chart(fig_trend, use_container_width=True)


# ==============================================================================
# SECTION: RUL Scatter (Predicted vs True)
# ==============================================================================

def render_rul_comparison(df: pd.DataFrame) -> None:
    """If ground truth RUL is available, show predicted vs actual scatter."""
    
    if "true_rul" not in df.columns:
        return
    
    st.subheader("🎯 Predicted vs True RUL")
    
    fig = px.scatter(
        df,
        x="true_rul",
        y="predicted_rul",
        color="health_label",
        color_discrete_map=HEALTH_COLORS,
        title="Model Accuracy: Predicted vs Actual Remaining Useful Life",
        labels={"true_rul": "True RUL (cycles)",
                "predicted_rul": "Predicted RUL (cycles)"},
        hover_data=["unit_id", "health_score"],
        opacity=0.75,
    )
    
    # Add perfect prediction line
    max_val = max(df["true_rul"].max(), df["predicted_rul"].max())
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode="lines",
        line={"dash": "dash", "color": "gray", "width": 1},
        name="Perfect prediction",
        showlegend=True
    ))
    
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#ccc",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)
    # Model evaluation metrics
    mae = mean_absolute_error(df["true_rul"], df["predicted_rul"])
    rmse = mean_squared_error(df["true_rul"], df["predicted_rul"]) ** 0.5
    r2 = r2_score(df["true_rul"], df["predicted_rul"])

    st.subheader("Model Performance Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R² Score", f"{r2:.2f}")

# ==============================================================================
# MAIN APP
# ==============================================================================

def main():
    """
    Main function that assembles the full Streamlit dashboard.
    Streamlit runs this function top-to-bottom on every user interaction.
    """
    
    # ── Header ────────────────────────────────────────────────────────────────
    st.title("⚙️ Oil & Gas Predictive Maintenance")
    st.markdown(
        "**Real-time equipment health monitoring powered by XGBoost + NASA CMAPSS**  "
        "| Sensor-based failure prediction for compressors & turbines"
    )
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Load data ─────────────────────────────────────────────────────────────
    health_df = load_health_data()
    test_df   = load_test_data()
    
    if health_df is None:
        st.error(
            "⚠️ No health score data found. Please run the full pipeline first:\n\n"
            "```\n"
            "python src/generate_sample_data.py\n"
            "python src/preprocess.py\n"
            "python src/train.py\n"
            "python src/predict.py\n"
            "python src/health_score.py\n"
            "```\n\n"
            "Then refresh this page."
        )
        return
    
    # ── Sidebar ───────────────────────────────────────────────────────────────
    risk_filter, selected_units = render_sidebar(health_df)
    
    # ── Main content ──────────────────────────────────────────────────────────
    render_fleet_overview(health_df)
    
    st.markdown("<br>", unsafe_allow_html=True)
    render_health_distribution(health_df)
    
    st.markdown("<br>", unsafe_allow_html=True)
    render_equipment_table(health_df, risk_filter)
    
    st.markdown("<br>", unsafe_allow_html=True)
    render_rul_comparison(health_df)
    
    st.markdown("<br>", unsafe_allow_html=True)
    render_unit_drilldown(health_df, test_df, selected_units)
    
    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
    """
    <div style="
        text-align: center;
        padding: 20px;
        margin-top: 30px;
        color: #666;
        font-size: 14px;
        border-top: 1px solid #e6e6e6;
    ">
        <b>Oil & Gas Predictive Maintenance Dashboard</b><br>
        Developed by Ubaidullahi Obadaki<br>
        Powered by Python • XGBoost • Streamlit • NASA CMAPSS
    </div>
    """,
    unsafe_allow_html=True
)


if __name__ == "__main__":
    main()
