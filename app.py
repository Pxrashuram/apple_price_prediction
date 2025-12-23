

import streamlit as st
import pickle
import pandas as pd
import numpy as np

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="📊 Apple Forecast (2012–2019)",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Styling
# -----------------------------

st.markdown(
    """
    <style>
    .main {background-color: #f4f6fa;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("## 📈 Apple Stock Price Forecasting")
st.markdown("Forecast stock prices **within dataset range (2012–2019)**")
st.markdown("---")

# -----------------------------
# Load Dataset (Date Reference)
# -----------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/AAPL_cleaned.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    return df

data = load_data()

min_date = data.index.min().date()
max_date = data.index.max().date()

# -----------------------------
# Load SARIMA Model
# -----------------------------

@st.cache_resource
def load_model():
    with open("sarima_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# -----------------------------
# Sidebar Controls (STRICT RANGE)
# -----------------------------

st.sidebar.header("📅 Select Date Range")

start_date = st.sidebar.date_input(
    "Start Date",
    value=min_date,
    min_value=min_date,
    max_value=max_date
)

end_date = st.sidebar.date_input(
    "End Date",
    value=max_date,
    min_value=min_date,
    max_value=max_date
)

if start_date >= end_date:
    st.sidebar.error("End date must be after start date")
    st.stop()

# -----------------------------
# Forecast Section
# -----------------------------

if st.sidebar.button("🚀 Generate Forecast"):

    steps = (end_date - start_date).days

    forecast = model.forecast(steps=steps)

    forecast_dates = pd.date_range(
        start=start_date,
        periods=steps,
        freq="D"
    )

    forecast_df = pd.DataFrame({
        "Date": forecast_dates,
        "Forecasted Price": forecast.values
    })

    # -----------------------------
    # Metrics (FIXED TYPE ERROR)
    # -----------------------------

    c1, c2, c3 = st.columns(3)
    c1.metric("Start Date", start_date.strftime("%Y-%m-%d"))
    c2.metric("End Date", end_date.strftime("%Y-%m-%d"))
    c3.metric("Forecast Days", steps)

    st.markdown("---")

    # -----------------------------
    # Fixed Size Visualization
    # -----------------------------

    st.markdown("### 📉 Forecast Visualization")
    st.line_chart(
        forecast_df.set_index("Date"),
        height=420
    )

    # -----------------------------
    # Data Table
    # -----------------------------

    with st.expander("📄 View Forecast Data"):
        st.dataframe(forecast_df, use_container_width=True)

# -----------------------------
# Footer
# -----------------------------

st.markdown("---")
st.caption("Apple Forecast App | Dataset: 2012–2019")