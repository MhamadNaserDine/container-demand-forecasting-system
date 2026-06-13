import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Container Demand Forecasting System",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# Custom CSS
# ==============================

st.markdown(
    """
    <style>
    /* Main font size */
    html, body, [class*="css"] {
        font-size: 22px !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 95%;
    }

    /* Main title */
    h1 {
        font-size: 56px !important;
        font-weight: 900 !important;
        margin-bottom: 18px !important;
    }

    /* Headers */
    h2 {
        font-size: 42px !important;
        font-weight: 850 !important;
    }

    h3 {
        font-size: 32px !important;
        font-weight: 800 !important;
    }

    p, div, label, span {
        font-size: 22px !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] * {
        font-size: 20px !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-size: 25px !important;
        font-weight: 800 !important;
    }

    /* Metric cards same size */
    [data-testid="stMetric"] {
        background-color: rgba(245, 245, 245, 0.65);
        padding: 22px;
        border-radius: 16px;
        border: 1px solid rgba(200, 200, 200, 0.4);
        height: 155px !important;
        min-height: 155px !important;
        max-height: 155px !important;
        display: flex;
        flex-direction: column;
        justify-content: center;
        overflow: hidden;
    }

    [data-testid="stMetricLabel"] {
        font-size: 21px !important;
        font-weight: 700 !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    [data-testid="stMetricValue"] {
        font-size: 34px !important;
        font-weight: 900 !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    [data-testid="stMetricDelta"] {
        font-size: 17px !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        max-width: 100%;
    }

    [data-testid="stMetricDelta"] svg {
        width: 16px !important;
        height: 16px !important;
    }

    /* Tabs as navigation bar */
    button[data-baseweb="tab"] {
        font-size: 26px !important;
        font-weight: 850 !important;
        padding: 20px 36px !important;
        border-radius: 14px 14px 0 0 !important;
        cursor: pointer !important;
    }

    button[data-baseweb="tab"]:hover {
        cursor: pointer !important;
        background-color: rgba(230, 230, 230, 0.75) !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 5px solid #ff4b4b !important;
    }

    /* Selectbox */
    div[data-baseweb="select"] {
        font-size: 24px !important;
        cursor: pointer !important;
    }

    div[data-baseweb="select"] * {
        font-size: 24px !important;
        cursor: pointer !important;
    }

    div[data-baseweb="select"]:hover {
        cursor: pointer !important;
    }

    /* Dropdown options */
    ul[role="listbox"] li {
        font-size: 24px !important;
        cursor: pointer !important;
    }

    ul[role="listbox"] li:hover {
        cursor: pointer !important;
    }

    /* Buttons */
    button {
        font-size: 22px !important;
        cursor: pointer !important;
    }

    button:hover {
        cursor: pointer !important;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        font-size: 20px !important;
    }

    /* Big paragraph text */
    .big-info {
        font-size: 25px !important;
        line-height: 1.75;
    }

    /* Section description */
    .section-description {
        font-size: 23px !important;
        line-height: 1.7;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==============================
# File Paths
# ==============================

CLEANED_DATA_PATH = "data/processed/container_throughput_cleaned.csv"
MODEL_RESULTS_PATH = "data/processed/model_comparison_results.csv"
MODEL_PATH = "models/best_container_demand_model.pkl"


# ==============================
# Load Data and Model
# ==============================

@st.cache_data
def load_data():
    historical_df = pd.read_csv(CLEANED_DATA_PATH)
    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)

    historical_df["date"] = pd.to_datetime(historical_df["date"])

    return historical_df, model_results_df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


historical_df, model_results_df = load_data()
model = load_model()


# ==============================
# Helper Functions
# ==============================

def format_number(value):
    return f"{value:,.2f}"


def calculate_growth(current, previous):
    if previous == 0:
        return 0
    return ((current - previous) / previous) * 100


feature_columns = [
    "year",
    "month",
    "quarter",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
]


def create_features_for_next_month(data):
    """
    Create one future row using the latest available data.
    """

    last_date = data["date"].max()
    next_date = last_date + pd.DateOffset(months=1)

    new_row = {
        "date": next_date,
        "year": next_date.year,
        "month": next_date.month,
        "quarter": next_date.quarter,
        "lag_1": data["container_demand"].iloc[-1],
        "lag_2": data["container_demand"].iloc[-2],
        "lag_3": data["container_demand"].iloc[-3],
        "lag_12": data["container_demand"].iloc[-12],
        "rolling_mean_3": data["container_demand"].iloc[-3:].mean(),
        "rolling_mean_6": data["container_demand"].iloc[-6:].mean(),
        "rolling_mean_12": data["container_demand"].iloc[-12:].mean(),
    }

    return pd.DataFrame([new_row])


def forecast_future_months(data, months):
    """
    Generate dynamic forecasts for the selected number of months.
    """

    forecast_results = []
    temp_data = data.copy()

    for _ in range(months):
        future_row = create_features_for_next_month(temp_data)

        x_future = future_row[feature_columns]
        predicted_demand = model.predict(x_future)[0]

        forecast_results.append({
            "date": future_row["date"].iloc[0],
            "predicted_container_demand": predicted_demand
        })

        # Add predicted value to temporary data so the next month can use it as lag data
        new_row = {
            "date": future_row["date"].iloc[0],
            "container_demand": predicted_demand
        }

        temp_data = pd.concat(
            [temp_data, pd.DataFrame([new_row])],
            ignore_index=True
        )

    return pd.DataFrame(forecast_results)


# ==============================
# Sidebar
# ==============================

st.sidebar.title("🚢 Dashboard Info")

st.sidebar.write(
    """
    This dashboard contains two main sections:
    """
)

st.sidebar.write("**1. Charts & Data Analysis**")
st.sidebar.write("**2. Prediction System**")

st.sidebar.markdown("---")

st.sidebar.subheader("Dataset Information")
st.sidebar.write(f"Historical records: **{len(historical_df)}**")
st.sidebar.write(
    f"Date range: **{historical_df['date'].min().strftime('%Y-%m')} → "
    f"{historical_df['date'].max().strftime('%Y-%m')}**"
)

st.sidebar.markdown("---")

show_data_tables = st.sidebar.checkbox(
    "Show data tables",
    value=False
)


# ==============================
# Main Header
# ==============================

st.title("🚢 Container Demand Forecasting System")

st.markdown(
    """
    <p class="big-info">
    This system predicts future container demand using historical monthly 
    container throughput data. It supports logistics planning, capacity management, 
    container allocation, and operational decision-making.
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")


# ==============================
# Navigation Bar Using Tabs
# ==============================

tab1, tab2 = st.tabs([
    "📊 Charts & Data Analysis",
    "🔮 Prediction System"
])


# ==============================
# Section 1: Charts & Data Analysis
# ==============================

with tab1:

    st.header("📊 Section 1: Charts & Data Analysis")

    st.markdown(
        """
        <p class="section-description">
        This section analyzes historical container demand and compares the 
        machine learning models used in the forecasting system.
        </p>
        """,
        unsafe_allow_html=True
    )

    latest_actual_demand = historical_df["container_demand"].iloc[-1]
    previous_actual_demand = historical_df["container_demand"].iloc[-2]
    monthly_growth = calculate_growth(latest_actual_demand, previous_actual_demand)

    average_demand = historical_df["container_demand"].mean()
    max_demand = historical_df["container_demand"].max()
    min_demand = historical_df["container_demand"].min()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Latest Actual Demand",
            value=format_number(latest_actual_demand),
            delta=f"{monthly_growth:.2f}% MoM"
        )

    with col2:
        st.metric(
            label="Average Demand",
            value=format_number(average_demand)
        )

    with col3:
        st.metric(
            label="Maximum Demand",
            value=format_number(max_demand)
        )

    with col4:
        st.metric(
            label="Minimum Demand",
            value=format_number(min_demand)
        )

    st.markdown("---")

    # Historical Chart
    st.subheader("📈 Historical Container Demand Trend")

    fig1, ax1 = plt.subplots(figsize=(17, 7))

    ax1.plot(
        historical_df["date"],
        historical_df["container_demand"],
        linewidth=3,
        label="Historical Demand"
    )

    ax1.set_title("Monthly Container Demand Over Time", fontsize=22, fontweight="bold")
    ax1.set_xlabel("Date", fontsize=17)
    ax1.set_ylabel("Container Demand", fontsize=17)
    ax1.tick_params(axis="both", labelsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=15)

    st.pyplot(fig1)

    st.caption(
        "This chart shows how monthly container demand changed over time."
    )

    st.markdown("---")

    # Yearly Average Chart
    st.subheader("📊 Yearly Average Container Demand")

    yearly_df = historical_df.copy()
    yearly_df["year"] = yearly_df["date"].dt.year
    yearly_avg = yearly_df.groupby("year")["container_demand"].mean().reset_index()

    fig2, ax2 = plt.subplots(figsize=(17, 7))

    ax2.plot(
        yearly_avg["year"],
        yearly_avg["container_demand"],
        marker="o",
        linewidth=3,
        label="Yearly Average Demand"
    )

    ax2.set_title("Yearly Average Container Demand", fontsize=22, fontweight="bold")
    ax2.set_xlabel("Year", fontsize=17)
    ax2.set_ylabel("Average Container Demand", fontsize=17)
    ax2.tick_params(axis="both", labelsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=15)

    st.pyplot(fig2)

    st.markdown("---")

    # Monthly Seasonality Chart
    st.subheader("📅 Monthly Seasonality Pattern")

    seasonality_df = historical_df.copy()
    seasonality_df["month"] = seasonality_df["date"].dt.month
    monthly_avg = seasonality_df.groupby("month")["container_demand"].mean().reset_index()

    fig3, ax3 = plt.subplots(figsize=(15, 6))

    ax3.bar(
        monthly_avg["month"],
        monthly_avg["container_demand"]
    )

    ax3.set_title("Average Container Demand by Month", fontsize=22, fontweight="bold")
    ax3.set_xlabel("Month", fontsize=17)
    ax3.set_ylabel("Average Container Demand", fontsize=17)
    ax3.set_xticks(range(1, 13))
    ax3.tick_params(axis="both", labelsize=14)
    ax3.grid(axis="y", alpha=0.3)

    st.pyplot(fig3)

    st.markdown("---")

    # Model Performance
    st.subheader("🤖 Model Performance Comparison")

    model_results_display = model_results_df.copy()
    model_results_display["MAE"] = model_results_display["MAE"].round(2)
    model_results_display["RMSE"] = model_results_display["RMSE"].round(2)
    model_results_display["MAPE"] = model_results_display["MAPE"].round(2)

    best_model = model_results_display.sort_values(by="RMSE").iloc[0]

    st.write(
        """
        This section compares the three trained regression models using MAE, RMSE, and MAPE.
        The best model is selected based on the lowest RMSE.
        """
    )

    col5, col6 = st.columns([1.3, 1])

    with col5:
        st.write("### Evaluation Results")
        st.dataframe(
            model_results_display,
            use_container_width=True,
            hide_index=True
        )

    with col6:
        st.write("### Best Model Summary")
        st.success(
            f"""
            Best Model: **{best_model['Model']}**

            MAE: **{best_model['MAE']}**

            RMSE: **{best_model['RMSE']}**

            MAPE: **{best_model['MAPE']}%**
            """
        )

        st.write(
            """
            Linear Regression performed best because the data has a strong historical trend.
            Tree-based models such as Random Forest and XGBoost are powerful, but they may
            struggle more when forecasting future trend values.
            """
        )

    st.markdown("---")

    # Metric Comparison Charts
    st.write("### Metric Comparison Charts")

    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        fig_mae, ax_mae = plt.subplots(figsize=(7, 5))

        ax_mae.bar(
            model_results_display["Model"],
            model_results_display["MAE"]
        )

        ax_mae.set_title("MAE Comparison", fontsize=18, fontweight="bold")
        ax_mae.set_xlabel("Model", fontsize=14)
        ax_mae.set_ylabel("MAE", fontsize=14)
        ax_mae.tick_params(axis="x", labelrotation=25, labelsize=11)
        ax_mae.tick_params(axis="y", labelsize=12)
        ax_mae.grid(axis="y", alpha=0.3)

        st.pyplot(fig_mae)

    with chart_col2:
        fig_rmse, ax_rmse = plt.subplots(figsize=(7, 5))

        ax_rmse.bar(
            model_results_display["Model"],
            model_results_display["RMSE"]
        )

        ax_rmse.set_title("RMSE Comparison", fontsize=18, fontweight="bold")
        ax_rmse.set_xlabel("Model", fontsize=14)
        ax_rmse.set_ylabel("RMSE", fontsize=14)
        ax_rmse.tick_params(axis="x", labelrotation=25, labelsize=11)
        ax_rmse.tick_params(axis="y", labelsize=12)
        ax_rmse.grid(axis="y", alpha=0.3)

        st.pyplot(fig_rmse)

    with chart_col3:
        fig_mape, ax_mape = plt.subplots(figsize=(7, 5))

        ax_mape.bar(
            model_results_display["Model"],
            model_results_display["MAPE"]
        )

        ax_mape.set_title("MAPE Comparison", fontsize=18, fontweight="bold")
        ax_mape.set_xlabel("Model", fontsize=14)
        ax_mape.set_ylabel("MAPE (%)", fontsize=14)
        ax_mape.tick_params(axis="x", labelrotation=25, labelsize=11)
        ax_mape.tick_params(axis="y", labelsize=12)
        ax_mape.grid(axis="y", alpha=0.3)

        st.pyplot(fig_mape)

    st.markdown("---")

    # Model Interpretation
    st.write("### Model Interpretation")

    comparison_text = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest Regressor",
            "XGBoost Regressor"
        ],
        "Strength": [
            "Good for simple trend-based forecasting",
            "Good for nonlinear patterns and feature interactions",
            "Powerful boosting model for complex patterns"
        ],
        "Result in this project": [
            "Best model with the lowest error",
            "Higher error than Linear Regression",
            "Better than Random Forest, but worse than Linear Regression"
        ],
        "Reason": [
            "The demand data has a strong historical trend",
            "It may not extrapolate future growth well",
            "It may also struggle with future trend extrapolation"
        ]
    })

    st.dataframe(
        comparison_text,
        use_container_width=True,
        hide_index=True
    )

    if show_data_tables:
        st.markdown("---")
        st.subheader("📄 Historical Data Table")
        st.dataframe(historical_df, use_container_width=True)

        st.subheader("📄 Model Results Table")
        st.dataframe(model_results_df, use_container_width=True)


# ==============================
# Section 2: Prediction System
# ==============================

with tab2:

    st.header("🔮 Section 2: Prediction System")

    st.markdown(
        """
        <p class="section-description">
        Select the number of future months you want to forecast. 
        The system generates predictions dynamically using the saved best model.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Forecast duration selectbox
    forecast_months = st.selectbox(
        label="Select forecast duration",
        options=list(range(1, 25)),
        index=5,
        format_func=lambda x: f"{x} month" if x == 1 else f"{x} months",
        help="Choose how many future months you want the system to forecast."
    )

    forecast_df = forecast_future_months(
        historical_df,
        months=forecast_months
    )

    latest_actual_demand = historical_df["container_demand"].iloc[-1]
    next_forecast_value = forecast_df["predicted_container_demand"].iloc[0]
    last_forecast_value = forecast_df["predicted_container_demand"].iloc[-1]

    next_month_growth = calculate_growth(
        next_forecast_value,
        latest_actual_demand
    )

    total_forecast_growth = calculate_growth(
        last_forecast_value,
        next_forecast_value
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Selected Forecast Duration",
            value=f"{forecast_months} month" if forecast_months == 1 else f"{forecast_months} months"
        )

    with col2:
        st.metric(
            label="Next Month Forecast",
            value=format_number(next_forecast_value),
            delta=f"{next_month_growth:.2f}% vs latest"
        )

    with col3:
        st.metric(
            label="Last Forecast Value",
            value=format_number(last_forecast_value),
            delta=f"{total_forecast_growth:.2f}% total"
        )

    st.markdown("---")

    # Forecast Chart
    st.subheader("📈 Historical Demand + Dynamic Forecast")

    fig5, ax5 = plt.subplots(figsize=(17, 7))

    ax5.plot(
        historical_df["date"],
        historical_df["container_demand"],
        linewidth=3,
        label="Historical Demand"
    )

    ax5.plot(
        forecast_df["date"],
        forecast_df["predicted_container_demand"],
        marker="o",
        linewidth=3,
        linestyle="--",
        label="Forecast Demand"
    )

    ax5.set_title(
        f"Container Demand Forecast for Next {forecast_months} Month(s)",
        fontsize=22,
        fontweight="bold"
    )
    ax5.set_xlabel("Date", fontsize=17)
    ax5.set_ylabel("Container Demand", fontsize=17)
    ax5.tick_params(axis="both", labelsize=14)
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=15)

    st.pyplot(fig5)

    st.markdown("---")

    # Forecast Table
    st.subheader("📄 Forecast Results")

    forecast_display = forecast_df.copy()
    forecast_display["date"] = forecast_display["date"].dt.strftime("%Y-%m")
    forecast_display["predicted_container_demand"] = forecast_display[
        "predicted_container_demand"
    ].round(2)

    st.dataframe(
        forecast_display,
        use_container_width=True,
        hide_index=True
    )

    csv_forecast = forecast_display.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Forecast CSV",
        data=csv_forecast,
        file_name="container_demand_forecast.csv",
        mime="text/csv"
    )

    st.info(
        f"""
        Forecast Insight: For the selected **{forecast_months}-month** duration, 
        the model predicts demand from **{next_forecast_value:,.2f}** to 
        **{last_forecast_value:,.2f}**.
        """
    )

    if show_data_tables:
        st.markdown("---")
        st.subheader("📄 Forecast Data Table")
        st.dataframe(forecast_df, use_container_width=True)


# ==============================
# Footer
# ==============================

st.markdown("---")

st.caption(
    "Built with Python, pandas, scikit-learn, XGBoost, Streamlit, and time series feature engineering."
)