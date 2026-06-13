import pandas as pd
import joblib
from fastapi import FastAPI, Query


# ==============================
# File Paths
# ==============================

CLEANED_DATA_PATH = "data/processed/container_throughput_cleaned.csv"
MODEL_PATH = "models/best_container_demand_model.pkl"


# ==============================
# Load Data and Model
# ==============================

historical_df = pd.read_csv(CLEANED_DATA_PATH)
historical_df["date"] = pd.to_datetime(historical_df["date"])

model = joblib.load(MODEL_PATH)


# ==============================
# FastAPI App
# ==============================

app = FastAPI(
    title="Container Demand Forecasting API",
    description="API for forecasting future container demand using a trained machine learning model.",
    version="1.0.0"
)


# ==============================
# Feature Columns
# ==============================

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


# ==============================
# Helper Functions
# ==============================

def create_features_for_next_month(data):
    """
    Create one future row using the latest available demand values.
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
    Forecast future container demand for a selected number of months.
    """

    forecast_results = []
    temp_data = data.copy()

    for _ in range(months):
        future_row = create_features_for_next_month(temp_data)

        x_future = future_row[feature_columns]
        predicted_demand = model.predict(x_future)[0]

        forecast_results.append({
            "date": future_row["date"].iloc[0].strftime("%Y-%m"),
            "predicted_container_demand": round(float(predicted_demand), 2)
        })

        new_row = {
            "date": future_row["date"].iloc[0],
            "container_demand": predicted_demand
        }

        temp_data = pd.concat(
            [temp_data, pd.DataFrame([new_row])],
            ignore_index=True
        )

    return forecast_results


# ==============================
# API Routes
# ==============================

@app.get("/")
def home():
    return {
        "message": "Container Demand Forecasting API is running successfully.",
        "available_endpoints": [
            "/health",
            "/model-info",
            "/predict?months=6"
        ]
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "historical_records": len(historical_df)
    }


@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__,
        "target": "container_demand",
        "problem_type": "time_series_forecasting_regression",
        "features": feature_columns
    }


@app.get("/predict")
def predict_container_demand(
    months: int = Query(
        default=6,
        ge=1,
        le=24,
        description="Number of future months to forecast. Choose between 1 and 24."
    )
):
    predictions = forecast_future_months(historical_df, months)

    return {
        "forecast_horizon_months": months,
        "unit": "thousand TEUs",
        "predictions": predictions
    }