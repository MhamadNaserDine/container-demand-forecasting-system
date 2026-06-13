import pandas as pd
import joblib

# File paths
DATA_PATH = "data/processed/container_throughput_cleaned.csv"
MODEL_PATH = "models/best_container_demand_model.pkl"

# Load cleaned data
df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

# Load trained model
model = joblib.load(MODEL_PATH)

# Feature columns used during training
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
    Create one future row using the latest available historical data.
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


def forecast_future_months(data, months=6):
    """
    Forecast container demand for future months.
    """

    forecast_results = []
    temp_data = data.copy()

    for _ in range(months):
        future_row = create_features_for_next_month(temp_data)

        X_future = future_row[feature_columns]

        predicted_demand = model.predict(X_future)[0]

        forecast_results.append({
            "date": future_row["date"].iloc[0],
            "predicted_container_demand": predicted_demand
        })

        new_actual_like_row = {
            "date": future_row["date"].iloc[0],
            "container_demand": predicted_demand
        }

        temp_data = pd.concat(
            [temp_data, pd.DataFrame([new_actual_like_row])],
            ignore_index=True
        )

    return pd.DataFrame(forecast_results)


# Forecast next 6 months
forecast_df = forecast_future_months(df, months=6)

print("Future Container Demand Forecast:")
print(forecast_df)

# Save forecast results
forecast_df.to_csv("data/processed/future_forecast.csv", index=False)

print("\nForecast saved to: data/processed/future_forecast.csv")