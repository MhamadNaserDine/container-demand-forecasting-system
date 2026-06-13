import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


# File paths
DATA_PATH = "data/processed/container_throughput_features.csv"
MODEL_PATH = "models/best_container_demand_model.pkl"


def mean_absolute_percentage_error(y_true, y_pred):
    """
    Calculate MAPE manually.
    MAPE tells us the average percentage error.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


# Load dataset
df = pd.read_csv(DATA_PATH)

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

print("Feature dataset loaded successfully!")
print(df.head())

# Features used for training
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

# Target column
target_column = "container_demand"

# Time-based split
# We do NOT use random split because this is time series data.
train_size = int(len(df) * 0.8)

train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_test = test_df[feature_columns]
y_test = test_df[target_column]

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)

print("\nTrain date range:")
print(train_df["date"].min(), "to", train_df["date"].max())

print("\nTest date range:")
print(test_df["date"].min(), "to", test_df["date"].max())

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
        objective="reg:squarederror"
    )
}

results = []

best_model = None
best_model_name = None
best_rmse = float("inf")

# Train and evaluate each model
for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mape = mean_absolute_percentage_error(y_test, predictions)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

    print(f"{model_name} Results:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_model_name = model_name

# Show comparison table
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="RMSE")

print("\nModel Comparison:")
print(results_df)

results_df.to_csv("data/processed/model_comparison_results.csv", index=False)
print("\nModel comparison results saved to: data/processed/model_comparison_results.csv")

print(f"\nBest Model: {best_model_name}")
print(f"Best RMSE: {best_rmse:.2f}")

# Save best model
joblib.dump(best_model, MODEL_PATH)

print(f"\nBest model saved to: {MODEL_PATH}")