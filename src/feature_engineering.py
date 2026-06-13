import pandas as pd

# File paths
INPUT_PATH = "data/processed/container_throughput_cleaned.csv"
OUTPUT_PATH = "data/processed/container_throughput_features.csv"

# Load cleaned dataset
df = pd.read_csv(INPUT_PATH)

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Sort by date
df = df.sort_values("date").reset_index(drop=True)

# Create date-based features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter

# Create lag features
df["lag_1"] = df["container_demand"].shift(1)
df["lag_2"] = df["container_demand"].shift(2)
df["lag_3"] = df["container_demand"].shift(3)
df["lag_12"] = df["container_demand"].shift(12)

# Create rolling average features
df["rolling_mean_3"] = df["container_demand"].shift(1).rolling(window=3).mean()
df["rolling_mean_6"] = df["container_demand"].shift(1).rolling(window=6).mean()
df["rolling_mean_12"] = df["container_demand"].shift(1).rolling(window=12).mean()

print("Dataset with features before removing missing values:")
print(df.head(15))

print("\nMissing values before dropna:")
print(df.isnull().sum())

# Remove rows with missing values caused by lag and rolling features
df = df.dropna()

# Reset index
df = df.reset_index(drop=True)

print("\nDataset with features after removing missing values:")
print(df.head())

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal columns:")
print(df.columns)

# Save feature dataset
df.to_csv(OUTPUT_PATH, index=False)

print(f"\nFeature-engineered dataset saved to: {OUTPUT_PATH}")