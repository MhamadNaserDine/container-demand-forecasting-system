import pandas as pd

# File paths
RAW_DATA_PATH = "data/raw/container_throughput_monthly.csv"
PROCESSED_DATA_PATH = "data/processed/container_throughput_cleaned.csv"

# Load raw dataset
df = pd.read_csv(RAW_DATA_PATH)

print("Raw dataset loaded successfully!")
print(df.head())

# Convert month column from text to datetime
df["month"] = pd.to_datetime(df["month"])

# Rename columns for clearer project meaning
df = df.rename(columns={
    "month": "date",
    "container_throughput": "container_demand"
})

# Sort data by date
df = df.sort_values("date")

# Reset index after sorting
df = df.reset_index(drop=True)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove duplicate rows if they exist
df = df.drop_duplicates()

# Check final dataset information
print("\nCleaned dataset preview:")
print(df.head())

print("\nCleaned dataset shape:")
print(df.shape)

print("\nCleaned dataset info:")
print(df.info())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(PROCESSED_DATA_PATH, index=False)

print(f"\nCleaned dataset saved to: {PROCESSED_DATA_PATH}")