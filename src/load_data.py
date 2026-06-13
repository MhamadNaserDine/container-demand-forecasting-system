import pandas as pd

# File path
DATA_PATH = "data/raw/container_throughput_monthly.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Show basic information
print("Dataset loaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())