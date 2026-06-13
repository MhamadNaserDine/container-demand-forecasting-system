import pandas as pd
import matplotlib.pyplot as plt

# File path
DATA_PATH = "data/processed/container_throughput_cleaned.csv"

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

print("Dataset loaded successfully!")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nBasic statistics:")
print(df["container_demand"].describe())

print("\nDate range:")
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

print("\nHighest demand month:")
print(df.loc[df["container_demand"].idxmax()])

print("\nLowest demand month:")
print(df.loc[df["container_demand"].idxmin()])

# Create year and month columns for analysis
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Yearly average demand
yearly_avg = df.groupby("year")["container_demand"].mean()

print("\nYearly average demand:")
print(yearly_avg.tail())

# Plot historical container demand
plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["container_demand"])
plt.title("Monthly Container Demand Over Time")
plt.xlabel("Date")
plt.ylabel("Container Demand")
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot yearly average demand
plt.figure(figsize=(12, 6))
plt.plot(yearly_avg.index, yearly_avg.values, marker="o")
plt.title("Yearly Average Container Demand")
plt.xlabel("Year")
plt.ylabel("Average Container Demand")
plt.grid(True)
plt.tight_layout()
plt.show()

# Monthly seasonality
monthly_avg = df.groupby("month")["container_demand"].mean()

plt.figure(figsize=(10, 5))
plt.bar(monthly_avg.index, monthly_avg.values)
plt.title("Average Container Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Container Demand")
plt.xticks(range(1, 13))
plt.grid(axis="y")
plt.tight_layout()
plt.show()