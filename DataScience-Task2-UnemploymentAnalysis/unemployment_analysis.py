import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8-whitegrid")

# Always work inside the folder where this script lives
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# Load the CSV file from this folder
csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("Put 'Unemployment in India.csv' inside this folder first.")

df = pd.read_csv(csv_files[0])
df.columns = [c.strip() for c in df.columns]

print("Loaded file:", csv_files[0])
print("Initial shape:", df.shape)
print("\nData types before cleaning:")
print(df.dtypes)
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Clean blank rows, duplicates, extra spaces, and date/number types
df = df.dropna(how="all").drop_duplicates().copy()

for col in ["Region", "Frequency", "Area"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")

unemp_col = "Estimated Unemployment Rate (%)"
emp_col = "Estimated Employed"
lpr_col = "Estimated Labour Participation Rate (%)"

for col in [unemp_col, emp_col, lpr_col]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Date", unemp_col]).sort_values("Date").copy()
df["Month"] = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.strftime("%b")

print("\nShape after cleaning:", df.shape)
print("\nData types after cleaning:")
print(df.dtypes)
print("\nSummary statistics:")
print(df[[unemp_col, emp_col, lpr_col]].describe().round(2))

# Average unemployment by state/region and by month
by_region = df.groupby("Region")[unemp_col].mean().sort_values(ascending=False)
by_month = (
    df.groupby(["Month", "Month_Name"])[unemp_col]
    .mean()
    .reset_index()
    .sort_values("Month")
)

print("\nAverage unemployment rate by region (%):")
print(by_region.round(2))
print("\nAverage unemployment rate by month (%):")
print(by_month[["Month_Name", unemp_col]].round(2))

# 1. Top 10 regions bar chart
top10 = by_region.head(10)
plt.figure(figsize=(10, 5))
top10.sort_values().plot(kind="barh", color="#2b6cb0")
plt.title("Top 10 Regions by Average Unemployment Rate (%)")
plt.xlabel("Average Unemployment Rate (%)")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("top10_unemployment_regions.png", dpi=200)
plt.close()

# 2. Time-series trend for top 4 regions
top_regions = by_region.head(4).index.tolist()
ts_data = (
    df[df["Region"].isin(top_regions)]
    .groupby(["Date", "Region"])[unemp_col]
    .mean()
    .reset_index()
)

plt.figure(figsize=(11, 5))
sns.lineplot(data=ts_data, x="Date", y=unemp_col, hue="Region", marker="o")
plt.title("Unemployment Rate Over Time (Top 4 Regions)")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig("timeseries_major_regions.png", dpi=200)
plt.close()

# 3. Correlation heatmap across labour metrics
corr_cols = [c for c in [unemp_col, emp_col, lpr_col] if c in df.columns]
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Between Labour Metrics")
plt.tight_layout()
plt.savefig("labour_metrics_heatmap.png", dpi=200)
plt.close()

print("\nCorrelation matrix:")
print(corr_matrix.round(2))

# 4. Pre-COVID (before March 2020) vs. from March 2020 onward
split_date = pd.Timestamp("2020-03-01")
df["Period"] = np.where(df["Date"] < split_date, "Before Mar 2020", "From Mar 2020")

period_summary = df.groupby("Period")[unemp_col].agg(["count", "mean", "median", "max"])
print("\nBefore Mar 2020 vs. From Mar 2020:")
print(period_summary.round(2))

plt.figure(figsize=(7.5, 5))
sns.barplot(data=df, x="Period", y=unemp_col, estimator="mean", errorbar=None)
plt.title("Average Unemployment Rate: Before vs. From March 2020")
plt.xlabel("Period")
plt.ylabel("Mean Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("pre_post_covid_comparison.png", dpi=200)
plt.close()

