import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# 1. Load dataset
csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("Place 'Unemployment in India.csv' inside DataScience-Task2-UnemploymentAnalysis.")

df = pd.read_csv(csv_files[0])
df.columns = [c.strip() for c in df.columns]

print("=== SHAPE (RAW) ===")
print(df.shape)
print("\n=== DATA TYPES (BEFORE CLEANING) ===")
print(df.dtypes)
print("\n=== MISSING VALUES (BEFORE CLEANING) ===")
print(df.isnull().sum())

# 2. Clean data & convert types
df = df.dropna(how="all").drop_duplicates().copy()
for c in ["Region", "Frequency", "Area"]:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip()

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

print("\n=== SHAPE (CLEANED) ===")
print(df.shape)
print("\n=== DATA TYPES (AFTER CONVERSION) ===")
print(df.dtypes)
print("\n=== DESCRIPTIVE STATISTICS ===")
print(df[[unemp_col, emp_col, lpr_col]].describe().round(2))

# 3. Region-wise & Month-wise averages
region_avg = df.groupby("Region")[unemp_col].mean().sort_values(ascending=False)
month_avg = (
    df.groupby(["Month", "Month_Name"])[unemp_col]
    .mean()
    .reset_index()
    .sort_values("Month")
)

print("\n=== REGION-WISE AVERAGE UNEMPLOYMENT RATE (%) ===")
print(region_avg.round(2))
print("\n=== MONTH-WISE AVERAGE UNEMPLOYMENT RATE (%) ===")
print(month_avg.round(2))

# 4. Bar chart: Top 10 states/regions
top10 = region_avg.head(10)
plt.figure(figsize=(10, 5.5))
sns.barplot(x=top10.values, y=top10.index, palette="viridis")
plt.title("Top 10 Regions/States by Average Unemployment Rate (%)")
plt.xlabel("Average Estimated Unemployment Rate (%)")
plt.ylabel("Region / State")
plt.tight_layout()
plt.savefig("top10_unemployment_regions.png", dpi=300, bbox_inches="tight")
plt.close("all")

# 5. Time-series line chart for major states/regions
major_regions = region_avg.head(4).index.tolist()
ts_df = (
    df[df["Region"].isin(major_regions)]
    .groupby(["Date", "Region"])[unemp_col]
    .mean()
    .reset_index()
)

plt.figure(figsize=(11, 5.5))
sns.lineplot(data=ts_df, x="Date", y=unemp_col, hue="Region", marker="o")
plt.title("Unemployment Rate Over Time — Major Regions")
plt.xlabel("Date")
plt.ylabel("Estimated Unemployment Rate (%)")
plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig("timeseries_major_regions.png", dpi=300, bbox_inches="tight")
plt.close("all")

# 6. Correlation heatmap
corr_cols = [c for c in [unemp_col, emp_col, lpr_col] if c in df.columns]
corr = df[corr_cols].corr()
plt.figure(figsize=(7.5, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Heatmap: Unemployment, Employment & Labour Participation")
plt.tight_layout()
plt.savefig("labour_metrics_heatmap.png", dpi=300, bbox_inches="tight")
plt.close("all")
print("\n=== CORRELATION MATRIX ===")
print(corr.round(2))

# 7. Pre-COVID vs. Post-March 2020 comparison
covid_split = pd.Timestamp("2020-03-01")
df["Period"] = np.where(df["Date"] < covid_split, "Pre-COVID (Before Mar 2020)", "COVID / Post-Mar 2020")

period_stats = df.groupby("Period")[unemp_col].agg(["count", "mean", "median", "max"])
print("\n=== PRE-COVID VS. POST-MAR 2020 COMPARISON ===")
print(period_stats.round(2))

plt.figure(figsize=(7.5, 5))
sns.barplot(data=df, x="Period", y=unemp_col, estimator="mean", errorbar=None, palette="Set2")
plt.title("Average Unemployment Rate: Pre-COVID vs. From March 2020")
plt.xlabel("Time Period")
plt.ylabel("Mean Estimated Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("pre_post_covid_comparison.png", dpi=300, bbox_inches="tight")
plt.close("all")

print("\nSaved charts: top10_unemployment_regions.png, timeseries_major_regions.png, labour_metrics_heatmap.png, pre_post_covid_comparison.png")