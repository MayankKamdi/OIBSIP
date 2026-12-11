import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.style.use("seaborn-v0_8-whitegrid")

# Always work inside the folder where this script lives
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# 1. Load dataset from this folder
csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("Put 'Advertising.csv' inside DataScience-Task5-SalesPrediction first.")

df = pd.read_csv(csv_files[0])
df.columns = [c.strip() for c in df.columns]

print("Loaded file:", csv_files[0])
print("Initial shape:", df.shape)

# Drop index column if present
for idx_col in ["Unnamed: 0", "Index", "index"]:
    if idx_col in df.columns:
        df = df.drop(columns=[idx_col])

# Normalize column names if needed
rename_map = {}
for col in df.columns:
    low = col.lower()
    if low == "tv":
        rename_map[col] = "TV"
    elif low == "radio":
        rename_map[col] = "Radio"
    elif low == "newspaper":
        rename_map[col] = "Newspaper"
    elif low == "sales":
        rename_map[col] = "Sales"

df = df.rename(columns=rename_map)

# 2. Clean missing values and duplicates
print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna().drop_duplicates().copy()
for col in ["TV", "Radio", "Newspaper", "Sales"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna().copy()

print("\nShape after cleaning:", df.shape)
print("\nSummary statistics:")
print(df.describe().round(2))

# 3. Feature engineering: total ad spend
ad_channels = [c for c in ["TV", "Radio", "Newspaper"] if c in df.columns]
df["Total_Spend"] = df[ad_channels].sum(axis=1)

# 4. Exploratory Visualizations
feature_cols = ad_channels
target_col = "Sales"

fig, axes = plt.subplots(1, len(feature_cols), figsize=(5 * len(feature_cols), 4.5))
if len(feature_cols) == 1:
    axes = [axes]

for ax, col in zip(axes, feature_cols):
    sns.scatterplot(data=df, x=col, y=target_col, ax=ax, color="#2b6cb0", alpha=0.75)
    ax.set_title(f"{col} vs. {target_col}")
    ax.set_xlabel(f"{col} Advertising Spend")
    ax.set_ylabel(target_col)

plt.tight_layout()
plt.savefig("spend_vs_sales.png", dpi=200)
plt.close()

plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Between Ad Spend & Sales")
plt.tight_layout()
plt.savefig("sales_correlation_heatmap.png", dpi=200)
plt.close()

# 5. Train/Test Split (80/20) and Model Comparison
X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=150, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

for name, preds in [("Linear Regression", lr_preds), ("Random Forest Regressor", rf_preds)]:
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"\n=== {name} ===")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2  : {r2:.4f}")

# Actual vs. Predicted chart for both models
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, name, preds in zip(
    axes,
    ["Linear Regression", "Random Forest Regressor"],
    [lr_preds, rf_preds],
):
    sns.scatterplot(x=y_test, y=preds, ax=ax, color="#2f855a", alpha=0.75)
    min_val = min(y_test.min(), preds.min())
    max_val = max(y_test.max(), preds.max())
    ax.plot([min_val, max_val], [min_val, max_val], "--", color="#e53e3e", label="Ideal Fit")
    ax.set_title(f"{name}\nActual vs. Predicted Sales")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.legend()

plt.tight_layout()
plt.savefig("actual_vs_predicted_sales.png", dpi=200)
plt.close()

# Channel importance from Random Forest
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
plt.figure(figsize=(8, 4.5))
importances.plot(kind="barh", color="#805ad5")
plt.title("Advertising Channel Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("channel_importance.png", dpi=200)
plt.close()

print("\nSaved charts: spend_vs_sales.png, sales_correlation_heatmap.png, actual_vs_predicted_sales.png, channel_importance.png")