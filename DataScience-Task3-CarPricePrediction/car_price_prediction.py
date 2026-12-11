import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Use a clean plot style
plt.style.use("seaborn-v0_8-whitegrid")

# 1. Load the CSV file from this folder
csv_files = glob.glob("DataScience-Task3-CarPricePrediction\CAR DETAILS FROM CAR DEKHO.csv")
if not csv_files:
    raise FileNotFoundError("Put the CarDekho CSV file in this folder first.")

df = pd.read_csv(csv_files[0])
df.columns = [c.strip() for c in df.columns]

print("Loaded file:", csv_files[0])
print("Initial rows & columns:", df.shape)
print("\nColumn types:")
print(df.dtypes)
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 2. Clean missing rows, duplicates, and inconsistent text casing
df = df.drop_duplicates().dropna().copy()

# Match common column names across CarDekho CSV versions
name_col = "Car_Name" if "Car_Name" in df.columns else "name"
year_col = "Year" if "Year" in df.columns else "year"
price_col = "Selling_Price" if "Selling_Price" in df.columns else "selling_price"
km_col = "Kms_Driven" if "Kms_Driven" in df.columns else "km_driven"
fuel_col = "Fuel_Type" if "Fuel_Type" in df.columns else "fuel"
trans_col = "Transmission" if "Transmission" in df.columns else "transmission"

for col in [name_col, fuel_col, trans_col]:
    df[col] = df[col].astype(str).str.strip().str.title()

df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
df[km_col] = pd.to_numeric(df[km_col], errors="coerce")
df = df.dropna(subset=[year_col, price_col, km_col]).copy()

# 3. Create new features: car age and brand name
latest_year = int(df[year_col].max())
df["car_age"] = latest_year - df[year_col]
df["brand"] = df[name_col].str.split().str[0].str.title()

print("\nShape after cleaning:", df.shape)
print("\nSummary stats:")
print(df[[price_col, "car_age", km_col]].describe().round(2))

# 4. Exploratory charts
plt.figure(figsize=(8, 5))
sns.histplot(df[price_col], bins=25, kde=True)
plt.title("Selling Price Distribution")
plt.xlabel("Selling Price")
plt.tight_layout()
plt.savefig("price_distribution.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x=fuel_col, y=price_col)
plt.title("Selling Price by Fuel Type")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("price_vs_fuel_type.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="car_age", y=price_col, alpha=0.6)
plt.title("Selling Price vs. Car Age")
plt.xlabel("Car Age (years)")
plt.ylabel("Selling Price")
plt.tight_layout()
plt.savefig("price_vs_car_age.png", dpi=200)
plt.close()

plt.figure(figsize=(7, 5))
num_cols = [c for c in [price_col, "car_age", km_col, year_col] if c in df.columns]
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("car_correlation_heatmap.png", dpi=200)
plt.close()

# 5. Prepare features (one-hot encode categories) and split into train/test
feature_cols = ["brand", fuel_col, trans_col, "car_age", km_col]
X = pd.get_dummies(df[feature_cols], columns=["brand", fuel_col, trans_col], drop_first=True)
y = df[price_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Linear Regression and Random Forest
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

for model_name, preds in [("Linear Regression", lr_pred), ("Random Forest", rf_pred)]:
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"\n--- {model_name} ---")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2  : {r2:.4f}")

# 7. Plot top feature importances from Random Forest
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)

plt.figure(figsize=(9, 5))
importances.sort_values().plot(kind="barh")
plt.title("Top 12 Most Important Features (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=200)
plt.close()

