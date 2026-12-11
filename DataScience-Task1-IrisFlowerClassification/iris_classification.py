import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

plt.style.use("seaborn-v0_8-whitegrid")

# Load the CSV file from this folder
csv_files = glob.glob("DataScience-Task1-IrisFlowerClassification\Iris.csv")
if csv_files:
    df = pd.read_csv(csv_files[0])
    print("Loaded dataset from CSV:", csv_files[0])
    # Drop Id column if present
    for id_col in ["Id", "id", "Unnamed: 0"]:
        if id_col in df.columns:
            df = df.drop(columns=[id_col])
    # Standardize species column name if needed
    species_col = "Species" if "Species" in df.columns else "species"
    if species_col != "species":
        df = df.rename(columns={species_col: "species"})
else:
    raw = load_iris(as_frame=True)
    df = raw.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(raw.target_names)))
    df = df.drop(columns=["target"])
    print("Loaded built-in Iris dataset from scikit-learn")

# Quick data check
print("\nRows and columns:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nSpecies count:")
print(df["species"].value_counts())
print("\nBasic summary stats:")
print(df.describe().round(2))

# Charts to see how species compare across measurements
pairplot = sns.pairplot(df, hue="species", diag_kind="kde")
pairplot.figure.suptitle("Iris Measurements by Species", y=1.02)
pairplot.savefig("pairplot_by_species.png", dpi=200, bbox_inches="tight")
plt.close("all")

feature_cols = [col for col in df.columns if col != "species"]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flat, feature_cols):
    sns.boxplot(data=df, x="species", y=col, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig("boxplots_by_feature.png", dpi=200, bbox_inches="tight")
plt.close("all")

print("\nNote: Petal length and petal width separate the three species much more clearly than sepal measurements.")

# Split into 80% training and 20% testing data
X = df[feature_cols]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features for models sensitive to feature scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train four common classifiers and compare results
models = {
    "Logistic Regression": (LogisticRegression(max_iter=200, random_state=42), True),
    "KNN (k=5)": (KNeighborsClassifier(n_neighbors=5), True),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
}

scores = {}
labels_order = sorted(y.unique())

for name, (clf, use_scaled) in models.items():
    if use_scaled:
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
    else:
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

    acc = accuracy_score(y_test, preds)
    scores[name] = acc

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds, labels=labels_order))
    print("Classification Report:")
    print(classification_report(y_test, preds, target_names=labels_order))

best_model = max(scores, key=scores.get)
print(f"\nBest model: {best_model} (Accuracy: {scores[best_model]:.4f})")
