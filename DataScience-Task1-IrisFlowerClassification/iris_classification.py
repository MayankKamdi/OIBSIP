import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the Iris dataset (built into scikit-learn)
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
df.drop(columns=["target"], inplace=True)

# 2. Exploratory Data Analysis (EDA)
print("=== SHAPE ===")
print(df.shape)

print("\n=== DATA TYPES & NON-NULL COUNTS ===")
print(df.info())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe())

print("\n=== SPECIES COUNTS ===")
print(df["species"].value_counts())

# 3. Visualisations (saved as PNG files in the task folder)
sns.set_theme(style="whitegrid")

pairplot = sns.pairplot(df, hue="species", diag_kind="kde")
pairplot.figure.suptitle("Iris Feature Distributions by Species", y=1.02)
pairplot.savefig("pairplot_by_species.png", dpi=300, bbox_inches="tight")
plt.close("all")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = [col for col in df.columns if col != "species"]
for ax, col in zip(axes.flat, features):
    sns.boxplot(data=df, x="species", y=col, hue="species", legend=False, ax=ax)
    ax.set_title(f"{col} by Species")
plt.tight_layout()
plt.savefig("boxplots_by_feature.png", dpi=300, bbox_inches="tight")
plt.close("all")

# 4. Feature Selection Observation
print("\n=== FEATURE SELECTION NOTE ===")
print("Petal length and petal width separate Setosa, Versicolor, and Virginica much more cleanly than sepal features.")

# 5. Train/Test Split (80% train, 20% test)
X = df[features]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train & Evaluate Multiple Classifiers
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    scores[name] = acc

    print(f"\n================ {name} ================")
    print(f"Accuracy Score: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=iris.target_names))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 7. Identify Best-Performing Model
best_model = max(scores, key=scores.get)
print("\n=== MODEL COMPARISON SUMMARY ===")
for name, acc in scores.items():
    print(f"- {name}: {acc:.4f}")
print(f"\nBest Performing Model: {best_model} (Accuracy: {scores[best_model]:.4f})")
print("Saved plots: pairplot_by_species.png and boxplots_by_feature.png")
