@'
# Task 1: Iris Flower Classification

## Objective
Train and evaluate machine learning classification models to predict Iris flower species (*Setosa*, *Versicolor*, *Virginica*) from sepal and petal measurements.

## Tech Stack
- **Language:** Python (`venv` in Visual Studio Code)
- **Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

## Summary
- Loaded the built-in Iris dataset (`sklearn.datasets.load_iris()`) and ran exploratory data analysis (shape, types, missing values, descriptive statistics).
- Generated `pairplot_by_species.png` and `boxplots_by_feature.png` showing petal length and petal width as the most discriminative features.
- Split data 80/20 (stratified) and compared Logistic Regression, K-Nearest Neighbors, Decision Tree, and Random Forest using accuracy score, confusion matrix, and classification report.

## Files
- `iris_classification.py`
- `pairplot_by_species.png`
- `boxplots_by_feature.png`
- `README.md`
'@ | Set-Content -Path "C:\Users\Mayank\Desktop\OIBSIP_DataScience\DataScience-Task1-IrisFlowerClassification\README.md" -Encoding UTF8
