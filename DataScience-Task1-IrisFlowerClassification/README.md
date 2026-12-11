@'
# Iris Flower Classification

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/OIBSIP-Task%201-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Classifying Iris flower species (*Setosa*, *Versicolor*, and *Virginica*) from sepal and petal measurements.

---

## Project Overview

This project walks through loading the Iris dataset, exploring feature distributions and class balance, visualizing differences across species, splitting the data 80/20, and comparing four standard classification models.

---

## Workflow & Summary

| Step | What Was Done | Outcome |
| :--- | :--- | :--- |
| **1. Data Loading & EDA** | Checked shape, missing values, species counts, and summary statistics | Clean 150-sample dataset across 3 species |
| **2. Visual Exploration** | Created pairplots and box plots grouped by species | Petal length & width separate classes best |
| **3. Train / Test Split** | Split dataset 80% train and 20% test with stratification | Balanced evaluation split |
| **4. Model Comparison** | Trained Logistic Regression, KNN (`k=5`), Decision Tree, and Random Forest | Accuracy scores, confusion matrices, and reports |

---

## Visual Outputs

| Pairplot by Species | Box Plots by Feature |
| :---: | :---: |
| ![Pairplot by Species](pairplot_by_species.png) | ![Box Plots by Feature](boxplots_by_feature.png) |

---

## Folder Contents

```text
DataScience-Task1-IrisFlowerClassification/
├── iris_classification.py
├── pairplot_by_species.png
├── boxplots_by_feature.png
└── README.md