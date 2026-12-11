@'
# Car Price Prediction with Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/OIBSIP-Task%203-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Predicting used car selling prices from vehicle attributes, engineered features, and machine learning regression models.

---

## Overview

This project builds an end-to-end used car price prediction pipeline in Python using the **CarDekho** vehicle dataset. It covers data cleaning, feature engineering, exploratory data analysis, model training and evaluation, and feature importance visualization.

---

## Project Workflow & Deliverables

| Stage | What Was Done | Output / Artifact |
| :--- | :--- | :--- |
| **1. Data Cleaning** | Removed duplicates and missing values; standardized text casing across categorical fields | Cleaned dataset in memory |
| **2. Feature Engineering** | Extracted `brand` from car name and computed `car_age` from manufacturing year | Engineered features (`brand`, `car_age`) |
| **3. Exploratory Analysis** | Inspected price spread, fuel-type differences, age vs. price trends, and numeric correlations | 4 EDA & correlation charts |
| **4. Modeling & Evaluation** | Trained **Linear Regression** and **Random Forest Regressor** on an 80/20 split; evaluated with **MAE**, **RMSE**, and **$R^2$** | Terminal evaluation metrics |
| **5. Feature Importance** | Ranked the top features driving predicted used car prices | `feature_importance.png` |

---

## Visual Highlights

### Selling Price & Fuel Type Distribution
| Price Distribution | Price by Fuel Type |
| :---: | :---: |
| ![Selling Price Distribution](price_distribution.png) | ![Selling Price by Fuel Type](price_vs_fuel_type.png) |

### Depreciation Trend & Feature Correlations
| Price vs. Car Age | Correlation Heatmap |
| :---: | :---: |
| ![Selling Price vs. Car Age](price_vs_car_age.png) | ![Correlation Heatmap](car_correlation_heatmap.png) |

### Top Drivers of Used Car Price
![Top 12 Most Important Features](feature_importance.png)

---

## Repository Structure

```text
DataScience-Task3-CarPricePrediction/
├── car_price_prediction.py
├── price_distribution.png
├── price_vs_fuel_type.png
├── price_vs_car_age.png
├── car_correlation_heatmap.png
├── feature_importance.png
└── README.md