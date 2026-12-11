@'
# Sales Prediction using Python

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/OIBSIP-Task%205-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Predicting product sales from advertising budget across TV, Radio, and Newspaper channels.

---

## Project Overview

This project analyzes how advertising spend across media channels relates to product sales and compares regression models to predict future sales. It includes data cleaning, exploratory plots, correlation analysis, actual-vs.-predicted evaluation, and channel importance rankings.

---

## Workflow & Deliverables

| Stage | What Was Done | Output / Artifact |
| :--- | :--- | :--- |
| **1. Data Cleaning** | Dropped stray index columns, checked missing values, removed duplicates, and ensured numeric types | Clean dataset in memory |
| **2. Exploratory Analysis** | Plotted channel spend against sales and computed pairwise correlations | `spend_vs_sales.png`, `sales_correlation_heatmap.png` |
| **3. Model Training** | Trained **Linear Regression** and **Random Forest Regressor** on an 80/20 split; evaluated with **MAE**, **RMSE**, and **$R^2$** | Terminal evaluation metrics |
| **4. Prediction & Impact** | Compared actual vs. predicted sales and ranked channel impact | `actual_vs_predicted_sales.png`, `channel_importance.png` |

---

## Visual Highlights

### Advertising Spend & Correlation
| Channel Spend vs. Sales | Correlation Heatmap |
| :---: | :---: |
| ![Channel Spend vs Sales](spend_vs_sales.png) | ![Sales Correlation Heatmap](sales_correlation_heatmap.png) |

### Model Fit & Channel Importance
| Actual vs. Predicted Sales | Advertising Channel Importance |
| :---: | :---: |
| ![Actual vs Predicted Sales](actual_vs_predicted_sales.png) | ![Advertising Channel Importance](channel_importance.png) |

---

## Folder Contents

```text
DataScience-Task5-SalesPrediction/
├── sales_prediction.py
├── spend_vs_sales.png
├── sales_correlation_heatmap.png
├── actual_vs_predicted_sales.png
├── channel_importance.png
└── README.md