#### Task 2 `README.md`
Run this in PowerShell to write a clean, visual `README.md` inside `DataScience-Task2-UnemploymentAnalysis`:

```powershell
@'
# Unemployment Analysis with Python

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-EDA-150458?style=for-the-badge&logo=pandas&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-Visualizations-4C72B0?style=for-the-badge)
![Status](https://img.shields.io/badge/OIBSIP-Task%202-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Exploring regional patterns, monthly trends, metric correlations, and pre- vs. post-March 2020 unemployment rates in India.

---

## Project Overview

This analysis cleans and explores Indian unemployment data (`Unemployment in India.csv`), highlights the highest-unemployment regions and time trends, checks correlations across labour metrics, and compares rates before and from March 2020.

---

## Analysis Pipeline

| Step | What Was Done | Output |
| :--- | :--- | :--- |
| **1. Data Cleaning** | Removed blank/duplicate rows, trimmed whitespace, and parsed dates and numeric fields | Clean time-indexed dataset |
| **2. Regional & Monthly EDA** | Grouped average unemployment rates by region and month | Summary tables & top 10 rankings |
| **3. Time-Series & Correlation** | Plotted major regions over time and checked correlations across labour metrics | Time-series line chart & correlation heatmap |
| **4. Period Comparison** | Compared unemployment rates before March 2020 against March 2020 onward | Period comparison chart & summary stats |

---

## Visual Highlights

### Top Regions & Time Trends
| Top 10 Regions | Time Series (Top 4 Regions) |
| :---: | :---: |
| ![Top 10 Regions](top10_unemployment_regions.png) | ![Time Series Top 4 Regions](timeseries_major_regions.png) |

### Correlations & Period Shift
| Labour Metrics Correlation | Before vs. From March 2020 |
| :---: | :---: |
| ![Correlation Heatmap](labour_metrics_heatmap.png) | ![Before vs From March 2020](pre_post_covid_comparison.png) |

---

## Folder Contents

```text
DataScience-Task2-UnemploymentAnalysis/
├── unemployment_analysis.py
├── top10_unemployment_regions.png
├── timeseries_major_regions.png
├── labour_metrics_heatmap.png
├── pre_post_covid_comparison.png
└── README.md