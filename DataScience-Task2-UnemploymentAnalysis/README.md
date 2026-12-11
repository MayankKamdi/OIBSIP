@'
# Unemployment Analysis with Python

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Wrangling-150458?style=for-the-badge&logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-Charts-11557C?style=for-the-badge)
![seaborn](https://img.shields.io/badge/seaborn-Statistical%20Plots-4C72B0?style=for-the-badge)
![OIBSIP](https://img.shields.io/badge/Oasis%20Infobyte-Task%202-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Exploratory data analysis, regional rankings, time-series tracking, and pre- vs. post-March 2020 unemployment comparisons in India.

---

## Executive Summary

Using `Unemployment in India.csv` (**740 cleaned records** across **28 regions** from **May 2019 to June 2020**), this project examines how unemployment rates vary across states/regions, months, labour participation/employment metrics, and time periods.

| Key Metric | Value | Takeaway |
| :--- | :---: | :--- |
| **Cleaned Records** | `740` rows (`768` raw) | Removed empty/duplicate rows and standardized column names, dates, and numeric fields |
| **Overall Unemployment Rate** | **Mean `11.79%`** \| **Median `8.35%`** | Right-skewed distribution (`0.00%` min to `76.74%` max, `SD = 10.72%`) |
| **Highest-Average Regions** | **Tripura (`28.35%`)**, **Haryana (`26.28%`)**, **Jharkhand (`20.58%`)** | Top three regions carry notably elevated average unemployment rates |
| **Before Mar 2020 (`n = 536`)** | **Mean `9.51%`** \| **Median `7.12%`** | Baseline pre-lockdown period (`max = 34.69%`) |
| **From Mar 2020 (`n = 204`)** | **Mean `17.77%`** \| **Median `14.52%`** | Sharp surge during the pandemic window (`max = 76.74%`) |

---

## Analytical Workflow

| Stage | Description | Output |
| :--- | :--- | :--- |
| **1. Data Cleaning** | Stripped extra whitespace from column names and strings, dropped blank/duplicate rows, parsed `Date` (`dayfirst=True`), and cast numeric metrics | Clean `740 × 7` dataset with `Month` & `Month_Name` |
| **2. Regional & Monthly Aggregation** | Computed mean unemployment rates across all `28` regions and `12` calendar months | Ranked regional & seasonal summaries |
| **3. Trend & Correlation Analysis** | Plotted top-4 region trajectories over time and checked correlations among unemployment, employment, and labour participation | `timeseries_major_regions.png`, `labour_metrics_heatmap.png` |
| **4. Period Comparison** | Split observations around **March 1, 2020** (`Before Mar 2020` vs. `From Mar 2020`) and compared summary statistics | `pre_post_covid_comparison.png` |

---

## Visual Showcase

### Regional Rankings & Temporal Trends
| Top 10 Regions by Unemployment | Top 4 Regions Over Time |
| :---: | :---: |
| ![Top 10 Unemployment Regions](top10_unemployment_regions.png) | ![Time Series Major Regions](timeseries_major_regions.png) |

### Labour Metric Correlations & March 2020 Shift
| Labour Metrics Correlation | Before vs. From March 2020 |
| :---: | :---: |
| ![Labour Metrics Heatmap](labour_metrics_heatmap.png) | ![Pre vs Post March 2020 Comparison](pre_post_covid_comparison.png) |

---

## Directory Structure

```text
DataScience-Task2-UnemploymentAnalysis/
├── Unemployment in India.csv
├── unemployment_analysis.py
├── top10_unemployment_regions.png
├── timeseries_major_regions.png
├── labour_metrics_heatmap.png
├── pre_post_covid_comparison.png
└── README.md