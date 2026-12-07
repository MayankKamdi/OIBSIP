@'
# Task 2: Unemployment Analysis with Python

## Objective
Perform exploratory data analysis on Indian unemployment data to examine regional and monthly patterns, metric correlations, and the shift before vs. from March 2020.

## Tech Stack & Environment
- **Python** (`venv` in Visual Studio Code)
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`

## Key Findings
- Cleaned the dataset (`740` valid records across `28` regions/states) by removing blank/duplicate rows and converting dates and numeric columns.
- Identified the top 10 regions by average unemployment rate and plotted time-series trends across major regions.
- Computed correlations across unemployment, employment, and labour participation metrics, and compared Pre-COVID (`< Mar 2020`) vs. `COVID / Post-Mar 2020` mean unemployment rates.

## Files
- `unemployment_analysis.py`
- `top10_unemployment_regions.png`
- `timeseries_major_regions.png`
- `labour_metrics_heatmap.png`
- `pre_post_covid_comparison.png`
- `README.md`
'@ | Set-Content -Path "C:\Users\Mayank\Desktop\OIBSIP_DataScience\DataScience-Task2-UnemploymentAnalysis\README.md" -Encoding UTF8