# Fremont Bridge bicycle + scooter counter: insights and 7-day forecast

Task 1 (data insights report) and Task 2 (forecast for Dec 1-7, 2026 + technical report)
for the Seattle "Fremont Bridge - Combined Bicycle and Scooter Counter" dataset.

## Run it (one command)

| System        | Command                |
|---------------|------------------------|
| Linux / macOS | `bash run.sh`          |
| Windows       | double-click `run.bat` (or type `run.bat` in a terminal) |

The command creates a private Python environment (`.venv`), installs the packages, gets the
data, runs both tasks, writes the reports and opens the dashboard in your browser
(http://localhost:8501). Press Ctrl+C in the terminal to stop the app.
On Windows: extract the zip first (do not run from inside the zip); if Python is missing,
`run.bat` installs it with winget. Needs Python 3.9 or newer and an internet connection for the first run (2-5 minutes).
`bash run.sh --no-app` runs the analysis without starting the dashboard.

## Data

Put `Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv` in this folder
(any file named `Fremont_Bridge*.csv` is picked up). If no file is there, it is downloaded
from Seattle Open Data automatically. Manual export:
https://cos-data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k

## Files

- `main.py` - runs everything in order and starts the app
- `fremont_insights.py` - Task 1: missing-value audit, imputation, insights, report
- `fremont_forecast.py` - Task 2: `Date` + `Total` only; `is_imputed`, features, validation, forecast, report
- `app.py` - dashboard (Streamlit)
- `Fremont_Forecast_Colab.ipynb` - Task 2 as a cell-by-cell Google Colab notebook (Runtime > Run all)

## Outputs (`outputs/`)

- `Task1_Insights_Report.html` / `.md` - 1-2 page insights report
- `Task2_Technical_Report.html` / `.md` - 1-2 page technical report
- `forecast_comparison.csv` - Date, Weekday, Seasonal Naive Baseline, Best Model Forecast, Difference
- `forecast_chart.png` - recent actuals, `is_imputed = 1` days, baseline and forecast
- `insights_overview.png`, `missing_value_audit.csv`
- `validation_leaderboard.csv`, `validation_predictions.csv`, `daily_imputed.csv`, `hourly_imputed.csv`

All numbers in the reports are computed from the CSV when you run the command.
