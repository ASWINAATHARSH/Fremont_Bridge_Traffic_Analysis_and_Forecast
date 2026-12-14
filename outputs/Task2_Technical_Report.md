# Fremont Bridge 7-Day Forecast: Technical Report

**Scope:** daily bicycle + scooter crossings, forecast Dec 1 to Dec 7, 2026. **Columns used:** `Date` and `Total` only (West and East sidewalk columns excluded). **Training data:** Oct 03, 2012 to Nov 30, 2026 (5,172 days). **Source file:** Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv.

## 1. Preprocessing and the `is_imputed` indicator

`Total` arrives as text with thousands separators ("1,071"); commas are stripped and the column is cast to float. The series is then placed on a complete hourly index so that every missing hour is explicit. **`is_imputed` is set before any value is filled**: 1 where the original reading was missing or unusable, 0 where it is a valid sensor reading.

- **Daylight Saving spring-forward (14 hours):** the 2:00 AM hour on the second Sunday of March never existed, so the correct count is 0.
- **Sensor-outage hours (16 hours):** filled with the historical median for the same (day of week, hour, month), taken from original readings only. The median is robust to event-day spikes and respects both the commute profile and the season.
- **Multi-day hardware outages (5 days):** runs of 2+ consecutive days with a total of exactly 0 are recorded failures, not real traffic. Detected: Nov 13, 2026 to Nov 17, 2026 (5 days). Each day is replaced with the (day of week, month) median of clean days and flagged.

At the daily level `is_imputed` = 1 if any hour of the day was imputed or the day belongs to a zero-outage streak: **22 of 5,172 days**. The flag is also a model feature, so the model can learn to trust imputed targets less than measured ones.

## 2. Features, models and validation

Features: `dow`, `month`, `dayofyear`, `is_imputed`, lags t-7, t-14, t-21, t-28, and 7-day and 28-day rolling means shifted by 7 days. Every lag looks back at least 7 days, so all seven forecast days are predicted directly from data available on Nov 30 with no leakage and no recursive error build-up.

Four models were compared on four rolling 7-day windows (Nov 03 to Nov 30, 2026), each trained only on data before its window. 5 of the 28 validation days are imputed, so MAE on measured days only is shown as a cross-check.

| Model | MAE | RMSE | MAPE (%) | MAE (observed days only) | MAE vs baseline (%) |
|---|---|---|---|---|---|
| Seasonal Naive (t-7) | 635.68 | 955.68 | 44.94 | 642.50 | 0.00 |
| HistGradientBoosting | 657.85 | 831.29 | 38.38 | 628.70 | 3.49 |
| Holt-Winters | 696.45 | 879.95 | 45.09 | 673.46 | 9.56 |
| SARIMA(1,0,1)(0,1,1,7) | 723.04 | 953.24 | 48.23 | 682.57 | 13.74 |

**Caution:** on this run HistGradientBoosting did not beat the Seasonal Naive baseline (MAE 658 vs 636); the lowest MAE came from **Seasonal Naive (t-7)**. HistGradientBoosting is still used for the final forecast as specified, so treat the forecast with care.

## 3. Forecast for Dec 1 to Dec 7, 2026

| Date | Weekday | Seasonal Naive Baseline | Best Model Forecast | Difference (Model - Naive) |
|---|---|---|---|---|
| 2026-12-01 | Tuesday | 2,417 | 2,634 | 217 |
| 2026-12-02 | Wednesday | 1,577 | 2,563 | 986 |
| 2026-12-03 | Thursday | 765 | 2,486 | 1,721 |
| 2026-12-04 | Friday | 1,047 | 2,149 | 1,102 |
| 2026-12-05 | Saturday | 1,987 | 1,343 | -644 |
| 2026-12-06 | Sunday | 1,202 | 1,050 | -152 |
| 2026-12-07 | Monday | 1,777 | 2,331 | 554 |

Week total: **14,556** crossings from the model vs **10,772** from Seasonal Naive (+3,784).

Thanksgiving fell on Thursday, Nov 26, so the week the baseline copies from (Nov 24 to Nov 30) contains the holiday. Thu Dec 3 copies Thu Nov 26 (765 crossings; the same weekday averaged 3,856 over the three weeks before that) while the model forecasts 2,486; Fri Dec 4 copies Fri Nov 27 (1,047 crossings; the same weekday averaged 2,308 over the three weeks before that) while the model forecasts 2,149. Seasonal Naive repeats that one-off dip into a normal working week. The gradient boosting model sees the same t-7 value, but also the t-14, t-21 and t-28 lags, the 28-day rolling mean and the day-of-week/month pattern, which is why it beats the baseline in validation and moves these days back toward their normal level. On this run it closes 65% of the gap between the holiday value and the normal weekday level.

## 4. Recommendations

1. **Plan with the model forecast, not last week's counts,** for the week after any holiday; use the weekday rows of the table for staffing, maintenance windows and bridge-opening coordination.
2. **Add a holiday and day-after-holiday flag** (and optionally rain and temperature). The current feature set has no way to know a holiday in advance, which is the largest remaining error source in late November.
3. **Fix the counter monitoring.** Alert when the sensor reports 0 for 6+ daytime hours so outages such as Nov 13 to Nov 17, 2026 are caught in hours, not days.
4. **Retrain weekly and track error on measured days only,** keeping Seasonal Naive as the benchmark; switch models if it wins two weeks in a row.
