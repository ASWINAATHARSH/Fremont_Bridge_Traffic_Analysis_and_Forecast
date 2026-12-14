# Fremont Bridge Bicycle and Scooter Counter: Insights Report

**Data:** hourly crossings, Oct 03, 2012 to Nov 30, 2026 (124,139 rows; file Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv). **Insight window:** Jan 2023 to Nov 2026 (2026 covers Jan to Nov only).

## 1. Missing-value audit and imputation

| Check | Count | Treatment |
|---|---|---|
| Hourly rows in file | 124,139 | - |
| Comma-formatted values (Total / West / East) | 0 / 0 / 0 | Strip commas, cast to float |
| Blank cells in file (Total / West / East) | 30 / 30 / 30 | See rows below |
| Hours absent from the file | 0 | Added to a complete hourly index |
| March spring-forward 2 AM gaps | 14 | Impute 0 (hour never existed) |
| Sensor-outage hours | 16 | Median by (day of week, hour, month) |
| Zero-outage days (multi-day streaks) | 5 | Median by (day of week, month) |
| Days flagged is_imputed = 1 | 22 of 5,172 | - |

Nothing is dropped; every gap is filled so the series stays continuous for trend and forecast work, and every filled value is flagged `is_imputed = 1`.

- **Number cleaning.** Counts of 1,000 or more arrive as text such as "1,071". Commas are stripped and all crossing counts are cast to float.
- **Spring-forward gaps: impute 0.** The 2:00 AM hour on the second Sunday of March does not exist on the clock, so nobody could cross in it. Zero is the true value, not an estimate.
- **Sensor-outage hours: median by (day of week, hour, month).** Traffic depends on all three, so the median of the same weekday, hour and month over the full history is the most faithful fill, and the median is not pulled up by event-day spikes.
- **Multi-day hardware outages: median by (day of week, month).** Runs of 2+ whole days recording exactly 0 are sensor failures, not empty bridges. Found: Nov 13, 2026 to Nov 17, 2026 (5 days). Left in place, they would understate the month and corrupt any model that learns from last week's values.

## 2. Core insights

**(a) Weekday vs weekend.** An average weekday sees **3,155** crossings against **2,047** on a weekend day (1.5x). Weekdays carry 79% of all crossings. *Interpretation:* this is first a commuter facility; capacity, maintenance and safety planning should be built around the working week.

**(b) Day of week.** Tuesday is the busiest day (3,504) and Sunday the quietest (1,916). Tuesday to Thursday average 3,428; Monday runs at 81% and Friday at 79% of that level. *Interpretation:* the mid-week bulge is the hybrid-work signature; plan disruptive work for Sundays, and Mondays or Fridays when a weekday is unavoidable.

**(c) Peak commute hours.** Weekdays have two sharp peaks, at **8 AM** (370 per hour) and **5 PM** (421 per hour). The 7 to 10 AM and 4 to 7 PM windows hold 58% of weekday crossings. Weekends have a single broad peak around 2 PM (190 per hour). *Interpretation:* avoid bridge openings, closures and street works in the two commute windows; weekend demand is midday leisure and far more flexible.

**(d) Multi-year trend.** Because 2026 covers Jan to Nov only, years are compared on the same months. Average daily crossings grew 37.8% from 2023 to 2026.

| Year | Days | Total crossings | Avg/day (Jan to Nov) | Change vs prior year |
|---|---|---|---|---|
| 2023 | 365 | 904,122 | 2,589 | - |
| 2024 | 366 | 933,596 | 2,657 | +2.6% |
| 2025 | 365 | 1,029,510 | 2,939 | +10.6% |
| 2026 (Jan to Nov only) | 334 | 1,191,674 | 3,568 | +21.4% |

*Interpretation:* use the like-for-like column, not raw annual totals, when reporting 2026; a partial year distorts both the annual total and the full-year daily average.

## 3. Two deeper insights

**(e1) Directional sidewalk shift.** On weekdays the **West sidewalk carries 63% of the morning peak** (7 to 10 AM) and the **West sidewalk carries 53% of the evening peak** (4 to 7 PM): the West share moves 9 points between the two. The same sidewalk leads in both peaks, but its lead changes sharply through the day. Across years the West share went from 62.8% in 2023 to 42.9% in 2026, a drift worth checking against sensor calibration or path changes. *Action:* Either sidewalk can absorb diverted traffic during maintenance at similar cost.

**(e2) Seasonal and weekend recovery dynamics.** Seasonality is much stronger for leisure than for commuting: summer (Jun to Aug) weekend days carry **2.9x** their winter (Dec to Feb) level, against **2.3x** for weekdays. Volume peaks in Jul and bottoms out in Dec. On a like-for-like basis (Jan to Nov), weekday traffic changed +36.7% from 2023 to 2026 and weekend traffic +42.8%, so **weekend riding is leading the growth**; weekend days now run at 67% of a weekday, versus 64% in 2023. *Action:* weekend and summer programmes (events, scooter and bike-share rebalancing, counts for grant reporting) should use their own seasonal baseline, not the annual average; winter is the window for sensor servicing and deck work.

![Insights overview](insights_overview.png)
