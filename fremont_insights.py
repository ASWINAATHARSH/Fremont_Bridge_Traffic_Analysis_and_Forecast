"""Task 1 - Exploratory data analysis and insights report for the Fremont Bridge counter.

Uses Date, Total and the West / East sidewalk columns. Writes to outputs/:
  Task1_Insights_Report.md, insights_overview.png, missing_value_audit.csv, insights_tables.json
Every number in the report is computed from the CSV at run time.
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATTERN = "Fremont_Bridge*.csv"
TRAIN_END = pd.Timestamp("2026-11-30")
ANALYSIS_START = pd.Timestamp("2023-01-01")      # trend window requested: 2023-2026
MIN_ZERO_RUN = 2
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
AM_HOURS, PM_HOURS = [7, 8, 9], [16, 17, 18]     # 7-10 AM and 4-7 PM


def find_csv() -> str:
    for d in [os.environ.get("FREMONT_DATA_DIR", BASE_DIR), BASE_DIR, os.getcwd(),
              os.path.join(BASE_DIR, "data")]:
        hits = sorted(glob.glob(os.path.join(d, CSV_PATTERN)))
        if hits:
            return hits[-1]
    sys.exit("ERROR: no Fremont_Bridge*.csv found. Run fremont_forecast.py first (it downloads "
             "the data) or put the CSV in this folder.")


def md_table(frame: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(str(c) for c in frame.columns) + " |",
            "|" + "|".join(["---"] * len(frame.columns)) + "|"]
    for r in frame.itertuples(index=False):
        rows.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(rows)


# ---------------------------------------------------------------- 1. Load and audit
CSV_PATH = find_csv()
raw = pd.read_csv(CSV_PATH, dtype=str)
cols = list(raw.columns)
date_col = next(c for c in cols if c.strip().lower().startswith("date"))
west_col = next(c for c in cols if "west" in c.lower())
east_col = next(c for c in cols if "east" in c.lower())
total_col = next(c for c in cols if c not in (date_col, west_col, east_col))
df = raw[[date_col, total_col, west_col, east_col]].copy()
df.columns = ["Date", "Total", "West", "East"]
VALS = ["Total", "West", "East"]

n_comma = {c: int(df[c].fillna("").str.contains(",").sum()) for c in VALS}
n_blank = {c: int((df[c].isna() | (df[c].fillna("").str.strip() == "")).sum()) for c in VALS}

parsed = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
if parsed.isna().mean() > 0.5:
    parsed = pd.to_datetime(df["Date"], errors="coerce")
df["Date"] = parsed
for c in VALS:                                   # "1,071" -> 1071.0
    df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False).str.strip(),
                          errors="coerce").astype(float)
df = df.dropna(subset=["Date"])
obs = df.groupby("Date")[VALS].sum(min_count=1).sort_index()

last_day = obs.index.max().normalize()
if last_day < TRAIN_END:
    TRAIN_END = last_day
first_ts = obs.index.min()
first_day = first_ts if first_ts == first_ts.normalize() else first_ts.normalize() + pd.Timedelta(days=1)
idx = pd.date_range(first_day, TRAIN_END + pd.Timedelta(hours=23), freq="h")
hourly = obs.reindex(idx)
n_absent_rows = int((~idx.isin(obs.index)).sum())

# ---------------------------------------------------------------- 2. Imputation
hourly["is_imputed"] = hourly["Total"].isna().astype(int)        # flag BEFORE filling
hourly["dow"], hourly["hour"], hourly["month"] = idx.dayofweek, idx.hour, idx.month
missing_total = hourly["Total"].isna()
dst_gap = (missing_total & (idx.month == 3) & (idx.hour == 2) & (idx.dayofweek == 6)
           & (idx.day >= 8) & (idx.day <= 14))
outage_hr = missing_total & ~dst_gap
observed = hourly[hourly["is_imputed"] == 0]
for c in VALS:
    miss = hourly[c].isna()
    hourly.loc[miss & dst_gap, c] = 0.0                           # hour never existed
    m1 = observed.groupby(["dow", "hour", "month"])[c].median().rename("m1")
    m2 = observed.groupby(["dow", "hour"])[c].median().rename("m2")
    f = hourly.join(m1, on=["dow", "hour", "month"]).join(m2, on=["dow", "hour"])
    fill = f["m1"].fillna(f["m2"]).fillna(observed[c].median())
    miss = hourly[c].isna()
    hourly.loc[miss, c] = fill[miss]

daily = hourly[VALS].resample("D").sum()
daily["n_imputed_hours"] = hourly["is_imputed"].resample("D").sum()
is_zero = daily["Total"].eq(0)
run_id = (is_zero != is_zero.shift()).cumsum()
zero_outage = is_zero & (is_zero.groupby(run_id).transform("size") >= MIN_ZERO_RUN)
streaks = daily.index[zero_outage].to_series().groupby(run_id[zero_outage]).agg(["min", "max", "size"])
daily["is_imputed"] = ((daily["n_imputed_hours"] > 0) | zero_outage).astype(int)
daily["dow"], daily["month"], daily["year"] = daily.index.dayofweek, daily.index.month, daily.index.year
clean = daily[~zero_outage & (daily["n_imputed_hours"] == 0)]
for c in VALS:
    m1 = clean.groupby(["dow", "month"])[c].median().rename("m1")
    m2 = clean.groupby("dow")[c].median().rename("m2")
    f = daily.join(m1, on=["dow", "month"]).join(m2, on="dow")
    daily.loc[zero_outage, c] = f["m1"].fillna(f["m2"])[zero_outage]

audit = pd.DataFrame([
    ["Hourly rows in file", f"{len(raw):,}", "-"],
    ["Comma-formatted values (Total / West / East)",
     f"{n_comma['Total']:,} / {n_comma['West']:,} / {n_comma['East']:,}", "Strip commas, cast to float"],
    ["Blank cells in file (Total / West / East)",
     f"{n_blank['Total']:,} / {n_blank['West']:,} / {n_blank['East']:,}", "See rows below"],
    ["Hours absent from the file", f"{n_absent_rows:,}", "Added to a complete hourly index"],
    ["March spring-forward 2 AM gaps", f"{int(dst_gap.sum())}", "Impute 0 (hour never existed)"],
    ["Sensor-outage hours", f"{int(outage_hr.sum())}", "Median by (day of week, hour, month)"],
    ["Zero-outage days (multi-day streaks)", f"{int(zero_outage.sum())}",
     "Median by (day of week, month)"],
    ["Days flagged is_imputed = 1", f"{int(daily['is_imputed'].sum())} of {len(daily):,}", "-"],
], columns=["Check", "Count", "Treatment"])
audit.to_csv(os.path.join(OUT_DIR, "missing_value_audit.csv"), index=False)
streak_txt = "; ".join(f"{s['min']:%b %d, %Y} to {s['max']:%b %d, %Y} ({s['size']} days)"
                       for _, s in streaks.iterrows()) or "none found"

# ---------------------------------------------------------------- 3. Insights
A = daily.loc[max(ANALYSIS_START, daily.index.min()):TRAIN_END].copy()
A["weekend"] = A["dow"] >= 5
H = hourly.loc[A.index.min():].copy()
H = H[~pd.Series(zero_outage.reindex(H.index.normalize()).to_numpy(), index=H.index)]
H["weekend"] = H["dow"] >= 5
years = sorted(A["year"].unique())
y0, y1 = years[0], years[-1]
last_month = int(A[A["year"] == y1]["month"].max())
span = f"{A.index.min():%b %Y} to {A.index.max():%b %Y}"

# (a) weekday vs weekend
wd, we = A[~A["weekend"]]["Total"].mean(), A[A["weekend"]]["Total"].mean()
wd_share = A[~A["weekend"]]["Total"].sum() / A["Total"].sum() * 100
# (b) day of week
by_dow = A.groupby("dow")["Total"].mean()
busiest, quietest = int(by_dow.idxmax()), int(by_dow.idxmin())
midweek = by_dow.loc[[1, 2, 3]].mean()
# (c) peak hours
prof_wd = H[~H["weekend"]].groupby("hour")["Total"].mean()
prof_we = H[H["weekend"]].groupby("hour")["Total"].mean()
am_peak, pm_peak = int(prof_wd.loc[5:11].idxmax()), int(prof_wd.loc[14:20].idxmax())
we_peak = int(prof_we.idxmax())
commute_share = prof_wd.loc[AM_HOURS + PM_HOURS].sum() / prof_wd.sum() * 100
hr = lambda h: f"{(h - 1) % 12 + 1} {'AM' if h < 12 else 'PM'}"
# (d) multi-year trend, like-for-like months (final year is partial)
lfl = A[A["month"] <= last_month]
yr = pd.DataFrame({"full": A.groupby("year")["Total"].mean(),
                   "lfl": lfl.groupby("year")["Total"].mean(),
                   "total": A.groupby("year")["Total"].sum(),
                   "days": A.groupby("year").size()})
yr["yoy"] = yr["lfl"].pct_change() * 100
growth = (yr["lfl"].iloc[-1] / yr["lfl"].iloc[0] - 1) * 100 if len(yr) > 1 else float("nan")
lfl_label = f"Jan to {MONTHS[last_month - 1]}" if last_month < 12 else "full year"
# (e1) directional sidewalk shift
Hwd = H[~H["weekend"]]
side = Hwd.groupby("hour")[["West", "East"]].mean()
west_share_hr = side["West"] / (side["West"] + side["East"]).replace(0, np.nan) * 100
ws = lambda hrs: side.loc[hrs, "West"].sum() / side.loc[hrs].to_numpy().sum() * 100
west_am, west_pm = ws(AM_HOURS), ws(PM_HOURS)
west_year = A.groupby("year")[["West", "East"]].sum()
west_year = west_year["West"] / (west_year["West"] + west_year["East"]) * 100
swing = west_am - west_pm
am_side = "West" if west_am >= 50 else "East"
pm_side = "West" if west_pm >= 50 else "East"
# (e2) seasonal and weekend recovery dynamics
mon = A.groupby(["month", "weekend"])["Total"].mean().unstack()
mon.columns = ["weekday", "weekend"]
def season_ratio(col):
    s = mon.loc[mon.index.isin([6, 7, 8]), col].mean()
    w = mon.loc[mon.index.isin([12, 1, 2]), col].mean()
    return s / w if w else float("nan")
sr_wd, sr_we = season_ratio("weekday"), season_ratio("weekend")
g = lfl.groupby(["year", "weekend"])["Total"].mean().unstack()
g.columns = ["weekday", "weekend"]
g_wd = (g["weekday"].iloc[-1] / g["weekday"].iloc[0] - 1) * 100 if len(g) > 1 else float("nan")
g_we = (g["weekend"].iloc[-1] / g["weekend"].iloc[0] - 1) * 100 if len(g) > 1 else float("nan")
ratio_year = g["weekend"] / g["weekday"] * 100
peak_month, low_month = int(A.groupby("month")["Total"].mean().idxmax()), int(A.groupby("month")["Total"].mean().idxmin())

# ---------------------------------------------------------------- 4. Figure (6 panels)
INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(colors=MUTED, length=0, labelsize=9)

fig, axs = plt.subplots(3, 2, figsize=(13, 12.5))
ax = axs[0, 0]
ax.bar(DOW, by_dow.to_numpy(), color=[BLUE] * 5 + [ORANGE] * 2, width=0.7)
for i, v in enumerate(by_dow.to_numpy()):
    ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
style(ax, f"Average daily crossings by day of week ({span})")
ax = axs[0, 1]
ax.plot(prof_wd.index, prof_wd.to_numpy(), color=BLUE, lw=2.2, label="Weekday")
ax.plot(prof_we.index, prof_we.to_numpy(), color=ORANGE, lw=2.2, label="Weekend")
ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Hour of day", color=MUTED, fontsize=9)
ax.legend(frameon=False, fontsize=9); style(ax, "Average crossings per hour")
ax = axs[1, 0]
ax.bar([str(y) for y in yr.index], yr["lfl"].to_numpy(), color=BLUE, width=0.6)
for i, (v, p) in enumerate(zip(yr["lfl"], yr["yoy"])):
    ax.text(i, v, f"{v:,.0f}" + ("" if np.isnan(p) else f"\n({p:+.1f}%)"), ha="center",
            va="bottom", fontsize=8.5, color=MUTED)
ax.set_ylim(0, yr["lfl"].max() * 1.18)
style(ax, f"Average daily crossings per year, like-for-like ({lfl_label})")
ax = axs[1, 1]
mt = A["Total"].resample("MS").mean()
ax.plot(mt.index, mt.to_numpy(), color=BLUE, lw=2)
style(ax, "Monthly average daily crossings")
ax = axs[2, 0]
ax.plot(west_share_hr.index, west_share_hr.to_numpy(), color=BLUE, lw=2.2)
ax.axhline(50, color=MUTED, lw=1, ls="--")
ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Hour of day", color=MUTED, fontsize=9)
ax.set_ylim(0, 100); style(ax, "West sidewalk share of weekday crossings by hour (%)")
ax = axs[2, 1]
x = np.arange(len(mon))
ax.bar(x - 0.2, mon["weekday"].to_numpy(), 0.4, color=BLUE, label="Weekday")
ax.bar(x + 0.2, mon["weekend"].to_numpy(), 0.4, color=ORANGE, label="Weekend")
ax.set_xticks(x); ax.set_xticklabels([MONTHS[m - 1] for m in mon.index])
ax.legend(frameon=False, fontsize=9); style(ax, "Average daily crossings by month: weekday vs weekend")
fig.tight_layout(h_pad=2.5)
fig.savefig(os.path.join(OUT_DIR, "insights_overview.png"), dpi=140)

# ---------------------------------------------------------------- 5. Report
trend_word = "grew" if growth > 1 else ("fell" if growth < -1 else "was flat")
yr_tbl = pd.DataFrame({
    "Year": [str(y) + (f" ({lfl_label} only)" if y == y1 and last_month < 12 else "") for y in yr.index],
    "Days": yr["days"].map("{:,}".format),
    "Total crossings": yr["total"].map("{:,.0f}".format),
    f"Avg/day ({lfl_label})": yr["lfl"].map("{:,.0f}".format),
    "Change vs prior year": yr["yoy"].map(lambda v: "-" if np.isnan(v) else f"{v:+.1f}%"),
})
if abs(swing) >= 5:
    e1 = (f"On weekdays the **{am_side} sidewalk carries {max(west_am, 100 - west_am):.0f}% of the "
          f"morning peak** (7 to 10 AM) and the **{pm_side} sidewalk carries "
          f"{max(west_pm, 100 - west_pm):.0f}% of the evening peak** (4 to 7 PM): the West share "
          f"moves {abs(swing):.0f} points between the two. "
          + ("The bridge works as a tidal commute corridor: one sidewalk takes the inbound "
             "morning flow and the other the return flow, so each side is near its busiest for "
             "only half the day." if am_side != pm_side else
             "The same sidewalk leads in both peaks, but its lead changes sharply through the day."))
else:
    e1 = (f"The West sidewalk carries {west_am:.0f}% of the weekday morning peak and {west_pm:.0f}% "
          f"of the evening peak, a shift of only {abs(swing):.0f} points, so the two sidewalks "
          f"share the commute fairly evenly through the day.")
e1 += (f" Across years the West share went from {west_year.iloc[0]:.1f}% in {y0} to "
       f"{west_year.iloc[-1]:.1f}% in {y1}"
       + (", a drift worth checking against sensor calibration or path changes." if abs(west_year.iloc[-1] - west_year.iloc[0]) >= 2
          else ", so the split is stable year to year."))
e1_action = ("Schedule sidewalk maintenance and closures on the West side in the "
             + ("afternoon" if am_side == "West" else "morning") + " and on the East side in the "
             + ("morning" if am_side == "West" else "afternoon")
             + ", and size any widening or signage work for one-directional peak load."
             if am_side != pm_side and abs(swing) >= 5 else
             "Either sidewalk can absorb diverted traffic during maintenance at similar cost.")
lead = "weekend" if g_we > g_wd else "weekday"
DAYNAME = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
season_lead = ("Seasonality is much stronger for leisure than for commuting" if sr_we > sr_wd * 1.15 else
               ("Commuting is more seasonal than leisure riding" if sr_wd > sr_we * 1.15 else
                "Weekday and weekend riding swing with the seasons by a similar amount"))
if min(g_wd, g_we) >= 0:
    lead_txt = f"**{lead} riding is leading the growth**"
elif max(g_wd, g_we) <= 0:
    lead_txt = f"**{'weekday' if g_wd < g_we else 'weekend'} riding is driving the decline**"
else:
    lead_txt = f"**{lead} riding is growing while the other is shrinking**"
shoulder = max(by_dow[0], by_dow[4]) / midweek
b_interp = ("the mid-week bulge is the hybrid-work signature; plan disruptive work for "
            f"{DAYNAME[quietest]}s, and Mondays or Fridays when a weekday is unavoidable."
            if shoulder < 0.97 and quietest >= 5 else
            f"demand is close to flat across the working week, so no weekday is a cheap day for "
            f"disruptive work; schedule it on {DAYNAME[quietest]}s.")
a_interp = ("this is first a commuter facility; capacity, maintenance and safety planning should be "
            "built around the working week." if wd > we * 1.2 else
            "weekday and weekend demand are of similar size, so leisure riding matters as much as "
            "commuting in capacity and safety planning.")
e2 = (f"{season_lead}: summer (Jun to Aug) weekend "
      f"days carry **{sr_we:.1f}x** their winter (Dec to Feb) level, against **{sr_wd:.1f}x** for "
      f"weekdays. Volume peaks in {MONTHS[peak_month - 1]} and bottoms out in {MONTHS[low_month - 1]}. "
      f"On a like-for-like basis ({lfl_label}), weekday traffic changed {g_wd:+.1f}% from {y0} to {y1} "
      f"and weekend traffic {g_we:+.1f}%, so {lead_txt}; weekend "
      f"days now run at {ratio_year.iloc[-1]:.0f}% of a weekday, versus {ratio_year.iloc[0]:.0f}% in {y0}.")

REPORT_MD = f"""# Fremont Bridge Bicycle and Scooter Counter: Insights Report

**Data:** hourly crossings, {idx.min():%b %d, %Y} to {TRAIN_END:%b %d, %Y} ({len(raw):,} rows; file {os.path.basename(CSV_PATH)}). **Insight window:** {span}{f" ({y1} covers {lfl_label} only)" if last_month < 12 else ""}.

## 1. Missing-value audit and imputation

{md_table(audit)}

Nothing is dropped; every gap is filled so the series stays continuous for trend and forecast work, and every filled value is flagged `is_imputed = 1`.

- **Number cleaning.** Counts of 1,000 or more arrive as text such as "1,071". Commas are stripped and all crossing counts are cast to float.
- **Spring-forward gaps: impute 0.** The 2:00 AM hour on the second Sunday of March does not exist on the clock, so nobody could cross in it. Zero is the true value, not an estimate.
- **Sensor-outage hours: median by (day of week, hour, month).** Traffic depends on all three, so the median of the same weekday, hour and month over the full history is the most faithful fill, and the median is not pulled up by event-day spikes.
- **Multi-day hardware outages: median by (day of week, month).** Runs of {MIN_ZERO_RUN}+ whole days recording exactly 0 are sensor failures, not empty bridges. Found: {streak_txt}. Left in place, they would understate the month and corrupt any model that learns from last week's values.

## 2. Core insights

**(a) Weekday vs weekend.** An average weekday sees **{wd:,.0f}** crossings against **{we:,.0f}** on a weekend day ({wd / we:.1f}x). Weekdays carry {wd_share:.0f}% of all crossings. *Interpretation:* {a_interp}

**(b) Day of week.** {DAYNAME[busiest]} is the busiest day ({by_dow[busiest]:,.0f}) and {DAYNAME[quietest]} the quietest ({by_dow[quietest]:,.0f}). Tuesday to Thursday average {midweek:,.0f}; Monday runs at {by_dow[0] / midweek * 100:.0f}% and Friday at {by_dow[4] / midweek * 100:.0f}% of that level. *Interpretation:* {b_interp}

**(c) Peak commute hours.** Weekdays have two sharp peaks, at **{hr(am_peak)}** ({prof_wd[am_peak]:,.0f} per hour) and **{hr(pm_peak)}** ({prof_wd[pm_peak]:,.0f} per hour). The 7 to 10 AM and 4 to 7 PM windows hold {commute_share:.0f}% of weekday crossings. Weekends have a single broad peak around {hr(we_peak)} ({prof_we[we_peak]:,.0f} per hour). *Interpretation:* avoid bridge openings, closures and street works in the two commute windows; weekend demand is midday leisure and far more flexible.

**(d) Multi-year trend.** Because {y1} {'covers ' + lfl_label + ' only' if last_month < 12 else 'is complete'}, years are compared on the same months. Average daily crossings {trend_word} {abs(growth):.1f}% from {y0} to {y1}.

{md_table(yr_tbl)}

*Interpretation:* use the like-for-like column, not raw annual totals, when reporting {y1}; a partial year distorts both the annual total and the full-year daily average.

## 3. Two deeper insights

**(e1) Directional sidewalk shift.** {e1} *Action:* {e1_action}

**(e2) Seasonal and weekend recovery dynamics.** {e2} *Action:* weekend and summer programmes (events, scooter and bike-share rebalancing, counts for grant reporting) should use their own seasonal baseline, not the annual average; winter is the window for sensor servicing and deck work.

![Insights overview](insights_overview.png)
"""
with open(os.path.join(OUT_DIR, "Task1_Insights_Report.md"), "w", encoding="utf-8") as fh:
    fh.write(REPORT_MD)

json.dump({
    "span": span, "weekday_avg": wd, "weekend_avg": we, "am_peak": hr(am_peak), "pm_peak": hr(pm_peak),
    "busiest_day": DOW[busiest], "growth_pct": None if np.isnan(growth) else growth,
    "growth_label": f"{y0} to {y1}, {lfl_label}",
    "by_dow": {DOW[k]: float(v) for k, v in by_dow.items()},
    "hourly_weekday": [float(v) for v in prof_wd.reindex(range(24)).fillna(0)],
    "hourly_weekend": [float(v) for v in prof_we.reindex(range(24)).fillna(0)],
    "west_share_hour": [float(v) for v in west_share_hr.reindex(range(24)).fillna(50)],
    "monthly": {d.strftime("%Y-%m"): float(v) for d, v in mt.items()},
}, open(os.path.join(OUT_DIR, "insights_tables.json"), "w"))
print("Task 1 done: Task1_Insights_Report.md, insights_overview.png, missing_value_audit.csv")
