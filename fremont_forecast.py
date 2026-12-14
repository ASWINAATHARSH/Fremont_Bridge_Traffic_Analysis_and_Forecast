# %% [markdown]
# # Fremont Bridge - Combined Bicycle & Scooter Counter: 7-Day Forecast
# Daily crossings forecast for **Dec 1-7, 2026** using only the `Date` and `Total` columns.
#
# Pipeline: load -> hourly imputation (+ `is_imputed` flag) -> daily totals -> zero-outage repair
# -> feature engineering -> 4-week rolling validation (Seasonal Naive vs Holt-Winters vs SARIMA
# vs HistGradientBoosting) -> final 7-day forecast, comparison table, chart and technical report.

# %%
# ---- Cell 1: Imports & configuration ---------------------------------------------------
import glob
import os
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

IN_NOTEBOOK = "ipykernel" in sys.modules
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use("Agg")                      # headless when run as a script
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

CSV_PATTERN   = "Fremont_Bridge*.csv"          # e.g. Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv
DOWNLOAD_URLS = [
    "https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD",
    "https://data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD",
]
TRAIN_END     = pd.Timestamp("2026-11-30")     # last day of training data
HORIZON       = 7                              # forecast Dec 1 - Dec 7, 2026
N_FOLDS       = 4                              # 4 rolling 7-day validation windows (November 2026)
MIN_ZERO_RUN  = 2                              # >= 2 consecutive zero days = hardware outage
STAT_WINDOW   = 730                            # days of history used by Holt-Winters / SARIMA
RANDOM_STATE  = 42
BASE_DIR      = os.getcwd() if IN_NOTEBOOK else os.path.dirname(os.path.abspath(__file__))
OUT_DIR       = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# %%
# ---- Cell 2: Locate (or download) the dataset -------------------------------------------
def locate_csv() -> str:
    """Use a local Fremont_Bridge*.csv if present, otherwise download it from Seattle Open Data."""
    search_dirs = [os.environ.get("FREMONT_DATA_DIR", BASE_DIR), BASE_DIR, os.getcwd(),
                   os.path.join(BASE_DIR, "data"), "/content"]
    for d in search_dirs:
        hits = sorted(glob.glob(os.path.join(d, CSV_PATTERN)))
        if hits:
            return hits[-1]
    target = os.path.join(BASE_DIR, "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv")
    for url in DOWNLOAD_URLS:
        try:
            print(f"Downloading dataset from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(target, "wb") as f:
                f.write(r.read())
            if os.path.getsize(target) > 10_000:
                return target
        except Exception as e:                                  # try the next mirror
            print(f"  download failed: {e}")
    if IN_NOTEBOOK:
        try:                                                    # Colab: ask for a manual upload
            from google.colab import files
            print("Please upload the Fremont Bridge CSV file:")
            return list(files.upload().keys())[0]
        except ImportError:
            pass
    sys.exit("\nERROR: dataset not found and automatic download failed.\n"
             "Download the CSV (Export -> CSV) from\n"
             "  https://cos-data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k\n"
             f"and put it in this folder:\n  {BASE_DIR}\nthen run again.")

CSV_PATH = locate_csv()
raw = pd.read_csv(CSV_PATH, dtype=str)
print(f"Loaded {len(raw):,} rows from {os.path.basename(CSV_PATH)}")
print("Columns:", list(raw.columns))

# %%
# ---- Cell 3: Keep ONLY Date + Total, clean numeric strings ------------------------------
def pick_columns(df: pd.DataFrame):
    """Return (date_col, total_col). West / East sidewalk columns are never used."""
    cols = list(df.columns)
    date_col = next(c for c in cols if c.strip().lower().startswith("date"))
    not_side = [c for c in cols if c != date_col
                and "west" not in c.lower() and "east" not in c.lower()]
    total_named = [c for c in not_side if "total" in c.lower()]
    if total_named:
        return date_col, total_named[0]
    if len(not_side) == 1:                      # combined column without the word "Total"
        return date_col, not_side[0]
    raise ValueError(f"Could not identify the Total column among {cols}")

DATE_COL, TOTAL_COL = pick_columns(raw)
print(f"Using Date column : '{DATE_COL}'\nUsing Total column: '{TOTAL_COL}'")

df = raw[[DATE_COL, TOTAL_COL]].copy()
df.columns = ["Date", "Total"]
parsed = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
if parsed.isna().mean() > 0.5:                  # different timestamp format -> generic parser
    parsed = pd.to_datetime(df["Date"], errors="coerce")
df["Date"] = parsed
df["Total"] = pd.to_numeric(                    # "1,234" -> 1234.0 ; blanks -> NaN
    df["Total"].str.replace(",", "", regex=False).str.strip(), errors="coerce").astype(float)
df = df.dropna(subset=["Date"])
# Duplicate timestamps (November fall-back hour) are summed; all-NaN stays NaN.
hourly_obs = df.groupby("Date")["Total"].sum(min_count=1).sort_index()
print(f"Observed hourly range: {hourly_obs.index.min()}  ->  {hourly_obs.index.max()}")

# %%
# ---- Cell 4: Hourly imputation + binary is_imputed indicator ----------------------------
last_obs_day = hourly_obs.index.max().normalize()
if last_obs_day < TRAIN_END:
    print(f"WARNING: data ends {last_obs_day.date()}, before {TRAIN_END.date()}. "
          f"Training will end on the last available day instead.")
    TRAIN_END = last_obs_day
FC_START = TRAIN_END + pd.Timedelta(days=1)
FC_DATES = pd.date_range(FC_START, periods=HORIZON, freq="D")

first_ts = hourly_obs.index.min()               # a partial first day is dropped, not imputed
first_day = first_ts if first_ts == first_ts.normalize() else first_ts.normalize() + pd.Timedelta(days=1)
full_idx = pd.date_range(first_day,
                         TRAIN_END + pd.Timedelta(hours=23), freq="h")
hourly = pd.DataFrame({"Total": hourly_obs.reindex(full_idx)})
hourly.index.name = "Date"

# The indicator is created BEFORE any value is filled in.
hourly["is_imputed"] = hourly["Total"].isna().astype(int)

idx = hourly.index
hourly["dow"], hourly["hour"], hourly["month"] = idx.dayofweek, idx.hour, idx.month

# (a) Daylight Saving spring-forward: 2:00 AM on the 2nd Sunday of March never happened -> 0
is_dst_gap = (hourly["Total"].isna() & (idx.month == 3) & (idx.hour == 2)
              & (idx.dayofweek == 6) & (idx.day >= 8) & (idx.day <= 14))
hourly.loc[is_dst_gap, "Total"] = 0.0

# (b) Remaining gaps = sensor outages -> historical median by (Day of Week, Hour, Month),
#     computed from ORIGINAL observations only (fallbacks for combinations never observed).
observed = hourly.loc[hourly["is_imputed"] == 0]
med_dhm = observed.groupby(["dow", "hour", "month"])["Total"].median().rename("m1")
med_dh  = observed.groupby(["dow", "hour"])["Total"].median().rename("m2")
fill = (hourly.join(med_dhm, on=["dow", "hour", "month"]).join(med_dh, on=["dow", "hour"]))
fill_values = fill["m1"].fillna(fill["m2"]).fillna(observed["Total"].median())
is_outage_hr = hourly["Total"].isna()
hourly.loc[is_outage_hr, "Total"] = fill_values[is_outage_hr]

print(f"Hourly rows                : {len(hourly):,}")
print(f"DST 2 AM gaps set to 0     : {int(is_dst_gap.sum())}")
print(f"Outage hours median-imputed: {int(is_outage_hr.sum())}")
assert hourly["Total"].notna().all()

# %%
# ---- Cell 5: Daily totals + multi-day zero-outage detection & imputation ----------------
daily = pd.DataFrame({
    "Total": hourly["Total"].resample("D").sum(),
    "n_imputed_hours": hourly["is_imputed"].resample("D").sum(),
})
daily["is_imputed"] = (daily["n_imputed_hours"] > 0).astype(int)

# Runs of >= MIN_ZERO_RUN consecutive zero-total days = hardware outage recorded as zeros.
is_zero = daily["Total"].eq(0)
run_id = (is_zero != is_zero.shift()).cumsum()
run_len = is_zero.groupby(run_id).transform("size")
zero_outage = is_zero & (run_len >= MIN_ZERO_RUN)

streaks = (daily.index[zero_outage].to_series().groupby(run_id[zero_outage])
           .agg(["min", "max", "size"]))
print(f"Zero-outage streaks detected: {len(streaks)}")
for _, s in streaks.iterrows():
    print(f"  {s['min'].date()} -> {s['max'].date()}  ({s['size']} days)")

daily.loc[zero_outage, "is_imputed"] = 1
daily["dow"], daily["month"] = daily.index.dayofweek, daily.index.month
clean_days = daily.loc[~zero_outage & (daily["n_imputed_hours"] == 0)]
med_dm = clean_days.groupby(["dow", "month"])["Total"].median().rename("m1")
med_d  = clean_days.groupby("dow")["Total"].median().rename("m2")
dfill = daily.join(med_dm, on=["dow", "month"]).join(med_d, on="dow")
daily.loc[zero_outage, "Total"] = dfill["m1"].fillna(dfill["m2"])[zero_outage]
daily = daily[["Total", "is_imputed", "n_imputed_hours"]]

print(f"\nDaily rows: {len(daily):,}  ({daily.index.min().date()} -> {daily.index.max().date()})")
print(f"Days flagged is_imputed = 1: {int(daily['is_imputed'].sum())}")
print("\nLast 21 days of the cleaned daily series:")
print(daily.tail(21).round(0).to_string())

# %%
# ---- Cell 6: Feature engineering ---------------------------------------------------------
LAGS = [7, 14, 21, 28]
FEATURES = (["dow", "month", "dayofyear", "is_imputed"]
            + [f"lag_{l}" for l in LAGS] + ["roll7_mean", "roll28_mean"])

def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Calendar + is_imputed + weekly lags + rolling means.
    Every lag/rolling feature looks back >= 7 days, so a 7-day-ahead forecast never
    sees information from inside the forecast window (no leakage)."""
    f = frame.copy()
    f["dow"], f["month"], f["dayofyear"] = f.index.dayofweek, f.index.month, f.index.dayofyear
    for l in LAGS:
        f[f"lag_{l}"] = f["Total"].shift(l)
    f["roll7_mean"]  = f["Total"].shift(7).rolling(7).mean()
    f["roll28_mean"] = f["Total"].shift(7).rolling(28).mean()
    return f

def extend_future(frame: pd.DataFrame, future_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Append empty future rows (Total = NaN, is_imputed = 0) so features can be built for them."""
    fut = pd.DataFrame({"Total": np.nan, "is_imputed": 0}, index=future_dates)
    return pd.concat([frame[["Total", "is_imputed"]], fut])

print(make_features(daily)[["Total"] + FEATURES].tail(5).round(1).to_string())

# %%
# ---- Cell 7: Model definitions -----------------------------------------------------------
def fc_seasonal_naive(train: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Baseline: same weekday last week (t-7)."""
    return train["Total"].reindex(dates - pd.Timedelta(days=7)).to_numpy()

def fc_holt_winters(train: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    y = train["Total"].iloc[-STAT_WINDOW:].asfreq("D")
    fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=7, initialization_method="estimated").fit()
    return np.clip(fit.forecast(len(dates)).to_numpy(), 0, None)

def fc_sarima(train: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    y = train["Total"].iloc[-STAT_WINDOW:].asfreq("D")
    fit = SARIMAX(y, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.clip(fit.forecast(len(dates)).to_numpy(), 0, None)

def fit_hgb(train: pd.DataFrame) -> HistGradientBoostingRegressor:
    Xy = make_features(train).dropna(subset=FEATURES + ["Total"])
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE)
    return model.fit(Xy[FEATURES], Xy["Total"])

def fc_hgb(train: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    model = fit_hgb(train)
    X_future = make_features(extend_future(train, dates)).loc[dates, FEATURES]
    return np.clip(model.predict(X_future), 0, None)

MODELS = {
    "Seasonal Naive (t-7)": fc_seasonal_naive,
    "Holt-Winters": fc_holt_winters,
    "SARIMA(1,0,1)(0,1,1,7)": fc_sarima,
    "HistGradientBoosting": fc_hgb,
}
BASELINE, FINAL_MODEL = "Seasonal Naive (t-7)", "HistGradientBoosting"

# %%
# ---- Cell 8: 4-week rolling 7-day validation (November 2026) ----------------------------
def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    return {"MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAPE (%)": np.mean(np.abs(err) / np.where(y_true == 0, np.nan, y_true)) * 100}

val_rows = []
for k in range(N_FOLDS, 0, -1):                 # oldest window first
    test_start = TRAIN_END - pd.Timedelta(days=7 * k - 1)
    test_dates = pd.date_range(test_start, periods=7, freq="D")
    train = daily.loc[: test_start - pd.Timedelta(days=1)]
    fold = pd.DataFrame({"Date": test_dates, "fold": N_FOLDS - k + 1,
                         "Actual": daily.loc[test_dates, "Total"].to_numpy(),
                         "is_imputed": daily.loc[test_dates, "is_imputed"].to_numpy()})
    for name, fn in MODELS.items():
        fold[name] = fn(train, test_dates)
    val_rows.append(fold)
    print(f"Fold {N_FOLDS - k + 1}: train <= {train.index.max().date()} | "
          f"test {test_dates[0].date()} -> {test_dates[-1].date()}")
val = pd.concat(val_rows, ignore_index=True)

leaderboard = pd.DataFrame({m: metrics(val["Actual"], val[m]) for m in MODELS}).T
obs_only = val[val["is_imputed"] == 0]          # honest check: score only on truly observed days
leaderboard["MAE (observed days only)"] = [metrics(obs_only["Actual"], obs_only[m])["MAE"]
                                           for m in MODELS]
leaderboard["MAE vs baseline (%)"] = (leaderboard["MAE"] / leaderboard.loc[BASELINE, "MAE"] - 1) * 100
leaderboard = leaderboard.sort_values("MAE")
best_by_mae = leaderboard.index[0]

print(f"\nValidation leaderboard ({len(val)} days, {int(val['is_imputed'].sum())} of them imputed):")
print(leaderboard.round(2).to_string())
print(f"\nLowest validation MAE: {best_by_mae}")
if best_by_mae != FINAL_MODEL:
    print(f"NOTE: {FINAL_MODEL} is used for the final forecast as specified, "
          f"but {best_by_mae} scored a lower MAE on this validation run.")

# %%
# ---- Cell 9: Final model - train through TRAIN_END, forecast the next 7 days -------------
final_forecast = fc_hgb(daily, FC_DATES)
naive_forecast = fc_seasonal_naive(daily, FC_DATES)

comparison = pd.DataFrame({
    "Date": FC_DATES.strftime("%Y-%m-%d"),
    "Weekday": FC_DATES.day_name(),
    "Seasonal Naive Baseline": np.round(naive_forecast).astype(int),
    "Best Model Forecast": np.round(final_forecast).astype(int),
})
comparison["Difference (Model - Naive)"] = (comparison["Best Model Forecast"]
                                            - comparison["Seasonal Naive Baseline"])
print(f"\n7-day forecast | model: {FINAL_MODEL} | trained through {TRAIN_END.date()}\n")
print(comparison.to_string(index=False))
print(f"\nWeek total -> naive: {comparison['Seasonal Naive Baseline'].sum():,} | "
      f"model: {comparison['Best Model Forecast'].sum():,}")

# %%
# ---- Cell 10: Visualization ---------------------------------------------------------------
INK, MUTED, BLUE, ORANGE, RED = "#191919", "#666666", "#257de0", "#f47230", "#dc3c3d"
recent = daily.loc[TRAIN_END - pd.Timedelta(days=62):]
imp = recent[recent["is_imputed"] == 1]

fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(recent.index, recent["Total"], color=MUTED, lw=2, marker="o", ms=3.5,
        label="Actual daily crossings")
ax.scatter(imp.index, imp["Total"], s=90, facecolors="none", edgecolors=RED, lw=2, zorder=5,
           label="is_imputed = 1 (imputed day)")
# connect the last actual to the first forecast point so the lines read as a continuation
last_d, last_v = recent.index[-1], recent["Total"].iloc[-1]
ax.plot([last_d, *FC_DATES], [last_v, *naive_forecast], color=ORANGE, lw=2, ls="--",
        marker="s", ms=5, markevery=slice(1, None), label="Seasonal Naive baseline (t-7)")
ax.plot([last_d, *FC_DATES], [last_v, *final_forecast], color=BLUE, lw=2.5,
        marker="o", ms=6, markevery=slice(1, None), label=f"{FINAL_MODEL} forecast")
ax.axvspan(FC_DATES[0] - pd.Timedelta(hours=12), FC_DATES[-1] + pd.Timedelta(hours=12),
           color=BLUE, alpha=0.06, lw=0)
ax.text(FC_DATES[3], ax.get_ylim()[1], "forecast window", ha="center", va="top",
        fontsize=9, color=MUTED)
ax.set_title(f"Fremont Bridge daily bicycle + scooter crossings - recent actuals and "
             f"{FC_DATES[0]:%b} {FC_DATES[0].day} to {FC_DATES[-1]:%b} {FC_DATES[-1].day}, "
             f"{FC_DATES[-1].year} forecast", loc="left", fontsize=12.5, color=INK, pad=12)
ax.set_ylabel("Crossings per day", color=MUTED)
ax.set_ylim(bottom=0)
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, loc="lower left", fontsize=9.5, labelcolor=INK)
fig.tight_layout()
CHART_PATH = os.path.join(OUT_DIR, "forecast_chart.png")
fig.savefig(CHART_PATH, dpi=150)
if IN_NOTEBOOK:
    plt.show()

# %%
# ---- Cell 11: Save result tables ----------------------------------------------------------
comparison.to_csv(os.path.join(OUT_DIR, "forecast_comparison.csv"), index=False)
leaderboard.round(3).to_csv(os.path.join(OUT_DIR, "validation_leaderboard.csv"))
val.round(1).to_csv(os.path.join(OUT_DIR, "validation_predictions.csv"), index=False)
daily.round(1).to_csv(os.path.join(OUT_DIR, "daily_imputed.csv"), index_label="Date")
hourly[["Total", "is_imputed"]].to_csv(os.path.join(OUT_DIR, "hourly_imputed.csv"),
                                       index_label="Date")

# %%
# ---- Cell 12: Technical report (1-2 pages, every number is computed from this run) --------
def md_table(frame: pd.DataFrame, index: bool = False) -> str:
    """Small Markdown table writer (no extra packages needed)."""
    f = frame.reset_index() if index else frame
    rows = ["| " + " | ".join(str(c) for c in f.columns) + " |",
            "|" + "|".join(["---"] * len(f.columns)) + "|"]
    for r in f.itertuples(index=False):
        rows.append("| " + " | ".join(f"{v:,.2f}" if isinstance(v, float) else
                                      (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
                                      for v in r) + " |")
    return "\n".join(rows)

def thanksgiving(year: int) -> pd.Timestamp:
    """4th Thursday of November."""
    nov = pd.date_range(f"{year}-11-01", f"{year}-11-30", freq="D")
    return nov[nov.dayofweek == 3][3]

n_dst, n_out_hr = int(is_dst_gap.sum()), int(is_outage_hr.sum())
n_zero_days = int(zero_outage.sum())
streak_txt = "; ".join(f"{s['min']:%b %d, %Y} to {s['max']:%b %d, %Y} ({s['size']} days)"
                       for _, s in streaks.iterrows()) or "none found"
lb = leaderboard.round(2).rename_axis("Model")
mae_naive, mae_hgb = leaderboard.loc[BASELINE, "MAE"], leaderboard.loc[FINAL_MODEL, "MAE"]
gain = (1 - mae_hgb / mae_naive) * 100
if best_by_mae == FINAL_MODEL:
    verdict = (f"**{FINAL_MODEL} had the lowest validation MAE** "
               f"({mae_hgb:,.0f} crossings/day vs {mae_naive:,.0f} for Seasonal Naive, "
               f"a {gain:.0f}% reduction) and is used for the final forecast.")
elif gain > 0:
    verdict = (f"{FINAL_MODEL} beat the Seasonal Naive baseline (MAE {mae_hgb:,.0f} vs "
               f"{mae_naive:,.0f}, {gain:.0f}% lower) and is used for the final forecast as "
               f"specified. Note that **{best_by_mae}** scored a slightly lower MAE "
               f"({leaderboard.loc[best_by_mae, 'MAE']:,.0f}) on this validation run.")
else:
    verdict = (f"**Caution:** on this run {FINAL_MODEL} did not beat the Seasonal Naive baseline "
               f"(MAE {mae_hgb:,.0f} vs {mae_naive:,.0f}); the lowest MAE came from "
               f"**{best_by_mae}**. {FINAL_MODEL} is still used for the final forecast as "
               f"specified, so treat the forecast with care.")

# Holiday effect: which forecast days does the baseline copy from Thanksgiving / the day after?
tg = thanksgiving(FC_START.year if FC_START.month == 12 else TRAIN_END.year)
holiday_src = [tg, tg + pd.Timedelta(days=1)]
hol_lines = []
for i, d in enumerate(FC_DATES):
    src = d - pd.Timedelta(days=7)
    if src in holiday_src:
        typical = daily["Total"].reindex([d - pd.Timedelta(days=k) for k in (14, 21, 28)]).mean()
        hol_lines.append((d, src, naive_forecast[i], typical, final_forecast[i]))
if hol_lines:
    parts = [f"{d:%a %b} {d.day} copies {s:%a %b} {s.day} ({nv:,.0f} crossings; the same weekday "
             f"averaged {ty:,.0f} over the three weeks before that) while the model forecasts "
             f"{mv:,.0f}" for d, s, nv, ty, mv in hol_lines]
    dipped = all(nv < 0.9 * ty for _, _, nv, ty, _ in hol_lines)
    gap = sum(ty - nv for _, _, nv, ty, _ in hol_lines)
    closed = sum(mv - nv for _, _, nv, _, mv in hol_lines) / gap * 100 if gap > 0 else 0.0
    holiday_txt = (
        f"Thanksgiving fell on {tg:%A, %b} {tg.day}, so the week the baseline copies from "
        f"({FC_DATES[0] - pd.Timedelta(days=7):%b %d} to {FC_DATES[-1] - pd.Timedelta(days=7):%b %d}) "
        f"contains the holiday. " + "; ".join(parts) + ". ")
    if not dipped:
        holiday_txt += ("The holiday days were not more than 10% below their usual level in this "
                        "data, so the baseline is not distorted much on this run.")
    else:
        holiday_txt += (
            "Seasonal Naive repeats that one-off dip into a normal working week. The gradient "
            "boosting model sees the same t-7 value, but also the t-14, t-21 and t-28 lags, the "
            "28-day rolling mean and the day-of-week/month pattern, which is why it beats the "
            "baseline in validation and moves these days back toward their normal level. ")
        if closed >= 50:
            holiday_txt += (f"On this run it closes {closed:.0f}% of the gap between the holiday "
                            f"value and the normal weekday level.")
        elif closed > 0:
            holiday_txt += (f"**The correction is only partial: it closes {closed:.0f}% of the gap** "
                            f"between the holiday value and the normal weekday level, because t-7 "
                            f"is still its strongest input and it has no holiday feature. Treat "
                            f"the model figures for these days as a lower bound and the three-week "
                            f"weekday averages quoted above as the upper planning figure.")
        else:
            holiday_txt += ("**On this run the model did not correct the dip** on these days; use "
                            "the three-week weekday averages quoted above for planning them.")
else:
    holiday_txt = ("The baseline week does not contain Thanksgiving for this forecast window, "
                   "so no holiday correction applies.")

wk_naive = int(comparison["Seasonal Naive Baseline"].sum())
wk_model = int(comparison["Best Model Forecast"].sum())
val_imp = int(val["is_imputed"].sum())

TECH_REPORT_MD = f"""# Fremont Bridge 7-Day Forecast: Technical Report

**Scope:** daily bicycle + scooter crossings, forecast {FC_DATES[0]:%b} {FC_DATES[0].day} to {FC_DATES[-1]:%b} {FC_DATES[-1].day}, {FC_DATES[-1].year}. **Columns used:** `Date` and `Total` only (West and East sidewalk columns excluded). **Training data:** {daily.index.min():%b %d, %Y} to {TRAIN_END:%b %d, %Y} ({len(daily):,} days). **Source file:** {os.path.basename(CSV_PATH)}.

## 1. Preprocessing and the `is_imputed` indicator

`Total` arrives as text with thousands separators ("1,071"); commas are stripped and the column is cast to float. The series is then placed on a complete hourly index so that every missing hour is explicit. **`is_imputed` is set before any value is filled**: 1 where the original reading was missing or unusable, 0 where it is a valid sensor reading.

- **Daylight Saving spring-forward ({n_dst} hours):** the 2:00 AM hour on the second Sunday of March never existed, so the correct count is 0.
- **Sensor-outage hours ({n_out_hr} hours):** filled with the historical median for the same (day of week, hour, month), taken from original readings only. The median is robust to event-day spikes and respects both the commute profile and the season.
- **Multi-day hardware outages ({n_zero_days} days):** runs of {MIN_ZERO_RUN}+ consecutive days with a total of exactly 0 are recorded failures, not real traffic. Detected: {streak_txt}. Each day is replaced with the (day of week, month) median of clean days and flagged.

At the daily level `is_imputed` = 1 if any hour of the day was imputed or the day belongs to a zero-outage streak: **{int(daily['is_imputed'].sum())} of {len(daily):,} days**. The flag is also a model feature, so the model can learn to trust imputed targets less than measured ones.

## 2. Features, models and validation

Features: `dow`, `month`, `dayofyear`, `is_imputed`, lags t-7, t-14, t-21, t-28, and 7-day and 28-day rolling means shifted by 7 days. Every lag looks back at least 7 days, so all seven forecast days are predicted directly from data available on {TRAIN_END:%b %d} with no leakage and no recursive error build-up.

Four models were compared on four rolling 7-day windows ({val['Date'].min():%b %d} to {val['Date'].max():%b %d, %Y}), each trained only on data before its window. {val_imp} of the {len(val)} validation days are imputed, so MAE on measured days only is shown as a cross-check.

{md_table(lb, index=True)}

{verdict}

## 3. Forecast for {FC_DATES[0]:%b} {FC_DATES[0].day} to {FC_DATES[-1]:%b} {FC_DATES[-1].day}, {FC_DATES[-1].year}

{md_table(comparison)}

Week total: **{wk_model:,}** crossings from the model vs **{wk_naive:,}** from Seasonal Naive ({wk_model - wk_naive:+,}).

{holiday_txt}

## 4. Recommendations

1. **Plan with the model forecast, not last week's counts,** for the week after any holiday; use the weekday rows of the table for staffing, maintenance windows and bridge-opening coordination.
2. **Add a holiday and day-after-holiday flag** (and optionally rain and temperature). The current feature set has no way to know a holiday in advance, which is the largest remaining error source in late November.
3. **Fix the counter monitoring.** Alert when the sensor reports 0 for 6+ daytime hours so outages such as {streaks['min'].iloc[-1].strftime('%b %d') + ' to ' + streaks['max'].iloc[-1].strftime('%b %d, %Y') if len(streaks) else 'multi-day zero runs'} are caught in hours, not days.
4. **Retrain weekly and track error on measured days only,** keeping Seasonal Naive as the benchmark; switch models if it wins two weeks in a row.
"""

with open(os.path.join(OUT_DIR, "Task2_Technical_Report.md"), "w", encoding="utf-8") as fh:
    fh.write(TECH_REPORT_MD)

if IN_NOTEBOOK:
    from IPython.display import Markdown, display
    display(Markdown(TECH_REPORT_MD))
else:
    print(f"\nSaved to {OUT_DIR}:")
    for name in sorted(os.listdir(OUT_DIR)):
        print("  -", name)
