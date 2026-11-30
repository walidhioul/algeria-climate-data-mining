"""
Step 8 - PREPROCESSING and FEATURE ENGINEERING (corrected version)

Input  : era5land_algeria_fixed.nc  (produced by 8a_fix_period.py: the raw download in which the
         defective period 2022-09 .. 2024-02 was replaced by values rebuilt from the hourly ERA5-Land product)
         era5land_algeria.nc        (untouched raw download, only used for the repair-validation plot)
         dz.json                    (Algeria border, GeoJSON) - REQUIRED, the script stops without it
Output : folder data/processed (see the list printed at the end)

ORDER OF THE OPERATIONS (each step only uses information that is available at that point):
    0. Integrity checks of the raw file (grid, time axis, duplicates, units, expver)
    1. Inventory of missing / anomalous observations BEFORE any modification -> missing_data_report.csv
       and a hard stop if the defective period is still present (no silent repair of any kind)
    2. Spatial aggregation (4x4 block means, land cells only)
    3. Algeria mask (border polygon) + land-fraction filter, with an explicit cell-filtering report
    4. Unit conversion to readable units (done before any statistic so that all statistics are interpretable)
    5. Supervised rows: target = t2m of the NEXT month, same cell (no statistic involved yet)
    6. Chronological 80/20 split on TARGET dates with one global cutoff for all cells
       ---- everything below is FITTED ON THE TRAINING ROWS ONLY and then applied to the test rows ----
    7. Feature diagnostics (std, CV, zeros, skewness, IQR outliers)
    8. Correlation analysis + removal of the lower-variability variable of each strongly correlated pair
    9. Skew correction (signed log, scale fitted on train) of the skewed retained features
   10. Feature scaling (StandardScaler fitted on train)
   11. Discretisation of the target into 3 classes (edges from the training targets) + class analysis
   12. Baselines evaluated on the TEST rows only
   13. Clustering dataset (one row per cell and year), built from the same repaired data
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

# ----------------------------- settings -----------------------------------
FILE = "era5land_algeria_fixed.nc"       # repaired file (8a_fix_period.py)
FILE_ORIGINAL = "era5land_algeria.nc"    # raw download, never modified
BORDER_FILE = "dz.json"                  # Algeria GeoJSON (simplemaps), REQUIRED
OUT_DIR = "data/processed"
PLOT_DIR = f"{OUT_DIR}/plots"

AGG = 4                                  # spatial aggregation factor required by the brief
MIN_LAND_FRACTION = 0.5                  # a 4x4 block needs >= 50% land cells to be kept

TRAIN_FRACTION = 0.80                    # chronological split on the target months
GAP_MONTHS = 0                           # see the justification in the report: not needed (features = month t only)

CORR_METHOD = "spearman"                 # rank correlation: robust to the skewed / zero-inflated variables
CORR_THRESHOLD = 0.90                    # |rho| >= threshold -> strongly correlated pair
SKEW_THRESHOLD = 1.0                     # |skewness| (train) above which the signed log is applied
NEAR_CONSTANT_CV = 1e-3                  # a feature whose CV is below this is reported as near-constant
STD_TIE_TOLERANCE = 1e-3                 # relative difference below which two variabilities are a tie
PRIORITY = ["ssr", "str", "slhf", "tp", "d2m", "sp", "u10", "v10", "sshf", "e", "ro"]   # used ONLY for exact ties

N_CLASSES = 3
CLASS_NAMES = ["cold", "medium", "hot"]
CLASS_METHOD = "equal_width"             # "equal_width" (brief) or "quantile"

ANOMALY_TOLERANCE = 0.25                 # integrity gate: |box mean / same-calendar-month median - 1| > 25 %
GATE_VARS = ["ssr", "str", "sshf"]       # radiative / heat fluxes: very stable from one year to the next
EXCLUDE_PRELIMINARY = False              # True -> drop the ERA5-LandT months (expver 0005) at the end of the series

VARS = ["d2m", "t2m", "slhf", "ssr", "str", "sshf", "ro", "e", "u10", "v10", "sp", "tp"]
FEATURES = ["d2m", "slhf", "ssr", "str", "sshf", "ro", "e", "u10", "v10", "sp", "tp"]  # t2m is the target
ENGINEERED = ["wind_speed", "month_sin", "month_cos"]    # extracted features (no fitted parameter -> no leakage)
UNITS = {"d2m": "degC", "t2m": "degC", "slhf": "W/m2", "ssr": "W/m2", "str": "W/m2", "sshf": "W/m2",
         "ro": "mm/day", "e": "mm/day", "u10": "m/s", "v10": "m/s", "sp": "hPa", "tp": "mm/day"}
ID_COLS = ["cell_id", "latitude", "longitude", "time", "target_time"]

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)


def fail(message):
    raise RuntimeError(message)


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


# ============================================================================
# 0. LOAD + INTEGRITY CHECKS
# ============================================================================
def load_dataset(path):
    if not os.path.exists(path):
        fail(f"'{path}' not found. Run 8a_fix_period.py first (see its docstring): this script never "
             f"works on the unrepaired file.")
    ds = xr.open_dataset(path).load()
    missing_vars = [v for v in VARS if v not in ds.data_vars]
    if missing_vars:
        fail(f"Variables missing from the file: {missing_vars}")
    for v in VARS:
        if ds[v].dims != ("valid_time", "latitude", "longitude"):
            fail(f"Unexpected dimensions for {v}: {ds[v].dims}")
    if not (np.diff(ds["latitude"].values) < 0).all():
        fail("Latitude is not strictly descending: the edge-trimming logic below assumes it is.")
    times = pd.DatetimeIndex(ds["valid_time"].values)
    if times.duplicated().any():
        fail(f"Duplicate timestamps: {list(times[times.duplicated()].strftime('%Y-%m'))}")
    if not times.is_monotonic_increasing:
        fail("Time axis is not sorted")
    expected = pd.date_range(times.min(), times.max(), freq="MS")
    if not times.equals(expected):
        fail(f"Time axis is not monthly-continuous. Missing: {list(expected.difference(times).strftime('%Y-%m'))}")
    if "expver" in ds.coords:
        expver = pd.Series(ds["expver"].values.astype(str), index=times)
    else:
        expver = pd.Series("unknown", index=times)
    return ds, times, expver


section("0. Load + integrity checks")
ds, times, expver = load_dataset(FILE)
print(f"{FILE}: {dict(ds.sizes)}, {times.min():%Y-%m} -> {times.max():%Y-%m}, no duplicate, continuous monthly axis")
print("expver:", expver.value_counts().to_dict(),
      "| 0005 = preliminary ERA5-LandT, kept and flagged (EXCLUDE_PRELIMINARY =", EXCLUDE_PRELIMINARY, ")")
print("units in file:", {v: ds[v].attrs.get("units") for v in VARS})
repair_window = ds.attrs.get("era5_repair_window")
print("repair window recorded in the file:", repair_window or "none")

# static land mask (a sea cell is NaN in every month)
land_static = ds["t2m"].notnull().any("valid_time")
n_land = int(land_static.sum())

# ============================================================================
# 1. INVENTORY OF MISSING / ANOMALOUS OBSERVATIONS (before any modification)
# ============================================================================
section("1. Missing / anomalous observations")


def months_str(idx, limit=24):
    s = [f"{t:%Y-%m}" for t in idx]
    return ";".join(s[:limit]) + (f";...(+{len(s) - limit})" if len(s) > limit else "")


def build_missing_report(ds, times, expver):
    rows = []
    total = n_land * len(times)
    for v in VARS:
        share = ((ds[v].isnull() & land_static).sum(("latitude", "longitude")).values / n_land)
        share = pd.Series(share, index=times)
        complete = share[share >= 1.0]
        partial = share[(share > 0) & (share < 1.0)]
        for kind, sel in (("NaN_complete_month", complete), ("NaN_partial_month", partial)):
            n_obs = int(round((sel * n_land).sum()))
            rows.append(dict(variable=v, kind=kind, n_months=len(sel), n_obs=n_obs, pct_obs=100 * n_obs / total,
                             first_date=f"{sel.index.min():%Y-%m}" if len(sel) else "",
                             last_date=f"{sel.index.max():%Y-%m}" if len(sel) else "",
                             detail=months_str(sel.index)))
    # anomalous months (integrity gate) -----------------------------------
    box = pd.DataFrame({v: ds[v].mean(("latitude", "longitude")).values for v in GATE_VARS}, index=times)
    rel = pd.DataFrame(index=times, columns=GATE_VARS, dtype=float)
    for m in range(1, 13):
        sub = box[box.index.month == m]
        for t in sub.index:
            rel.loc[t] = box.loc[t] / sub.drop(t).median() - 1.0
    deviating = rel.abs() > ANOMALY_TOLERANCE
    flagged = deviating.index[deviating.sum(axis=1) >= 2]
    for v in GATE_VARS:
        sel = deviating.index[deviating[v]]
        n_obs = len(sel) * n_land
        rows.append(dict(variable=v, kind="anomalous_month", n_months=len(sel), n_obs=n_obs,
                         pct_obs=100 * n_obs / total,
                         first_date=f"{sel.min():%Y-%m}" if len(sel) else "",
                         last_date=f"{sel.max():%Y-%m}" if len(sel) else "",
                         detail=f"box mean deviates > {int(ANOMALY_TOLERANCE * 100)}% from the same calendar month; "
                                + months_str(sel)))
    prelim = expver[expver != "0001"]
    rows.append(dict(variable="ALL", kind="preliminary_expver_not_0001", n_months=len(prelim),
                     n_obs=len(prelim) * n_land, pct_obs=100 * len(prelim) / len(times),
                     first_date=f"{prelim.index.min():%Y-%m}" if len(prelim) else "",
                     last_date=f"{prelim.index.max():%Y-%m}" if len(prelim) else "",
                     detail=months_str(prelim.index)))
    return pd.DataFrame(rows), rel, flagged, share


missing_report, rel_dev, flagged_months, _ = build_missing_report(ds, times, expver)
missing_report.round(4).to_csv(f"{OUT_DIR}/missing_data_report.csv", index=False)
print(missing_report[["variable", "kind", "n_months", "n_obs", "pct_obs", "first_date", "last_date"]]
      .round(3).to_string(index=False))

# overview plot (always written, also when the gate stops the script)
nan_share = pd.DataFrame({v: ((ds[v].isnull() & land_static).sum(("latitude", "longitude")).values / n_land)
                          for v in VARS}, index=times).T
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
im = axes[0].imshow(nan_share.values, aspect="auto", vmin=0, vmax=1, cmap="Reds",
                    extent=[0, len(times), len(VARS), 0])
axes[0].set_yticks(np.arange(len(VARS)) + 0.5)
axes[0].set_yticklabels(VARS)
axes[0].set_title("Share of land cells with NaN, per variable and month (0 = complete)")
fig.colorbar(im, ax=axes[0], fraction=0.02)
for v in GATE_VARS:
    axes[1].plot(rel_dev.index, 100 * rel_dev[v], lw=1, label=v)
axes[1].axhline(100 * ANOMALY_TOLERANCE, color="k", ls="--", lw=0.8)
axes[1].axhline(-100 * ANOMALY_TOLERANCE, color="k", ls="--", lw=0.8)
for t in flagged_months:
    axes[1].axvspan(t, t + pd.DateOffset(months=1), color="red", alpha=0.25)
axes[1].set_title("Integrity gate: deviation of the monthly box mean from the same calendar month (%)")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/missing_data_overview.png", dpi=130)
plt.close(fig)

if len(flagged_months):
    fail(f"{len(flagged_months)} anomalous months are still present ({months_str(flagged_months)}). "
         f"Run 8a_fix_period.py and use its output file. Nothing is imputed here.")
complete_missing = missing_report[missing_report["kind"] == "NaN_complete_month"]
if complete_missing["n_months"].sum() > 0 or \
        missing_report[missing_report["kind"] == "NaN_partial_month"]["n_months"].sum() > 0:
    fail("NaN values found over land cells (see missing_data_report.csv). Nothing is imputed or dropped silently.")
print("-> no NaN over land cells, no anomalous month: the file is consistent.")

if EXCLUDE_PRELIMINARY:
    keep_t = expver == "0001"
    last_ok = keep_t[keep_t].index.max()
    ds = ds.isel(valid_time=np.where(pd.DatetimeIndex(ds["valid_time"].values) <= last_ok)[0])
    times = pd.DatetimeIndex(ds["valid_time"].values)
    print(f"Preliminary months excluded: series now ends {times.max():%Y-%m}")

# repair-validation plot (original vs fixed), only if the original file is available
if os.path.exists(FILE_ORIGINAL) and os.path.abspath(FILE_ORIGINAL) != os.path.abspath(FILE):
    orig = xr.open_dataset(FILE_ORIGINAL)
    acc = ["slhf", "ssr", "str", "sshf", "e", "tp", "ro"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax, v in zip(axes.ravel(), acc):
        ax.plot(pd.DatetimeIndex(orig["valid_time"].values), orig[v].mean(("latitude", "longitude")).values,
                lw=1, label="original download")
        ax.plot(times, ds[v].mean(("latitude", "longitude")).values, lw=1, label="repaired file")
        ax.set_title(f"{v} - box mean (raw units)")
        ax.grid(alpha=0.3)
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/repair_validation.png", dpi=130)
    plt.close(fig)
    orig.close()

# ============================================================================
# 2. SPATIAL AGGREGATION  (+ trimming check)
# ============================================================================
section("2. Spatial aggregation x%d" % AGG)


def load_border(path):
    if not os.path.exists(path):
        fail(f"Border file '{path}' not found. Without it neighbouring countries (Morocco, Tunisia, Libya, "
             f"Niger, Mali, Mauritania) would be kept as 'Algeria'. Put dz.json next to this script.")
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    polys = []

    def collect(obj):
        t = obj.get("type")
        if t == "FeatureCollection":
            for ft in obj["features"]:
                collect(ft)
        elif t == "Feature":
            collect(obj["geometry"])
        elif t == "GeometryCollection":
            for g in obj["geometries"]:
                collect(g)
        elif t == "Polygon":
            polys.append(obj["coordinates"])
        elif t == "MultiPolygon":
            polys.extend(obj["coordinates"])
        else:
            fail(f"Unsupported geometry type: {t}")

    collect(gj)
    if not polys:
        fail("No polygon found in the border file")
    return polys


def points_inside(polys, lon, lat):
    """True where the point is inside one of the polygons (exterior ring) and not inside one of its holes."""
    pts = np.column_stack([np.ravel(lon), np.ravel(lat)])
    inside = np.zeros(len(pts), dtype=bool)
    for poly in polys:
        m = Path(np.asarray(poly[0])[:, :2]).contains_points(pts)
        for hole in poly[1:]:
            m &= ~Path(np.asarray(hole)[:, :2]).contains_points(pts)
        inside |= m
    return inside.reshape(np.shape(lon))


polys = load_border(BORDER_FILE)

# the grid size is made a multiple of AGG by dropping the first (north / west) rows and columns
n_drop_lat = ds.sizes["latitude"] % AGG
n_drop_lon = ds.sizes["longitude"] % AGG
lon_f, lat_f = np.meshgrid(ds["longitude"].values, ds["latitude"].values)
dropped = np.zeros(lat_f.shape, dtype=bool)
dropped[:n_drop_lat, :] = True
dropped[:, :n_drop_lon] = True
lost = dropped & land_static.values & points_inside(polys, lon_f, lat_f)
if lost.any():
    fail(f"{int(lost.sum())} land cells inside Algeria would be dropped by the edge trimming")
print(f"Trimmed {n_drop_lat} northern rows (lat {ds['latitude'].values[0]:.1f}..{ds['latitude'].values[max(n_drop_lat - 1, 0)]:.1f}) "
      f"and {n_drop_lon} western columns: 0 land cells inside Algeria are lost.")

expver_series = expver.copy()
ds = ds.drop_vars([v for v in ("expver", "number") if v in ds.coords])
ds_t = ds.isel(latitude=slice(n_drop_lat, None), longitude=slice(n_drop_lon, None))
land_t = land_static.isel(latitude=slice(n_drop_lat, None), longitude=slice(n_drop_lon, None))
land_fraction = land_t.astype("float32").coarsen(latitude=AGG, longitude=AGG).mean()
coarse = ds_t.coarsen(latitude=AGG, longitude=AGG).mean()      # NaN (sea) cells are skipped by the mean
print("Aggregated grid:", dict(coarse.sizes))

# ============================================================================
# 3. ALGERIA MASK + CELL FILTERING REPORT
# ============================================================================
section("3. Algeria mask and cell filtering")
lon2d, lat2d = np.meshgrid(coarse["longitude"].values, coarse["latitude"].values)
inside = points_inside(polys, lon2d, lat2d)
lf = land_fraction.values
land_any = lf > 0
rows = [("cells in the aggregated box", lat2d.size),
        ("cells with some land (any country)", int(land_any.sum())),
        ("cells whose centre is inside the Algeria polygon", int(inside.sum()))]
for thr in (0.25, 0.5, 0.75, 1.0):
    rows.append((f"  inside Algeria and land fraction >= {thr:.2f}", int((inside & (lf >= thr)).sum())))
keep = inside & (lf >= MIN_LAND_FRACTION)
n_inside = int(inside.sum())
rows += [("RETAINED (inside Algeria and land fraction >= %.2f)" % MIN_LAND_FRACTION, int(keep.sum())),
         ("removed: inside Algeria but land fraction < %.2f (coastal / border blocks)" % MIN_LAND_FRACTION,
          int((inside & (lf < MIN_LAND_FRACTION)).sum())),
         ("removed because of remaining NaN values", 0)]
cell_report = pd.DataFrame(rows, columns=["criterion", "n_cells"])
cell_report["pct_of_inside_algeria"] = (100 * cell_report["n_cells"] / n_inside).round(2)
cell_report.to_csv(f"{OUT_DIR}/cell_filtering_report.csv", index=False)
print(cell_report.to_string(index=False))
print(f"-> initial candidate cells (centre inside Algeria): {n_inside}, retained: {int(keep.sum())} "
      f"({100 * keep.sum() / n_inside:.1f}%), removed: {n_inside - int(keep.sum())}")
if keep.sum() == 0:
    fail("No cell retained")

# ============================================================================
# 4. READABLE UNITS  (monthly product 'monthly_averaged_reanalysis': accumulations are PER DAY)
# ============================================================================
section("4. Unit conversion")
coarse["t2m"] = coarse["t2m"] - 273.15            # K -> degC (instantaneous variable, monthly mean)
coarse["d2m"] = coarse["d2m"] - 273.15
for v in ("slhf", "ssr", "str", "sshf"):
    coarse[v] = coarse[v] / 86400.0               # J/m2 per day -> W/m2 (mean daily accumulation / 86400 s)
for v in ("ro", "e", "tp"):
    coarse[v] = coarse[v] * 1000.0                # m of water per day -> mm/day
coarse["sp"] = coarse["sp"] / 100.0               # Pa -> hPa
print("Converted:", UNITS)

# ============================================================================
# 5. LONG TABLE (kept cells only; nothing is dropped silently)
# ============================================================================
section("5. Long table")
keep_df = xr.DataArray(keep, coords=[coarse["latitude"], coarse["longitude"]],
                       dims=["latitude", "longitude"]).to_dataframe(name="keep").reset_index()
df = coarse[VARS].to_dataframe().reset_index().rename(columns={"valid_time": "time"})
df = df.merge(keep_df, on=["latitude", "longitude"])
df = df[df["keep"]].drop(columns="keep")
nan_cells = df[df[VARS].isna().any(axis=1)][["latitude", "longitude"]].drop_duplicates()
if len(nan_cells):
    nan_cells.to_csv(f"{OUT_DIR}/cells_with_nan.csv", index=False)
    fail(f"{len(nan_cells)} retained cells contain NaN (listed in cells_with_nan.csv). Not removed silently.")
df["cell_id"] = df.groupby(["latitude", "longitude"]).ngroup()
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month
df["expver"] = df["time"].map(expver_series)
if repair_window:
    w0, w1 = [pd.Timestamp(x) for x in repair_window.split("/")]
    df["rebuilt"] = (df["time"] >= w0) & (df["time"] <= w1)
else:
    df["rebuilt"] = False
df = df.sort_values(["cell_id", "time"]).reset_index(drop=True)
per_cell = df.groupby("cell_id").size()
assert per_cell.nunique() == 1 and per_cell.iloc[0] == len(times), "panel is not rectangular"
assert not df.duplicated(["cell_id", "time"]).any(), "duplicate (cell, time)"
print(f"Long table: {len(df)} rows = {df['cell_id'].nunique()} cells x {df['time'].nunique()} months, no NaN")

cells = df[["cell_id", "latitude", "longitude"]].drop_duplicates().sort_values("cell_id")
cells.to_csv(f"{OUT_DIR}/cells.csv", index=False)
df.to_csv(f"{OUT_DIR}/era5_dz_aggregated.csv", index=False)

# ============================================================================
# 6. SUPERVISED ROWS + CHRONOLOGICAL SPLIT ON THE TARGET DATES
# ============================================================================
section("6. Supervised rows and chronological split")
g = df.groupby("cell_id")
df["target_t2m"] = g["t2m"].shift(-1)          # t2m of the NEXT month, same cell
df["target_time"] = g["time"].shift(-1)
df["target_expver"] = g["expver"].shift(-1)
sup = df.dropna(subset=["target_t2m"]).copy()  # the last month of every cell has no target
gap = ((sup["target_time"].dt.year * 12 + sup["target_time"].dt.month)
       - (sup["time"].dt.year * 12 + sup["time"].dt.month))
assert (gap == 1).all(), "target is not the next consecutive month"
sup = sup.rename(columns={"t2m": "t2m_now"})   # kept ONLY for baselines, it is NOT a feature

# extracted features: deterministic row-wise transformations of month-t information (no fitted parameter)
sup["wind_speed"] = np.sqrt(sup["u10"] ** 2 + sup["v10"] ** 2)       # magnitude of the monthly-mean wind vector
sup["month_sin"] = np.sin(2 * np.pi * sup["month"] / 12)
sup["month_cos"] = np.cos(2 * np.pi * sup["month"] / 12)

target_months = pd.DatetimeIndex(sorted(sup["target_time"].unique()))
n_train_months = int(len(target_months) * TRAIN_FRACTION)
train_end_target = target_months[n_train_months - 1]
test_start_feature = train_end_target + pd.DateOffset(months=GAP_MONTHS)
train_mask = sup["target_time"] <= train_end_target
test_mask = sup["time"] >= test_start_feature
assert not (train_mask & test_mask).any(), "a row is both train and test"
sup["split"] = np.where(train_mask, "train", np.where(test_mask, "test", "gap"))
sup = sup.sort_values(["time", "cell_id"]).reset_index(drop=True)

train_idx = sup["split"] == "train"
test_idx = sup["split"] == "test"
n_tr, n_te = int(train_idx.sum()), int(test_idx.sum())
share_tr = n_tr / (n_tr + n_te)
split_rows = []
for name, part in (("train", sup[train_idx]), ("test", sup[test_idx])):
    split_rows.append(dict(split=name, n_rows=len(part), pct=100 * len(part) / (n_tr + n_te),
                           n_target_months=part["target_time"].nunique(),
                           first_feature=f"{part['time'].min():%Y-%m}", last_feature=f"{part['time'].max():%Y-%m}",
                           first_target=f"{part['target_time'].min():%Y-%m}",
                           last_target=f"{part['target_time'].max():%Y-%m}"))
split_report = pd.DataFrame(split_rows)
split_report.round(2).to_csv(f"{OUT_DIR}/split_report.csv", index=False)
print(split_report.round(2).to_string(index=False))
print(f"Rows dropped by the gap: {int((sup['split'] == 'gap').sum())} (GAP_MONTHS = {GAP_MONTHS})")

# validity checks
tr, te = sup[train_idx], sup[test_idx]
assert tr["target_time"].max() < te["target_time"].min(), "train targets overlap test targets"
assert tr["time"].max() < te["time"].min(), "train feature dates are not strictly before the test feature dates"
assert set(tr["target_time"]).isdisjoint(set(te["target_time"])), "a target month is in both sets"
assert abs(share_tr - TRAIN_FRACTION) <= 1.0 / len(target_months) + 1e-9, "wrong train proportion"
print(f"Split is chronologically valid: {share_tr:.1%} train / {1 - share_tr:.1%} test "
      f"(cutoff = last train TARGET month {train_end_target:%Y-%m}, same for every cell)")

# ============================================================================
# 7. FEATURE DIAGNOSTICS (TRAIN ONLY)
# ============================================================================
section("7. Feature diagnostics (train)")


def signed_log(x, c):
    return np.sign(x) * np.log1p(np.abs(x) / c)


def tukey_share(x):
    """Share of points flagged by the 1.5 x IQR rule (assumes a symmetric distribution: descriptive only)."""
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return float(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean())


diag_rows = []
for v in FEATURES:
    x = tr[v].values
    mean = x.mean()
    diag_rows.append(dict(feature=v, unit=UNITS[v], std=x.std(ddof=1),
                          coef_variation=x.std(ddof=1) / abs(mean) if mean != 0 else np.nan,
                          zero_share=float((x == 0).mean()), skew=pd.Series(x).skew(),
                          outliers_IQR_share=tukey_share(x),
                          spearman_with_target=tr[v].corr(tr["target_t2m"], method="spearman")))
diag = pd.DataFrame(diag_rows).set_index("feature")
diag["near_constant"] = diag["coef_variation"].abs() < NEAR_CONSTANT_CV
print(diag.round(4).to_string())
if diag["near_constant"].any():
    print("WARNING near-constant features (CV < %g):" % NEAR_CONSTANT_CV, list(diag.index[diag["near_constant"]]))

# ============================================================================
# 8. CORRELATION ANALYSIS + FEATURE SELECTION (TRAIN ONLY)
# ============================================================================
section("8. Correlation analysis and feature selection (train, %s)" % CORR_METHOD)
assert "t2m" not in FEATURES, "the target must never be a candidate for removal"


def heatmap(mat, title, path):
    n = len(mat)
    fig, ax = plt.subplots(figsize=(0.75 * n + 3, 0.75 * n + 2))
    im = ax.imshow(mat.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(n))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(mat.index)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


corr = tr[FEATURES].corr(method=CORR_METHOD)
corr_pearson = tr[FEATURES].corr(method="pearson")
corr.round(4).to_csv(f"{OUT_DIR}/correlation_matrix_before.csv")
heatmap(corr, f"{CORR_METHOD.capitalize()} correlation BEFORE selection (train)", f"{PLOT_DIR}/corr_heatmap_before.png")

std_tr = tr[FEATURES].std(ddof=1)
cv_tr = diag["coef_variation"].abs()
pair_rows = []
for i, a in enumerate(FEATURES):
    for b in FEATURES[i + 1:]:
        r = corr.loc[a, b]
        pair_rows.append(dict(variable_1=a, variable_2=b, correlation=r, abs_correlation=abs(r),
                              pearson=corr_pearson.loc[a, b], flagged=abs(r) >= CORR_THRESHOLD))
pairs = pd.DataFrame(pair_rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)
pairs.round(4).to_csv(f"{OUT_DIR}/correlation_analysis.csv", index=False)


def lower_variability(a, b):
    """Return (variable to remove, basis). Same unit -> compare raw std (before any standardisation);
    different units -> raw std is not comparable, so compare the coefficient of variation (scale-free);
    exact tie -> keep the variable with the better PRIORITY rank."""
    if UNITS[a] == UNITS[b]:
        va, vb, basis = std_tr[a], std_tr[b], "std (same unit)"
    else:
        va, vb, basis = cv_tr[a], cv_tr[b], "CV (units differ, raw std not comparable)"
    if abs(va - vb) / max(va, vb) > STD_TIE_TOLERANCE:
        return (a if va < vb else b), basis
    return (a if PRIORITY.index(a) > PRIORITY.index(b) else b), basis + " -> tie, PRIORITY order"


removed, selection_rows = {}, []
for _, p in pairs[pairs["flagged"]].iterrows():
    a, b = p["variable_1"], p["variable_2"]
    row = dict(variable_1=a, variable_2=b, correlation=p["correlation"], pearson=p["pearson"],
               std_1=std_tr[a], std_2=std_tr[b], unit_1=UNITS[a], unit_2=UNITS[b], cv_1=cv_tr[a], cv_2=cv_tr[b])
    if a in removed or b in removed:
        row.update(removed_variable="(none)", decision_basis="pair already resolved",
                   note=f"{a if a in removed else b} was removed earlier")
    else:
        rem, basis = lower_variability(a, b)
        removed[rem] = (a if rem == b else b)
        row.update(removed_variable=rem, decision_basis=basis,
                   note=f"{rem} has the lower variability; its information is carried by {removed[rem]}")
    selection_rows.append(row)
selection = pd.DataFrame(selection_rows)
selection.round(5).to_csv(f"{OUT_DIR}/feature_selection_report.csv", index=False)
retained = [v for v in FEATURES if v not in removed]
removed_list = [v for v in FEATURES if v in removed]
print(f"Threshold |{CORR_METHOD} rho| >= {CORR_THRESHOLD}: {len(selection)} flagged pair(s)")
if len(selection):
    print(selection[["variable_1", "variable_2", "correlation", "pearson", "std_1", "std_2",
                     "removed_variable", "decision_basis"]].round(4).to_string(index=False))
print("Retained:", retained)
print("Removed :", removed_list)
corr_after = tr[retained].corr(method=CORR_METHOD)
assert (corr_after.abs().values[np.triu_indices(len(retained), 1)] < CORR_THRESHOLD).all(), \
    "a strongly correlated pair remains after selection"
corr_after.round(4).to_csv(f"{OUT_DIR}/correlation_matrix_after.csv")
heatmap(corr_after, f"{CORR_METHOD.capitalize()} correlation AFTER selection (train)", f"{PLOT_DIR}/corr_heatmap_after.png")
diag["selected"] = [v in retained for v in diag.index]

# extracted features are checked for information only (they are not part of the removal rule)
extra = tr[ENGINEERED + retained].corr(method=CORR_METHOD).loc[ENGINEERED, retained]
strong = [(e, r, round(extra.loc[e, r], 3)) for e in ENGINEERED for r in retained if abs(extra.loc[e, r]) >= CORR_THRESHOLD]
print("Extracted features vs retained features, strong pairs (info):", strong or "none")

# ============================================================================
# 9. SKEW CORRECTION (train-fitted) and 10. SCALING (train-fitted)
# ============================================================================
section("9-10. Skew correction and scaling (fitted on train)")
final_features = retained + ENGINEERED
skew_tr = tr[final_features].skew()
log_scale = {}
for v in final_features:
    if abs(skew_tr[v]) > SKEW_THRESHOLD:
        nz = np.abs(tr[v].values[tr[v].values != 0])
        log_scale[v] = float(np.median(nz)) if len(nz) else 1.0
for v in FEATURES:                                   # diagnostics of the transformation for every skewed candidate
    x = tr[v].values
    if abs(diag.loc[v, "skew"]) > SKEW_THRESHOLD:
        c = float(np.median(np.abs(x[x != 0])))
        y = signed_log(x, c)
        diag.loc[v, "log_scale"] = c
        diag.loc[v, "skew_after_log"] = pd.Series(y).skew()
        diag.loc[v, "outliers_IQR_share_after_log"] = tukey_share(y)
diag["log_applied"] = [v in log_scale for v in diag.index]
diag.round(4).to_csv(f"{OUT_DIR}/feature_diagnostics.csv")
print("Signed log applied to:", {k: round(v, 5) for k, v in log_scale.items()} or "none")


def transform(frame):
    X = frame[final_features].copy()
    for v, c in log_scale.items():
        X[v] = signed_log(X[v].values, c)
    return X


X_train = transform(tr)
X_test = transform(te)
scaler = StandardScaler().fit(X_train)
Z_train = pd.DataFrame(scaler.transform(X_train), columns=final_features, index=tr.index)
Z_test = pd.DataFrame(scaler.transform(X_test), columns=final_features, index=te.index)
assert np.allclose(Z_train.mean(), 0, atol=1e-6) and np.allclose(Z_train.std(ddof=0), 1, atol=1e-6)
assert np.isfinite(Z_test.values).all()
print("Scaled train: mean 0 / std 1 (checked). Test is scaled with the TRAIN parameters.")
print("Skewness of the final features (train):",
      pd.Series({v: pd.Series(X_train[v]).skew() for v in final_features}).round(2).to_dict())

# ============================================================================
# 11. TARGET DISCRETISATION (edges from the TRAINING targets) + CLASS ANALYSIS
# ============================================================================
section("11. Classes")


def class_edges(values, method):
    if method == "equal_width":
        return np.linspace(values.min(), values.max(), N_CLASSES + 1)
    if method == "quantile":
        return np.quantile(values, np.linspace(0, 1, N_CLASSES + 1))
    fail(f"Unknown CLASS_METHOD {method}")


edges = class_edges(tr["target_t2m"].values, CLASS_METHOD)
inner = edges[1:-1]
sup["target_class"] = np.digitize(sup["target_t2m"], inner)     # 0 = cold, 1 = medium, 2 = hot
sup["now_class"] = np.digitize(sup["t2m_now"], inner)           # for the persistence baseline
with open(f"{OUT_DIR}/class_edges.json", "w") as f:
    json.dump({"method": CLASS_METHOD, "fitted_on": "training targets only",
               "train_min": float(tr["target_t2m"].min()), "train_max": float(tr["target_t2m"].max()),
               "edges": [float(e) for e in edges], "class_names": CLASS_NAMES}, f, indent=2)
print(f"Method: {CLASS_METHOD}; edges (degC): {np.round(edges, 2).tolist()}")
tr, te = sup[sup["split"] == "train"], sup[sup["split"] == "test"]

rows = []
for name, part in (("train", tr), ("test", te), ("all (train+test)", pd.concat([tr, te]))):
    counts = part["target_class"].value_counts().reindex(range(N_CLASSES), fill_value=0)
    row = {"scope": name, "n": len(part)}
    for k, cn in enumerate(CLASS_NAMES):
        row[f"{cn}_n"] = int(counts[k])
        row[f"{cn}_pct"] = round(100 * counts[k] / len(part), 2)
    row["imbalance_ratio_max_min"] = round(counts.max() / max(counts.min(), 1), 2)
    rows.append(row)
class_dist = pd.DataFrame(rows)
class_dist.to_csv(f"{OUT_DIR}/class_distribution.csv", index=False)
print(class_dist.to_string(index=False))

by_month = []
for name, part in (("train", tr), ("test", te)):
    tab = (part.assign(m=part["target_time"].dt.month).groupby("m")["target_class"]
           .value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(N_CLASSES), fill_value=0))
    tab.columns = CLASS_NAMES
    tab.insert(0, "split", name)
    by_month.append((100 * tab.drop(columns="split")).round(1).assign(split=name).reset_index())
pd.concat(by_month).to_csv(f"{OUT_DIR}/class_distribution_by_month.csv", index=False)

alt = []                                      # what the OTHER method would give (information for the report)
for method in ("equal_width", "quantile"):
    e = class_edges(tr["target_t2m"].values, method)
    for name, part in (("train", tr), ("test", te)):
        c = np.digitize(part["target_t2m"], e[1:-1])
        shares = np.bincount(c, minlength=N_CLASSES) / len(c) * 100
        alt.append(dict(method=method, scope=name, edges=np.round(e, 2).tolist(),
                        **{f"{cn}_pct": round(s, 2) for cn, s in zip(CLASS_NAMES, shares)}))
pd.DataFrame(alt).to_csv(f"{OUT_DIR}/class_method_comparison.csv", index=False)
print(pd.DataFrame(alt).to_string(index=False))

# ============================================================================
# 12. BASELINES - TEST ROWS ONLY (parameters learned on train)
# ============================================================================
section("12. Baselines on the test set")
y_te = te["target_class"].values
major = int(tr["target_class"].value_counts().idxmax())
month_major = (tr.assign(m=tr["target_time"].dt.month).groupby("m")["target_class"]
               .agg(lambda s: s.value_counts().idxmax()))
preds = {"always the most common train class": np.full(len(te), major),
         "persistence (class of the current month)": te["now_class"].values,
         "most common train class of the target calendar month":
             te["target_time"].dt.month.map(month_major).fillna(major).astype(int).values}
base = pd.DataFrame([dict(baseline=k, accuracy=accuracy_score(y_te, p),
                          balanced_accuracy=balanced_accuracy_score(y_te, p),
                          macro_F1=f1_score(y_te, p, average="macro", labels=list(range(N_CLASSES)), zero_division=0))
                     for k, p in preds.items()]).round(4)
base.to_csv(f"{OUT_DIR}/baselines_test.csv", index=False)
print(base.to_string(index=False))
print("Use balanced accuracy / macro-F1 (not only accuracy): the classes are imbalanced.")

# ============================================================================
# SAVE THE SUPERVISED DATASETS
# ============================================================================
section("Saving supervised datasets")
dataset_cols = (["cell_id", "latitude", "longitude", "time", "target_time", "year", "month"]
                + FEATURES + ENGINEERED + ["t2m_now", "target_t2m", "target_class", "now_class",
                                           "expver", "target_expver", "rebuilt", "split"])
sup[dataset_cols].to_csv(f"{OUT_DIR}/supervised_dataset.csv", index=False)       # readable units, all candidates
ready_tail = ["t2m_now", "now_class", "target_t2m", "target_class"]
train_ready = pd.concat([sup.loc[Z_train.index, ID_COLS], Z_train, sup.loc[Z_train.index, ready_tail]], axis=1)
test_ready = pd.concat([sup.loc[Z_test.index, ID_COLS], Z_test, sup.loc[Z_test.index, ready_tail]], axis=1)
train_ready.to_csv(f"{OUT_DIR}/supervised_train.csv", index=False)
test_ready.to_csv(f"{OUT_DIR}/supervised_test.csv", index=False)
with open(f"{OUT_DIR}/selected_features.json", "w") as f:
    json.dump({"correlation_method": CORR_METHOD, "threshold": CORR_THRESHOLD, "fitted_on": "training rows only",
               "retained_from_era5": retained, "removed_from_era5": removed_list,
               "removed_because_of": {k: v for k, v in removed.items()}, "extracted_features": ENGINEERED,
               "model_features": final_features}, f, indent=2)
with open(f"{OUT_DIR}/scaler_params.json", "w") as f:
    json.dump({"fitted_on": "training rows only", "features": final_features,
               "signed_log_scale": log_scale, "mean_after_log": dict(zip(final_features, scaler.mean_.tolist())),
               "scale_after_log": dict(zip(final_features, scaler.scale_.tolist())),
               "note": "x' = sign(x)*log1p(|x|/c) for the features listed in signed_log_scale, then (x'-mean)/scale"},
              f, indent=2)
print(f"supervised_train.csv: {train_ready.shape}, supervised_test.csv: {test_ready.shape}")
print("Model features:", final_features)

# timeline plot
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
cnt = sup[sup["split"].isin(["train", "test"])].groupby(["target_time", "split"]).size().unstack(fill_value=0)
cnt.plot.bar(ax=axes[0], stacked=True, width=1.0, color={"train": "#4c72b0", "test": "#dd8452"})
axes[0].set_title("Rows per TARGET month: chronological split (one global cutoff for every cell)")
axes[0].set_xticks(range(0, len(cnt), 12))
axes[0].set_xticklabels([f"{d:%Y-%m}" for d in cnt.index[::12]], rotation=45)
share_m = (sup[sup["split"].isin(["train", "test"])].groupby("target_time")["target_class"]
           .value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(N_CLASSES), fill_value=0))
for k, cn in enumerate(CLASS_NAMES):
    axes[1].plot(range(len(share_m)), 100 * share_m[k].values, label=cn)
axes[1].axvline(list(share_m.index).index(train_end_target) + 0.5, color="k", ls="--", lw=0.8)
axes[1].set_title("Class shares per target month (edges fitted on train; dashed line = train/test cutoff)")
axes[1].legend()
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/train_test_timeline.png", dpi=130)

#z-scorre normalisation et robust scaller
plt.close(fig)

# ============================================================================
# 13. CLUSTERING DATASET (one instance = one cell in one year)
# ============================================================================
section("13. Clustering dataset")
months_per_year = df.groupby("year")["month"].nunique()
full_years = months_per_year[months_per_year == 12].index
LAST_FULL_YEAR = int(full_years.max())
assert (months_per_year.loc[:LAST_FULL_YEAR] == 12).all(), "an incomplete year lies before the last full year"
d = df[df["year"] <= LAST_FULL_YEAR]
t = d.pivot_table(index=["cell_id", "year"], columns="month", values="t2m")
s = d.pivot_table(index=["cell_id", "year"], columns="month", values="str")
assert t.notna().all().all() and s.notna().all().all(), "incomplete monthly profile"
t.columns = [f"t2m_m{m:02d}" for m in t.columns]
s.columns = [f"str_m{m:02d}" for m in s.columns]
clu = t.join(s)
clu["t2m_mean"] = t.mean(axis=1)
clu["t2m_amp"] = t.max(axis=1) - t.min(axis=1)                       # seasonal amplitude of the year
clu["str_mean"] = s.mean(axis=1)
clu["t2m_anom"] = clu["t2m_mean"] - clu.groupby("cell_id")["t2m_mean"].transform("mean")


def slope_per_decade(column):
    """OLS slope of the annual mean against the year, per cell (unit per decade)."""
    y = clu[column].unstack("year")
    x = y.columns.values.astype(float)
    xc = x - x.mean()
    sl = (y.sub(y.mean(axis=1), axis=0).values @ xc) / (xc ** 2).sum() * 10
    return pd.Series(sl, index=y.index)


clu["t2m_slope"] = clu.index.get_level_values("cell_id").map(slope_per_decade("t2m_mean"))
clu["str_slope"] = clu.index.get_level_values("cell_id").map(slope_per_decade("str_mean"))
clu = clu.reset_index().merge(cells, on="cell_id")
clu.to_csv(f"{OUT_DIR}/clustering_dataset.csv", index=False)
print(f"{len(clu)} instances = {clu['cell_id'].nunique()} cells x {clu['year'].nunique()} years "
      f"({clu['year'].min()}-{clu['year'].max()}), {clu.shape[1] - 4} feature columns")
print("Note: the clustering is unsupervised and uses the whole period; do not feed its labels to the "
      "supervised model without refitting on train only.")
print("\nAll outputs saved in", OUT_DIR, "and", PLOT_DIR)