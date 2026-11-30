"""
8a - Recovery of the defective ERA5-Land period (2022-09 .. 2024-02)  -  NEW file, nothing else is modified

WHY
    In era5land_algeria.nc the 7 ACCUMULATED variables (slhf, ssr, str, sshf, ro, e, tp) are about 0.2-0.5 times
    their normal level from 2022-09 to 2024-02 (abrupt start and end, spatially uniform), while the instantaneous
    variables (t2m, d2m, u10, v10, sp) are normal. No value is missing: the values are present but wrong.
    Nothing is imputed, interpolated or rescaled here: the correct values are taken from ERA5-Land itself.

THREE COMMANDS (run them in this order, from the project folder)
    python 8a_fix_period.py recheck
        Downloads the SAME monthly product again for 2022-2024 (7 variables) and compares the defective months
        with your file. If identical, the defect is in the CDS monthly product itself (not in your download).
    python 8a_fix_period.py download
        Downloads the HOURLY ERA5-Land product at 00:00 UTC only (4 small requests). At 00:00 UTC an accumulated
        variable holds the total of the previous 24 h, i.e. one daily total per day.
    python 8a_fix_period.py build [--source hourly|monthly] [--tol 0.002]
        Rebuilds the monthly means, VALIDATES the method on clean months (2022-07, 2022-08, 2024-03, 2024-04)
        where the CDS monthly values are correct, then writes era5land_algeria_fixed.nc.
        Nothing is written if the validation fails.

OUTPUT
    era5land_algeria_fixed.nc          original file with ONLY the 7 variables x 18 months replaced
    data/processed/repair_validation.csv   error of the rebuilt values against the CDS values on clean months
    data/processed/plots/repair_validation_8a.png
    The original file is never modified.
"""
import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ORIGINAL = "era5land_algeria.nc"
FIXED = "era5land_algeria_fixed.nc"
RAW_DIR = "data/raw_hourly"
OUT_DIR = "data/processed"
PLOT_DIR = f"{OUT_DIR}/plots"
RECHECK_FILE = f"{RAW_DIR}/monthly_recheck_2022_2024.nc"

AREA = [38, -9, 19, 12]                     # N, W, S, E - identical to download_era5.py
WINDOW = ("2022-09-01", "2024-02-01")       # defective months (first, last), both included
VALIDATION_MONTHS = ["2022-07-01", "2022-08-01", "2024-03-01", "2024-04-01"]   # clean months next to the window
NEEDED_FIRST, NEEDED_LAST = "2022-07-01", "2024-04-01"       # contiguous months to rebuild (window + validation)
ACC_VARS = ["slhf", "ssr", "str", "sshf", "ro", "e", "tp"]
CDS_NAMES = {"slhf": "surface_latent_heat_flux", "ssr": "surface_net_solar_radiation",
             "str": "surface_net_thermal_radiation", "sshf": "surface_sensible_heat_flux",
             "ro": "runoff", "e": "total_evaporation", "tp": "total_precipitation"}
DAYS = [f"{d:02d}" for d in range(1, 32)]
GATE_VARS = ["ssr", "str", "sshf"]
ANOMALY_TOLERANCE = 0.25


def fail(msg):
    print(f"\nSTOP: {msg}")
    sys.exit(1)


def get_client():
    try:
        import cdsapi
    except ImportError:
        fail("cdsapi is not installed (pip install cdsapi) or ~/.cdsapirc is missing.")
    return cdsapi.Client()


# ------------------------------------------------------------------ recheck
def cmd_recheck(_args):
    os.makedirs(RAW_DIR, exist_ok=True)
    if not os.path.exists(ORIGINAL):
        fail(f"{ORIGINAL} not found")
    if not os.path.exists(RECHECK_FILE):
        request = {"product_type": ["monthly_averaged_reanalysis"],
                   "variable": [CDS_NAMES[v] for v in ACC_VARS],
                   "year": ["2022", "2023", "2024"], "month": [f"{m:02d}" for m in range(1, 13)],
                   "time": ["00:00"], "data_format": "netcdf", "download_format": "unarchived", "area": AREA}
        get_client().retrieve("reanalysis-era5-land-monthly-means", request).download(RECHECK_FILE)
    new = clean(xr.open_dataset(RECHECK_FILE).load())
    old = clean(xr.open_dataset(ORIGINAL).load())
    check_same_grid(old, new)
    months = pd.date_range(*WINDOW, freq="MS")
    print(f"\nMonthly product downloaded again vs your file, {len(months)} defective months:")
    worst = 0.0
    for v in ACC_VARS:
        e = nrmse(new[v].sel(valid_time=months), old[v].sel(valid_time=months))
        worst = max(worst, e)
        print(f"  {v:5s} normalised RMSE = {e:.2e}")
    if worst < 1e-6:
        print("\n-> IDENTICAL: the defect is in the CDS monthly product itself. Re-downloading it cannot fix it.\n"
              "   Next: python 8a_fix_period.py download   then   python 8a_fix_period.py build")
    else:
        print("\n-> DIFFERENT: the new download differs from your file. If it looks normal, use\n"
              "   python 8a_fix_period.py build --source monthly   (it is validated the same way).")


# ------------------------------------------------------------------ download
def cmd_download(_args):
    os.makedirs(RAW_DIR, exist_ok=True)
    plan = [("hourly_2022_07-12.nc", ["2022"], [f"{m:02d}" for m in range(7, 13)], DAYS),
            ("hourly_2023_01-12.nc", ["2023"], [f"{m:02d}" for m in range(1, 13)], DAYS),
            ("hourly_2024_01-04.nc", ["2024"], [f"{m:02d}" for m in range(1, 5)], DAYS),
            ("hourly_2024-05-01.nc", ["2024"], ["05"], ["01"])]    # 00:00 of 2024-05-01 = accumulation of 2024-04-30
    client = get_client()
    for name, years, months, days in plan:
        target = f"{RAW_DIR}/{name}"
        if os.path.exists(target):
            print(f"already downloaded: {target}")
            continue
        request = {"variable": [CDS_NAMES[v] for v in ACC_VARS], "year": years, "month": months, "day": days,
                   "time": ["00:00"], "data_format": "netcdf", "download_format": "unarchived", "area": AREA}
        print(f"requesting {name} ...")
        client.retrieve("reanalysis-era5-land", request).download(target)
    print("\nDone. Next: python 8a_fix_period.py build")


# ------------------------------------------------------------------ helpers
def clean(ds):
    if "time" in ds.dims and "valid_time" not in ds.dims:
        ds = ds.rename({"time": "valid_time"})
    return ds.drop_vars([v for v in ("expver", "number") if v in ds.coords])


def check_same_grid(a, b):
    for c in ("latitude", "longitude"):
        if a[c].shape != b[c].shape or not np.allclose(a[c].values, b[c].values, atol=1e-6):
            fail(f"{c} differs between the original file and the new data: the grids are not identical.")


def nrmse(a, b):
    """Root-mean-square difference over cells valid in both, divided by the RMS of the reference b."""
    d, r = np.asarray(a.values, float), np.asarray(b.values, float)
    if not (np.isnan(d) == np.isnan(r)).all():
        return np.inf                                  # different NaN (sea) pattern
    m = np.isfinite(d)
    return float(np.sqrt(np.mean((d[m] - r[m]) ** 2)) / np.sqrt(np.mean(r[m] ** 2)))


def hourly_monthly_mean(hourly, month_start, shift):
    """Monthly mean of the DAILY accumulations of the month, rebuilt from the 00:00 UTC hourly values.
    The value stamped 00:00 of day D is the accumulation over day D-1, so the N days of the month are covered
    by the stamps (month_start + 1 day) ... (month_start + N days)  [shift = 1, the documented convention].
    shift = 0 (stamps month_start ... month_start + N-1 days) is tested as an alternative."""
    n = month_start.days_in_month
    stamps = pd.date_range(month_start + pd.Timedelta(days=shift), periods=n, freq="D")
    missing = stamps.difference(pd.DatetimeIndex(hourly["valid_time"].values))
    if len(missing):
        fail(f"hourly data missing for {list(missing.strftime('%Y-%m-%d'))[:5]} ... (month {month_start:%Y-%m})")
    sub = hourly[ACC_VARS].sel(valid_time=stamps)
    cnt = sub.notnull().sum("valid_time")
    if bool(((cnt > 0) & (cnt < n)).to_array().any()):
        fail(f"partially missing hourly data in {month_start:%Y-%m}")
    return sub.mean("valid_time", skipna=False)


def load_hourly():
    files = sorted(glob.glob(f"{RAW_DIR}/hourly_*.nc"))
    if not files:
        fail(f"no hourly file in {RAW_DIR}. Run: python 8a_fix_period.py download")
    parts = [clean(xr.open_dataset(f).load()) for f in files]
    hourly = xr.concat(parts, dim="valid_time").sortby("valid_time")
    idx = hourly.get_index("valid_time")
    hourly = hourly.isel(valid_time=~idx.duplicated())
    stamps = pd.DatetimeIndex(hourly["valid_time"].values)
    if (stamps.hour != 0).any():
        fail("hourly data contain times other than 00:00 UTC")
    missing = [v for v in ACC_VARS if v not in hourly.data_vars]
    if missing:
        fail(f"variables missing from the hourly files: {missing}")
    print(f"hourly files: {len(files)}, {len(stamps)} daily stamps, {stamps.min():%Y-%m-%d} -> {stamps.max():%Y-%m-%d}")
    return hourly


def box_dev(ds):
    times = pd.DatetimeIndex(ds["valid_time"].values)
    box = pd.DataFrame({v: ds[v].mean(("latitude", "longitude")).values for v in GATE_VARS}, index=times)
    rel = pd.DataFrame(index=times, columns=GATE_VARS, dtype=float)
    for m in range(1, 13):
        sub = box[box.index.month == m]
        for t in sub.index:
            rel.loc[t] = box.loc[t] / sub.drop(t).median() - 1.0
    return rel


# ------------------------------------------------------------------ build
def cmd_build(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    if not os.path.exists(ORIGINAL):
        fail(f"{ORIGINAL} not found")
    original = xr.open_dataset(ORIGINAL).load()
    ds0 = clean(original)
    times = pd.DatetimeIndex(ds0["valid_time"].values)
    window = pd.date_range(*WINDOW, freq="MS")
    needed = pd.date_range(NEEDED_FIRST, NEEDED_LAST, freq="MS")
    val_months = pd.DatetimeIndex(VALIDATION_MONTHS)
    for m in needed:
        if m not in times:
            fail(f"month {m:%Y-%m} is not in the original file")

    # ---- candidate monthly values + validation on clean months
    rows = []
    if args.source == "hourly":
        hourly = load_hourly()
        check_same_grid(ds0, hourly)
        results = {}
        for shift in (1, 0):
            errs = []
            for m in val_months:
                cand = hourly_monthly_mean(hourly, m, shift)
                for v in ACC_VARS:
                    e = nrmse(cand[v], ds0[v].sel(valid_time=m))
                    rows.append(dict(month=f"{m:%Y-%m}", variable=v, method=f"hourly shift={shift}", nrmse=e))
                    errs.append(e)
            results[shift] = max(errs)
        best = min(results, key=results.get)
        other = [s for s in results if s != best][0]
        print(f"Validation on clean months (worst normalised RMSE over variables and months): "
              f"shift=1 -> {results[1]:.2e}, shift=0 -> {results[0]:.2e}")
        if results[best] > args.tol:
            pd.DataFrame(rows).to_csv(f"{OUT_DIR}/repair_validation.csv", index=False)
            fail(f"the rebuilt monthly means do not reproduce the CDS values on clean months "
                 f"(best error {results[best]:.2e} > tolerance {args.tol:.1e}). Nothing was written.")
        if results[other] < 3 * max(results[best], 1e-12):
            print("WARNING: the alternative convention is almost as good; the choice is not clear-cut.")
        print(f"-> convention selected by the data: shift={best}")
        get = lambda m: hourly_monthly_mean(hourly, m, best)
        method = f"hourly ERA5-Land 00:00 UTC, monthly mean of daily accumulations, shift={best}"
    else:
        if not os.path.exists(RECHECK_FILE):
            fail(f"{RECHECK_FILE} not found. Run: python 8a_fix_period.py recheck")
        newm = clean(xr.open_dataset(RECHECK_FILE).load())
        check_same_grid(ds0, newm)
        errs = []
        for m in val_months:
            for v in ACC_VARS:
                e = nrmse(newm[v].sel(valid_time=m), ds0[v].sel(valid_time=m))
                rows.append(dict(month=f"{m:%Y-%m}", variable=v, method="monthly re-download", nrmse=e))
                errs.append(e)
        print(f"Validation on clean months: worst normalised RMSE = {max(errs):.2e}")
        if max(errs) > args.tol:
            pd.DataFrame(rows).to_csv(f"{OUT_DIR}/repair_validation.csv", index=False)
            fail("the re-downloaded monthly file does not match your file on clean months. Nothing was written.")
        get = lambda m: newm[ACC_VARS].sel(valid_time=m)
        method = "monthly re-download of reanalysis-era5-land-monthly-means"
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/repair_validation.csv", index=False)

    # ---- replace ONLY the 18 months x 7 variables, with explicit checks
    fixed = ds0.copy(deep=True)
    for v in ACC_VARS:
        arr = fixed[v].values.copy()
        for m in window:
            cand = get(m)[v]
            i = int(np.where(times == m)[0][0])
            if not (np.isnan(arr[i]) == np.isnan(cand.values)).all():
                fail(f"NaN (sea) pattern of {v} differs in {m:%Y-%m}")
            arr[i] = cand.values.astype("float32")
        fixed[v] = fixed[v].copy(data=arr.astype("float32"))
    outside = ~times.isin(window)
    for v in ACC_VARS:
        assert np.array_equal(fixed[v].values[outside], ds0[v].values[outside], equal_nan=True), \
            f"{v}: a month outside the window was changed"
    for v in ds0.data_vars:
        if v not in ACC_VARS:
            assert np.array_equal(fixed[v].values, ds0[v].values, equal_nan=True), f"{v} was changed"

    # ---- post-checks on the result
    rel = box_dev(fixed)
    dev = rel.loc[window].abs()
    print("\nAfter replacement, largest deviation of the window months from the same calendar month (box mean):")
    print((100 * dev.max()).round(1).astype(str).add(" %").to_string())
    still_bad = dev.index[(dev > ANOMALY_TOLERANCE).sum(axis=1) >= 2]       # same rule as the gate of step 8
    if len(still_bad):
        fail(f"{len(still_bad)} months still look anomalous after replacement "
             f"({list(still_bad.strftime('%Y-%m'))}). Nothing was written.")
    bal = lambda d: (d["ssr"] + d["str"] + d["slhf"] + d["sshf"]).mean(("latitude", "longitude")) / \
                    d["ssr"].mean(("latitude", "longitude"))
    b = pd.Series(bal(fixed).values, index=times)
    print(f"Energy-balance residual (ssr+str+slhf+sshf)/ssr: window {b[window].median():.3f}, "
          f"outside {b[outside].median():.3f}")
    if abs(b[window].median() - b[outside].median()) > 0.03:
        fail("the energy balance of the rebuilt months is inconsistent with the rest of the series. Nothing written.")

    # ---- write (the 'expver' / 'number' coordinates of the original are kept)
    out = original.copy(deep=True)
    for v in ACC_VARS:
        out[v] = out[v].copy(data=fixed[v].values)
    out.attrs["era5_repair_window"] = f"{WINDOW[0]}/{WINDOW[1]}"
    out.attrs["era5_repair_variables"] = ",".join(ACC_VARS)
    out.attrs["era5_repair_source"] = method
    out.attrs["history"] = f"{out.attrs.get('history', '')} | 8a_fix_period.py: {len(window)} months x " \
                           f"{len(ACC_VARS)} variables replaced ({method})"
    out.to_netcdf(FIXED)
    print(f"\nWritten: {FIXED}  (original untouched)")

    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax, v in zip(axes.ravel(), ACC_VARS):
        ax.plot(times, ds0[v].mean(("latitude", "longitude")).values, lw=1, label="original")
        ax.plot(times, fixed[v].mean(("latitude", "longitude")).values, lw=1, label="repaired")
        ax.axvspan(window[0], window[-1] + pd.DateOffset(months=1), color="red", alpha=0.1)
        ax.set_title(f"{v} - box mean (raw units)")
        ax.grid(alpha=0.3)
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/repair_validation_8a.png", dpi=130)
    plt.close(fig)
    print("Next: python 8_preprocessing.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("recheck")
    sub.add_parser("download")
    b = sub.add_parser("build")
    b.add_argument("--source", choices=["hourly", "monthly"], default="hourly")
    b.add_argument("--tol", type=float, default=2e-3, help="max normalised RMSE accepted on clean months")
    a = ap.parse_args()
    {"recheck": cmd_recheck, "download": cmd_download, "build": cmd_build}[a.command](a)