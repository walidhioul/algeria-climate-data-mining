"""Read-only inspection of era5land_algeria.nc"""
import numpy as np
import pandas as pd
import xarray as xr

ds = xr.open_dataset("era5land_algeria.nc")
print(ds)
print("\n--- variables / units / dims ---")
for v in ds.data_vars:
    print(f"{v:6s} units={ds[v].attrs.get('units')!s:14s} dims={ds[v].dims}")
print("extra coords:", [c for c in ds.coords if c not in ds.dims])

lat, lon = ds.latitude.values, ds.longitude.values
print(f"lat {lat[0]} -> {lat[-1]} ({len(lat)} pts, {'descending' if lat[0] > lat[-1] else 'ascending'}), "
      f"lon {lon[0]} -> {lon[-1]} ({len(lon)} pts)")

t = pd.DatetimeIndex(ds.valid_time.values)
full = pd.date_range(t.min(), t.max(), freq="MS")
print(f"\ntime {t.min():%Y-%m} -> {t.max():%Y-%m}, n={len(t)}, duplicates={int(t.duplicated().sum())}, "
      f"missing months={list(full.difference(t).strftime('%Y-%m'))}")

if not all(ds[v].dims == ("valid_time", "latitude", "longitude") for v in ds.data_vars):
    print("\nSTOP: unexpected dimensions (expver?). Paste this output and I will adapt.")
    raise SystemExit

# NaN share per month, over land cells (t2m not NaN at the first month)
land = ds["t2m"].isel(valid_time=0).notnull()
n_land = int(land.sum())
print(f"\nland cells: {n_land} of {land.size}")
nan_share = pd.DataFrame(
    {v: (ds[v].isnull() & land).sum(("latitude", "longitude")).values / n_land for v in ds.data_vars},
    index=t)
bad = nan_share[(nan_share > 0).any(axis=1)]
print("--- months with NaN over land (share of land cells) ---")
print(bad.round(3).to_string() if len(bad) else "none")

# Box-mean per month (raw units) and robust z-score vs the same calendar month of the OTHER years
box = pd.DataFrame({v: ds[v].mean(("latitude", "longitude")).values for v in ds.data_vars}, index=t)
z = pd.DataFrame(index=box.index, columns=box.columns, dtype=float)
for m in range(1, 13):
    sub = box[box.index.month == m]
    for idx in sub.index:
        ref = sub.drop(idx)
        med = ref.median()
        mad = ((ref - med).abs().median() * 1.4826).replace(0, np.nan)
        z.loc[idx] = (box.loc[idx] - med) / mad
flag = z.abs() > 5
print("\n--- months with |robust z| > 5, per variable ---")
for v in box.columns:
    ms = flag.index[flag[v]]
    print(f"{v:6s} n={len(ms):3d}  " + (f"{ms.min():%Y-%m} -> {ms.max():%Y-%m}" if len(ms) else "-"))

pd.set_option("display.width", 250)
print("\n--- box means (raw units), 2022-05 .. 2024-05 ---")
print(box.loc["2022-05":"2024-05"].to_string(float_format=lambda x: f"{x:.4g}"))
box.to_csv("inspect_box_means.csv")