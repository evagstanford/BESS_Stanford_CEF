"""
Turn SGIP GHG signal downloads (marginal operating emissions rate, MOER) into the
emissions file the model reads (timestamp, co2).

Source: SGIP GHG signal (CPUC Self-Generation Incentive Program; produced by WattTime),
region CAISO PG&E (SGIP_CAISO_PGE), monthly files *_ALL_MOER_VERSIONS.csv with
5-min UTC timestamps and MOER in kg CO2/kWh. Version 2.0 is used (present in every
month 2022-2026; version 1.0 only in a few files).

Output: 15-min interval means, Pacific local time (same convention as the price files,
see prep_caiso_lmp.py), co2 in kg/MWh.

usage:
  python prep_sgip_moer.py ~/Downloads/SGIP_CAISO_PGE --year 2025 --out data/moer_2025_pge.csv
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--year", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--version", default="MOER version 2.0")
a = ap.parse_args()

# include the neighbouring months so the UTC -> Pacific shift doesn't cut the year's edges
files = []
for y in (a.year - 1, a.year, a.year + 1):
    files += sorted(glob.glob(os.path.join(a.folder, f"SGIP_CAISO_PGE_{y}-*_ALL_MOER_VERSIONS.csv")))
if not files:
    raise SystemExit("no SGIP files found")
frames = []
for f in files:
    d = pd.read_csv(f)
    if a.version not in d.columns:
        print(f"skip {os.path.basename(f)}: no '{a.version}' column")
        continue
    frames.append(d[["timestamp", a.version]].rename(columns={a.version: "moer"}))
d = pd.concat(frames)
d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
d = d.drop_duplicates("timestamp").set_index("timestamp").sort_index()
d["moer"] = pd.to_numeric(d["moer"], errors="coerce")

# 5-min -> 15-min mean (in UTC, so the DST fall-back hour isn't merged), then Pacific local
q = d["moer"].resample("15min").mean()
q.index = q.index.tz_convert("America/Los_Angeles").tz_localize(None)
q = q[q.index.year == a.year]
out = pd.DataFrame({"timestamp": q.index, "co2": (q.values * 1000).round(2)})   # kg/kWh -> kg/MWh
out.to_csv(a.out, index=False)

n_exp = len(pd.date_range(f"{a.year}-01-01", f"{a.year}-12-31 23:45", freq="15min"))
miss = out.co2.isna().sum()
print(f"{a.out}: {len(out)} intervals ({n_exp} expected), {miss} missing; "
      f"{out.timestamp.min()} to {out.timestamp.max()}; "
      f"co2 mean {out.co2.mean():.0f}, min {out.co2.min():.0f}, max {out.co2.max():.0f} kg/MWh")
