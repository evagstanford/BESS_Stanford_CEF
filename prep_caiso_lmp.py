"""
Turn CAISO OASIS LMP downloads into the price file the model reads (timestamp,lmp).

1) Print the 12 monthly download links (OASIS caps a query at 31 days):
     python prep_caiso_lmp.py --urls --year 2025
   Open each link in a browser; each returns a .zip with one CSV.

2) Convert the downloads (zips or unzipped CSVs, any number) to one file:
     python prep_caiso_lmp.py downloads/*.zip --out data/lmp_2022.csv

Timestamps: OASIS times are GMT. They are converted to Pacific local time
(with daylight saving), because the Stanford load file is in local time.
Only the total LMP is kept (OASIS also returns the energy, congestion, loss
and GHG components as separate rows).
"""
import argparse
import io
import zipfile
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="*")
ap.add_argument("--out", default="data/lmp.csv")
ap.add_argument("--urls", action="store_true", help="print monthly OASIS API links and exit")
ap.add_argument("--year", type=int, default=2022)
ap.add_argument("--node", default="DLAP_PGAE-APND",
                help="PG&E default load aggregation point (the price basis for this project)")
ap.add_argument("--market", default="DAM", help="DAM = day-ahead hourly (recommended)")
a = ap.parse_args()

if a.urls:
    tz = "America/Los_Angeles"
    starts = pd.date_range(f"{a.year}-01-01", periods=13, freq="MS", tz=tz)
    for s, e in zip(starts[:-1], starts[1:]):
        f = lambda t: t.tz_convert("UTC").strftime("%Y%m%dT%H:%M-0000")
        print("https://oasis.caiso.com/oasisapi/SingleZip?resultformat=6"
              f"&queryname=PRC_LMP&version=12&market_run_id={a.market}&node={a.node}"
              f"&startdatetime={f(s)}&enddatetime={f(e)}")
    raise SystemExit


def read_any(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            return [pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist() if n.lower().endswith(".csv")]
    return [pd.read_csv(path)]


frames = [f for p in a.files for f in read_any(p)]
if not frames:
    raise SystemExit("no input files")
raw = pd.concat(frames, ignore_index=True)
cols = {c.upper(): c for c in raw.columns}

# GridStatus export (interval_start_utc, lmp, location, market): rename to the OASIS names
if "INTERVAL_START_UTC" in cols and "LMP" in cols:
    if "MARKET" in cols:
        raw = raw[raw[cols["MARKET"]].astype(str).str.upper() == "DAY_AHEAD_HOURLY"]
    raw = raw.rename(columns={cols["INTERVAL_START_UTC"]: "INTERVALSTARTTIME_GMT",
                              cols["LMP"]: "MW", cols.get("LOCATION", "LOCATION"): "NODE"})
    cols = {c.upper(): c for c in raw.columns}

# keep total LMP rows only
if "LMP_TYPE" in cols:
    raw = raw[raw[cols["LMP_TYPE"]].astype(str).str.upper() == "LMP"]
elif "XML_DATA_ITEM" in cols:
    raw = raw[raw[cols["XML_DATA_ITEM"]].astype(str).str.upper() == "LMP_PRC"]

price_col = next((cols[c] for c in ("MW", "VALUE", "PRC", "LMP_PRC") if c in cols), None)
if price_col is None or "INTERVALSTARTTIME_GMT" not in cols:
    raise SystemExit(f"unexpected columns: {list(raw.columns)}")
if "NODE" in cols and raw[cols["NODE"]].nunique() > 1:
    raise SystemExit(f"more than one node in the files: {raw[cols['NODE']].unique()}")

ts = (pd.to_datetime(raw[cols["INTERVALSTARTTIME_GMT"]], utc=True)
      .dt.tz_convert("America/Los_Angeles").dt.tz_localize(None))
out = pd.DataFrame({"timestamp": ts, "lmp": pd.to_numeric(raw[price_col], errors="coerce")})
# fall-back DST day: the repeated 1 AM hour maps to the same local time; keep the first
out = out.dropna().sort_values("timestamp").drop_duplicates("timestamp")
out.to_csv(a.out, index=False)

days = out.timestamp.dt.normalize().nunique()
print(f"{len(out)} rows, {days} days, {out.timestamp.min()} to {out.timestamp.max()} -> {a.out}")
print(f"LMP $/MWh: min {out.lmp.min():.1f}, mean {out.lmp.mean():.1f}, max {out.lmp.max():.1f}")
