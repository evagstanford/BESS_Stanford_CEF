"""
Generate PLACEHOLDER load + price files in the same format as the Stanford export,
so the pipeline can be tested before the real file is dropped in.

Numbers are tuned only to the few facts we have (campus peak ~52 MW, CEF ~20-25 MW
of it, heat wave around Sept 6 2022, CAISO evening price spikes). They are NOT data.
"""
import numpy as np
import pandas as pd
import sys

rng = np.random.default_rng(276)
idx = pd.date_range("2022-01-01", "2025-12-31 23:45", freq="15min")
h = np.asarray(idx.hour + idx.minute / 60)
doy = np.asarray(idx.dayofyear)
wkday = idx.dayofweek < 5

# --- synthetic outdoor temperature (F)
seasonal = 60 + 12 * np.sin(2 * np.pi * (doy - 110) / 365)
diurnal = 10 * np.sin(2 * np.pi * (h - 9) / 24)
daily_noise = pd.Series(rng.normal(0, 3, len(idx) // 96 + 1)).repeat(96).values[: len(idx)]
temp = np.asarray(seasonal + diurnal + daily_noise)
hw = (idx >= "2022-08-31") & (idx < "2022-09-10")
hw_peak = np.exp(-(np.asarray((idx[hw] - pd.Timestamp("2022-09-06 12:00")).total_seconds()) / 86400 / 2.5) ** 2)
temp[hw] += 22 * hw_peak
for start in ["2023-07-20", "2024-07-05", "2025-08-21"]:    # smaller heat waves
    m = (idx >= start) & (idx < pd.Timestamp(start) + pd.Timedelta(days=4))
    temp[m] += 12

# --- campus (non-CEF) load, MW
occ = np.where(wkday, 1.0, 0.82)
shape = 0.78 + 0.22 * np.clip(np.sin(np.pi * (h - 7) / 13), 0, None)
campus = 25 * occ * shape + 0.10 * np.clip(temp - 70, 0, None) + rng.normal(0, 0.4, len(idx))

# --- CEF load, MW: chillers charge tanks midday; when hot, run into the evening
cool = np.clip(temp - 58, 0, None)
midday = ((h >= 9) & (h < 16)).astype(float)
evening = ((h >= 16) & (h < 22)).astype(float)
daymax = pd.Series(temp, idx).groupby(idx.normalize()).transform("max").values
spill = np.clip(daymax - 88, 0, None) / 10          # tanks run out on hot days
cef = 7 + 0.35 * cool * (0.6 + 0.8 * midday) + 9 * spill * evening + rng.normal(0, 0.4, len(idx))
cef = np.clip(cef, 4, 30)

kwh = lambda mw: mw * 1000 / 4
load = pd.DataFrame({
    "Timestamp": idx,
    "CEF electric load (kWh)": kwh(cef).round(1),
    "Campus Electric Load (kWh)": kwh(campus).round(1),
})
load["Total Electric Load (kWh)"] = load.iloc[:, 1] + load.iloc[:, 2]
tags = pd.DataFrame([["", "Device_1.14-680-NAE-004/Programming.SCADA.CEF_Load",
                      "Device_1.14-680-NAE-004/Programming.SCADA.Campus_Load", ""]],
                    columns=load.columns)
pd.concat([tags, load]).to_csv(sys.argv[1] if len(sys.argv) > 1 else "placeholder_load.csv", index=False)

# --- synthetic hourly LMP ($/MWh) with duck curve + heat-wave spikes
hi = pd.date_range(idx[0], idx[-1], freq="h")
hh = np.asarray(hi.hour)
base = 55 + 10 * np.sin(2 * np.pi * (np.asarray(hi.dayofyear) - 20) / 365)
duck = np.where((hh >= 9) & (hh < 16), -30, 0) + np.where((hh >= 17) & (hh < 21), 45, 0)
lmp = base + duck + rng.normal(0, 6, len(hi))
thi = pd.Series(temp, idx).resample("h").mean().reindex(hi).values
lmp += np.where((hh >= 16) & (hh < 21), 18 * np.clip(thi - 85, 0, None), 0)
lmp = np.maximum(lmp, -20)
# simple marginal CO2: gas-heavy evenings
co2 = np.where((hh >= 9) & (hh < 16), 150, 420) + rng.normal(0, 20, len(hi))
pd.DataFrame({"timestamp": hi, "lmp": lmp.round(2), "co2": co2.round(0)}).to_csv(
    sys.argv[2] if len(sys.argv) > 2 else "placeholder_prices.csv", index=False)
print("wrote placeholder load and prices")
