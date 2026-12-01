"""
Battery size sweep: run the year-long dispatch for a grid of battery sizes (MW x hours)
and compare 15-year NPVs, with capacity fade and augmentation in the costs.

usage:
  python size_sweep.py --load "../261111 Electric Load Data Request.xlsx" \
         --prices data/lmp_2025_dlap.csv --year 2025 \
         --mw 5,10,15,20,25,30,40,50 --hours 2,4,8 --growth 1.0 --out sweep_2025

Only the annual min-cost dispatch is run (no charts, tradeoff or stress tests), so
each size costs one year-long LP (~10-30 s). Finished runs are cached in
<out>/sweep_annual.csv; re-running with more sizes only solves the new ones.

Outputs (in --out)
  sweep_annual.csv          annual summary per size x growth (same columns as annual_summary.csv)
  sweep_npv.csv             NPV per size x growth x RA price x ITC (base augmentation settings)
  sweep_aug_sensitivity.csv NPV per size under alternative fade / augmentation / O&M settings
  sweep_npv.png             NPV vs battery MW, one line per duration
"""
import argparse, os, dataclasses
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m
import npv_report

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--year", type=int, default=2025)
ap.add_argument("--mw", default="5,10,15,20,25,30,40,50", help="battery power ratings, MW")
ap.add_argument("--hours", default="4,8", help="battery durations, h")
ap.add_argument("--growth", default="1.0", help="load multipliers, e.g. 1.0,1.3")
ap.add_argument("--pf", type=float, default=1.0)
ap.add_argument("--ra", default=None, help="avoided RA $/kW-month in the dispatch as 'Q3,other' (default 38,14)")
ap.add_argument("--co2", default="auto")
ap.add_argument("--out", default="sweep")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

df = m.load_stanford_file(a.load)
co2_path = {"auto": f"data/moer_{a.year}_pge.csv", "none": None}.get(a.co2, a.co2)
if co2_path and not os.path.exists(co2_path):
    co2_path = None
pr = m.load_prices(a.prices, df.index, co2_path)
site = m.Site(power_factor=a.pf)
if a.ra is not None:
    site.ra_q3_per_kw_month, site.ra_other_per_kw_month = (float(v) for v in a.ra.split(","))
    site.ra_commit = site.ra_q3_per_kw_month > 0 or site.ra_other_per_kw_month > 0
yr = df.loc[str(a.year)]
mw = [float(v) for v in a.mw.split(",")]
hours = [float(v) for v in a.hours.split(",")]
growth = [float(g) for g in a.growth.split(",")]
bats = m.battery_grid(mw, hours)

# ---------------------------------------------------------------- annual dispatch (cached)
annual = m.run_sizes_cached(f"{a.out}/sweep_annual.csv", yr, pr, site, bats, growth)
want = {b.name for b in bats}
annual = annual[annual.growth.isin(growth) & annual.battery.isin(want)]
# keep the order of battery_grid (duration, then MW)
order = {b.name: i for i, b in enumerate(bats)}
annual = annual.sort_values(["growth", "battery"], key=lambda s: s.map(order) if s.name == "battery" else s)

# ---------------------------------------------------------------- NPV, base settings
base_ec = m.Econ()
t = npv_report.npv_table(annual, site, base_ec)
t["power_mw"] = t.battery.map(lambda n: m.battery_from_name(n).power_mw)
t["hours"] = t.battery.map(lambda n: m.battery_from_name(n).hours)
t.round(3).to_csv(f"{a.out}/sweep_npv.csv", index=False)

# ---------------------------------------------------------------- augmentation sensitivity
# All at the base RA schedule, 0 % ITC. Base = PNNL-style augmentation (linear throughput fade,
# DC-block top-ups, PNNL O&M excl. augmentation). "NREL all-in O&M" is the previous model: the
# $48/kW-yr fixed O&M is taken to cover augmentation (as NREL states), nothing added.
VARIANTS = {
    "base: PNNL fade, DC-block top-ups every 5 yr, PNNL O&M": {},
    "NREL all-in O&M $48, no explicit augmentation": dict(augment=False),
    "slower fade (40% per 4,800 cycles, PNNL 60% DOD)": dict(fade_per_efc=0.40 / 4800),
    "add 1%/yr calendar fade": dict(fade_calendar_per_yr=0.01),
    "top-up every 3 yr": dict(aug_interval_yr=3),
    "top-up every 7 yr": dict(aug_interval_yr=7),
    "top-ups at full energy $/kWh (not DC block only)": dict(aug_dc_block_share=1.0),
    "top-up $/kWh flat in real terms (no NREL decline)": dict(cost_path="flat"),
    "O&M $48 AND explicit augmentation (double count)": dict(fixed_om_per_kw_yr=48.0),
}
sens = []
for lab, kw in VARIANTS.items():
    tv = npv_report.npv_table(annual, site, dataclasses.replace(base_ec, **kw))
    tv = tv[(tv.ra_scheme == npv_report.RA_BASE) & (tv.itc == 0.0)]
    for r in tv.itertuples(index=False):
        sens.append(dict(variant=lab, growth=r.growth, battery=r.battery, fade_per_yr=r.fade_per_yr,
                         oversize_capex=r.oversize_capex, pv_augmentation=r.pv_augmentation, npv=r.npv))
sens = pd.DataFrame(sens)
sens.round(3).to_csv(f"{a.out}/sweep_aug_sensitivity.csv", index=False)

# ---------------------------------------------------------------- chart: NPV vs MW
import charts
charts.plot_sweep_npv(t, npv_report.RA_BASE, f"{a.out}/sweep_npv.png", year=a.year)

# ---------------------------------------------------------------- console summary
base = t[t.ra_scheme == npv_report.RA_BASE]
b0 = base[base.itc == 0.0]
cols = ["growth", "battery", "cycles_yr", "fade_per_yr", "capex", "pv_energy", "pv_demand", "pv_ra",
        "pv_reliability", "pv_om", "pv_augmentation", "npv"]
print("\nNPV $M (base RA, no ITC):")
print(b0[cols].round(2).to_string(index=False))
print("\nAugmentation sensitivity, NPV $M (base RA, no ITC):")
print(sens.pivot_table(index=["growth", "battery"], columns="variant", values="npv", sort=False)
      [list(VARIANTS)].round(1).to_string())
print("done ->", a.out)
