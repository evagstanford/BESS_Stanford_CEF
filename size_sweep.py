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
# Categorical slots in fixed order (dataviz reference palette): one hue per duration.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
base = t[(t.ra_scheme == npv_report.RA_BASE)]
nc = 2 if len(growth) > 1 else 1
nr = int(np.ceil(len(growth) / nc))
# own y-axis per panel: at high growth avoided unserved load (VOLL) dwarfs everything else
fig, axs = plt.subplots(nr, nc, figsize=(6.2 * nc, 3.9 * nr + 0.9), squeeze=False)
for ax in axs.flat[len(growth):]:
    ax.set_visible(False)
for ax, gs in zip(axs.flat, growth):
    best_txt = []
    for i, h in enumerate(hours):
        col = SLOTS[i % len(SLOTS)]
        for itc, ls, mfc in ((0.0, "-", col), (0.3, "--", "white")):
            s_ = base[(base.growth == gs) & (base.hours == h) & (base.itc == itc)].sort_values("power_mw")
            ax.plot(s_.power_mw, s_.npv, ls, color=col, lw=2, marker="o", ms=6, mfc=mfc, mec=col,
                    mew=1.5, label=f"{h:g} h, {'30 % ITC' if itc else 'no ITC'}")
            if itc == 0.0 and len(s_):
                best = s_.loc[s_.npv.idxmax()]
                ax.plot(best.power_mw, best.npv, marker="*", ms=15, color=col, mec="white", mew=1.2, zorder=6)
                best_txt.append(f"{h:g} h: {best.power_mw:g} MW, {best.npv:+.1f} \\$M")
    ax.text(.98, .97, "best, no ITC (★)\n" + "\n".join(best_txt), transform=ax.transAxes, ha="right",
            va="top", fontsize=7.5, color=INK, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=.4", fc="white", ec=GRID))
    ax.axhline(0, color=INK, lw=.8)
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("battery power (MW)", color=INK)
    ax.set_ylabel("15-yr NPV (\\$M)", color=INK)
    ax.set_title(f"load x{gs:.1f}", fontsize=10, color=INK)
h_, l_ = axs[0][0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=min(len(l_), 6), fontsize=8, frameon=False,
           bbox_to_anchor=(.5, 1 - .55 / fig.get_figheight()))
fig.suptitle(f"15-year NPV by battery size, {a.year} prices, RA {npv_report.RA_BASE.replace('$', chr(92) + '$')}/kW-mo "
             "(y-axes differ by panel)", fontsize=11, color=INK)
fig.text(.01, .01, "Capex \\$217/kWh + \\$335/kW incl. day-1 oversize for fade; fade 40 % per 3,840 full cycles (PNNL LFP); "
         "top-ups every 5 yr hold nameplate MWh, DC block at NREL mid-case \\$/kWh (no ITC on top-ups).\nFixed O&M \\$4.59/kW-yr excl. augmentation (PNNL). "
         "5 % nominal discount, 2.5 % escalation. At load x1.2-1.3 most value is avoided unserved load at VOLL \\$15k/MWh.",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, .05, 1, 1 - 1.0 / fig.get_figheight()))
fig.savefig(f"{a.out}/sweep_npv.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- console summary
b0 = base[base.itc == 0.0]
cols = ["growth", "battery", "cycles_yr", "fade_per_yr", "capex", "pv_energy", "pv_demand", "pv_ra",
        "pv_reliability", "pv_om", "pv_augmentation", "npv"]
print("\nNPV $M (base RA, no ITC):")
print(b0[cols].round(2).to_string(index=False))
print("\nAugmentation sensitivity, NPV $M (base RA, no ITC):")
print(sens.pivot_table(index=["growth", "battery"], columns="variant", values="npv", sort=False)
      [list(VARIANTS)].round(1).to_string())
print("done ->", a.out)
