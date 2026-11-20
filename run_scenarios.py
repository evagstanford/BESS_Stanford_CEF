"""
Run every scenario in the BESS for CEF proposal and write tables + charts.

usage:
  python run_scenarios.py --load data/<stanford file>.csv --prices data/<lmp>.csv \
         --year 2022 --heatwave 2022-09-06 --typical auto --out results

Scenarios
  1. Annual dispatch, min-cost, for each battery size x load-growth level
     (growth = StanfordNext / data-center load added on top of measured load)
  2. Heat-wave vs typical day dispatch charts, min-cost and min-peak
  3. Cost vs 4-9 PM peak tradeoff (epsilon sweep) on the heat-wave day
  4. Stress tests: one chiller out (proxy), export allowed, tax credit
  5. 15-year NPV with and without ITC
"""
import argparse, os, copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--year", type=int, default=2022)
ap.add_argument("--heatwave", default="2022-09-06")
ap.add_argument("--typical", default="auto")
ap.add_argument("--growth", default="1.0,1.1,1.2,1.3",
                help="load multipliers to test (1.2 = +20%% load)")
ap.add_argument("--pf", type=float, default=1.0,
                help="power factor; import limit MW = 54 MVA x pf (DER-VET doc: ~1; Energy Ops measured 0.97 +/- 0.02)")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

df = m.load_stanford_file(a.load)
pr = m.load_prices(a.prices, df.index)
site = m.Site(power_factor=a.pf)
print(f"import limit {site.import_limit_mw:.2f} MW (54 MVA x pf {a.pf}); "
      f"excluding outage days {', '.join(m.KNOWN_OUTAGES)}")
bats = m.DEFAULT_BATTERIES
growth = [float(g) for g in a.growth.split(",")]
yr = df.loc[str(a.year)]

COL = {"No BESS": "#888888", "10 MW x 4h": "#4C9BE8", "20 MW x 4h": "#1F5FAD",
       "20 MW x 8h": "#7B3FB5", "50 MW x 4h": "#D9534F"}

# ---------------------------------------------------------------- 1. annual
print("1. annual runs ...")
rows, daily_all = [], []
for gscale in growth:
    base = None
    for b in bats:
        d, _ = m.run_period(yr, pr, b, site, mode="cost", load_scale=gscale)
        d["growth"] = gscale
        daily_all.append(d)
        summ = dict(
            growth=gscale, battery=b.name, days=len(d),
            energy_cost_M=d.energy_cost.sum() / 1e6,
            max_peak_window_mw=d.peak_window_mw.max(),
            mean_peak_window_mw=d.peak_window_mw.mean(),
            window_mwh=d.window_mwh.sum(),
            unserved_mwh=d.unserved_mwh.sum(),
            days_with_shed=int((d.unserved_mwh > 1e-6).sum()),
            hours_load_over_limit=d.hours_over_limit_nobess.sum(),
            cycles=d.discharged_mwh.sum() / max(b.energy_mwh, 1e-9) if b.power_mw else 0,
            emissions_kt=d.emissions_t.sum() / 1000,
        )
        if base is None:
            base = summ
        summ["energy_savings_k$"] = (base["energy_cost_M"] - summ["energy_cost_M"]) * 1000
        summ["avoided_unserved_mwh"] = base["unserved_mwh"] - summ["unserved_mwh"]
        summ["avoided_emissions_t"] = (base["emissions_kt"] - summ["emissions_kt"]) * 1000
        rows.append(summ)
annual = pd.DataFrame(rows)
annual.round(3).to_csv(f"{a.out}/annual_summary.csv", index=False)
pd.concat(daily_all).to_csv(f"{a.out}/daily_results.csv", index=False)
print(annual[["growth", "battery", "energy_savings_k$", "max_peak_window_mw",
              "unserved_mwh", "days_with_shed"]].round(1).to_string(index=False))

# ---------------------------------------------------------------- 2. day charts
hw_day = pd.Timestamp(a.heatwave)
if a.typical == "auto":
    # summer weekday (Jun-Sep) whose total-load peak is closest to the median
    s = yr[(yr.index.month >= 6) & (yr.index.month <= 9) & (yr.index.dayofweek < 5)]
    pk = s.total_mw.groupby(s.index.normalize()).max()
    pk = pk.drop(m.OUTAGE_DAYS, errors="ignore")
    pk = pk.drop(pd.date_range(hw_day - pd.Timedelta(days=7), hw_day + pd.Timedelta(days=7)), errors="ignore")
    typ_day = (pk - pk.median()).abs().idxmin()
else:
    typ_day = pd.Timestamp(a.typical)
print(f"2. day charts: heat wave {hw_day.date()}, typical {typ_day.date()}")


def day_slice(day):
    return df.loc[str(day.date())]


def dispatch_chart(day, mode, gscale, fname, title):
    g = day_slice(day)
    fig, axes = plt.subplots(len(bats), 1, figsize=(10, 2.3 * len(bats)), sharex=True)
    t = g.index
    for ax, b in zip(axes, bats):
        r = m.solve_day(g.total_mw.values * gscale, pr.loc[t, "lmp"].values, t.hour, b, site, mode=mode)
        L = g.total_mw.values * gscale
        ax.axvspan(t[64], t[83], color="#FFE8B0", alpha=.5, lw=0)
        ax.plot(t, L, color="k", lw=1, label="load")
        ax.plot(t, r["grid"], color=COL[b.name], lw=2, label="grid import")
        ax.fill_between(t, L, r["grid"], where=r["grid"] < L, color="#2CA02C", alpha=.35, label="battery discharge")
        ax.fill_between(t, L, r["grid"], where=r["grid"] > L, color="#FF7F0E", alpha=.35, label="battery charge")
        if r["unserved"].sum() > 0:
            ax.fill_between(t, r["grid"], r["grid"] + r["unserved"], color="red", alpha=.6, label="unserved")
        ax.axhline(site.import_limit_mw, color="red", ls="--", lw=1)
        ax.set_ylabel("MW")
        ax.set_title(f"{b.name}: cost ${r['energy_cost']/1e3:,.0f}k, 4-9 PM peak {r['peak_window_mw']:.1f} MW"
                     + (f", unserved {r['unserved_mwh']:.1f} MWh" if r['unserved_mwh'] > 0 else ""),
                     fontsize=9, loc="left")
    ax2 = axes[0].twinx()
    ax2.plot(t, pr.loc[t, "lmp"].values, color="#999", lw=.8, ls=":")
    ax2.set_ylabel("LMP $/MWh", color="#999", fontsize=8)
    axes[0].legend(fontsize=7, ncol=5, loc="upper left")
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{a.out}/{fname}", dpi=130)
    plt.close(fig)


for gs in (1.0, max(growth)):
    for mode in ("cost", "peak"):
        for day, lab in ((hw_day, "heatwave"), (typ_day, "typical")):
            dispatch_chart(day, mode, gs, f"dispatch_{lab}_{mode}_g{gs:.1f}.png",
                           f"{lab.title()} day {day.date()}  |  objective: min {mode}  |  load x{gs:.1f}")

# ---------------------------------------------------------------- 3. tradeoff
print("3. tradeoff curves ...")
curves = []
for gs in (1.0, max(growth)):
    for b in bats[1:]:
        c = m.tradeoff_curve(day_slice(hw_day), pr, b, site, load_scale=gs)
        c["growth"] = gs
        curves.append(c)
curves = pd.concat(curves)
curves.to_csv(f"{a.out}/tradeoff_heatwave.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, gs in zip(axs, (1.0, max(growth))):
    g = day_slice(hw_day)
    nb = m.solve_day(g.total_mw.values * gs, pr.loc[g.index, "lmp"].values, g.index.hour, bats[0], site)
    ax.scatter(nb["peak_window_mw"], nb["energy_cost"] / 1e3, color="#888", s=50, label="No BESS", zorder=3)
    for b in bats[1:]:
        c = curves[(curves.battery == b.name) & (curves.growth == gs)]
        ax.plot(c.peak_window_mw, c.energy_cost / 1e3, "o-", ms=3, color=COL[b.name], label=b.name)
    ax.set_xlabel("max grid draw 4-9 PM (MW)")
    ax.set_ylabel("daily energy cost, $k\n(unserved load not priced)")
    ax.set_title(f"Heat-wave day {hw_day.date()}, load x{gs:.1f}", fontsize=10)
    ax.grid(alpha=.3)
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{a.out}/tradeoff_heatwave.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 4. stress tests
print("4. stress tests ...")
stress = []
g = day_slice(hw_day)
t = g.index; hrs = np.asarray(t.hour); lmp = pr.loc[t, "lmp"].values
# (a) one chiller out, PROXY: the plant can't pre-charge the cold tanks as much,
#     so a share of CEF midday (10-15h) energy moves into 4-9 PM.
for frac in (0.0, 1 / 3):
    cef = g.cef_mw.values.copy()
    mid = (hrs >= 10) & (hrs < 15); eve = (hrs >= 16) & (hrs < 21)
    moved = cef[mid].sum() * frac * (2 / 3)  # 2/3 of chiller-heavy midday load is chillers (assumption)
    cef[mid] -= moved / mid.sum(); cef[eve] += moved / eve.sum()
    L = g.campus_mw.values + cef
    for b in bats:
        r = m.solve_day(L, lmp, hrs, b, site, mode="peak")
        stress.append(dict(test="one chiller out" if frac else "normal", battery=b.name,
                           peak_window_mw=r["peak_window_mw"], cost_k=r["energy_cost"] / 1e3,
                           unserved_mwh=r["unserved_mwh"]))
# (b) export allowed, annual, min-cost
site_x = copy.copy(site); site_x.allow_export = True
for b in bats[1:]:
    d0 = annual[(annual.growth == 1.0) & (annual.battery == b.name)].iloc[0]
    dx, _ = m.run_period(yr, pr, b, site_x, mode="cost")
    nb = annual[(annual.growth == 1.0) & (annual.battery == "No BESS")].iloc[0]
    stress.append(dict(test="export allowed (annual)", battery=b.name,
                       savings_noexport_k=d0["energy_savings_k$"],
                       savings_export_k=(nb.energy_cost_M - dx.energy_cost.sum() / 1e6) * 1000,
                       exported_mwh=dx.exported_mwh.sum()))
stress = pd.DataFrame(stress)
stress.round(2).to_csv(f"{a.out}/stress_tests.csv", index=False)

# ---------------------------------------------------------------- 5. NPV
print("5. NPV ...")
nrows = []
for gs in growth:
    for b in bats[1:]:
        r = annual[(annual.growth == gs) & (annual.battery == b.name)].iloc[0]
        for itc in (0.0, 0.30):
            ec = m.Econ(itc=itc)
            v = m.npv(b, r["energy_savings_k$"] * 1000, r["avoided_unserved_mwh"], site, ec)
            nrows.append(dict(growth=gs, battery=b.name, itc=itc, **{k: v[k] / 1e6 for k in v}))
npv_df = pd.DataFrame(nrows)
npv_df.round(2).to_csv(f"{a.out}/npv.csv", index=False)

fig, axs = plt.subplots(1, len(growth), figsize=(3.2 * len(growth), 3.8), sharey=True)
for ax, gs in zip(np.atleast_1d(axs), growth):
    s = npv_df[npv_df.growth == gs]
    x = np.arange(len(bats) - 1)
    for i, itc in enumerate((0.0, 0.30)):
        v = s[s.itc == itc].npv.values
        ax.bar(x + (i - .5) * .38, v, .38, label=f"ITC {int(itc*100)}%",
               color=["#888", "#2CA02C"][i])
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels([b.name.replace(" x ", "\nx") for b in bats[1:]], fontsize=7)
    ax.set_title(f"load x{gs:.1f}", fontsize=10)
np.atleast_1d(axs)[0].set_ylabel(f"{m.Econ().years}-yr NPV ($M)")
np.atleast_1d(axs)[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{a.out}/npv.png", dpi=130); plt.close(fig)
print(npv_df[npv_df.itc == 0.3][["growth", "battery", "capex", "annual_benefit", "npv"]].round(2).to_string(index=False))
print("done ->", a.out)
