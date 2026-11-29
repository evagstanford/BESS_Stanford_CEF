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
ap.add_argument("--ra", default=None,
                help="avoided RA $/kW-month used in the dispatch as 'Q3,other' (default Site: 38,14); "
                     "'0,0' = no RA commitment, battery used for energy + demand charge only")
ap.add_argument("--co2", default="auto",
                help="marginal emissions file (timestamp, co2 kg/MWh) from prep_sgip_moer.py; "
                     "'auto' = data/moer_<year>_pge.csv if present; 'none' = no emissions")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

df = m.load_stanford_file(a.load)
co2_path = {"auto": f"data/moer_{a.year}_pge.csv", "none": None}.get(a.co2, a.co2)
if co2_path and not os.path.exists(co2_path):
    co2_path = None
pr = m.load_prices(a.prices, df.index, co2_path)
print("emissions:", co2_path or "none")
site = m.Site(power_factor=a.pf)
if a.ra is not None:
    site.ra_q3_per_kw_month, site.ra_other_per_kw_month = (float(v) for v in a.ra.split(","))
    site.ra_commit = site.ra_q3_per_kw_month > 0 or site.ra_other_per_kw_month > 0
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
        # B-20 max-demand charge: highest 15-min import in each calendar month
        mon_peak = d.groupby(pd.to_datetime(d.date).dt.to_period("M")).day_peak_mw.max()
        demand_M = mon_peak.sum() * 1000 * site.demand_charge_per_kw_month / 1e6
        # RA credit: MW held through 4-9 PM on EVERY day of the month (min over days)
        K = m.ra_commit_mw(b, site) if site.ra_commit else 0.0
        if b.power_mw > 0:
            gm = d.groupby(pd.to_datetime(d.date).dt.to_period("M"))
            ra_mon = np.minimum(gm.ra_window_min_mw.min(), gm.ra_commit_mw.max())
        else:
            ra_mon = pd.Series(0.0, index=mon_peak.index)
        q3 = ra_mon.index.month.isin([7, 8, 9])
        summ = dict(
            growth=gscale, battery=b.name, days=len(d),
            energy_cost_M=d.energy_cost.sum() / 1e6,
            # 4-9 PM draw in the COST-objective run (not a peak-reduction metric; see peakobj_*)
            costrun_max_peak_window_mw=d.peak_window_mw.max(),
            costrun_mean_peak_window_mw=d.peak_window_mw.mean(),
            window_mwh=d.window_mwh.sum(),
            unserved_mwh=d.unserved_mwh.sum(),
            unserved_cost_M=d.unserved_cost.sum() / 1e6,      # unserved MWh x VOLL
            mean_monthly_demand_mw=mon_peak.mean(),
            demand_charge_M=demand_M,                         # B-20 delivery max-demand charge
            ra_commit_max_mw=K,                              # most the battery could hold 4-9 PM
            ra_mw_avg=float(ra_mon.mean()),                  # MW actually committed, monthly avg
            ra_mw_months_q3=float(ra_mon[q3].sum()),          # sum of credited MW, Jul-Sep
            ra_mw_months_other=float(ra_mon[~q3].sum()),      # sum of credited MW, other months
            total_cost_M=d.total_cost.sum() / 1e6 + demand_M, # energy + unserved at VOLL + demand charge
            days_with_shed=int((d.unserved_mwh > 1e-6).sum()),
            hours_load_over_limit=d.hours_over_limit_nobess.sum(),
            cycles=d.discharged_mwh.sum() / max(b.energy_mwh, 1e-9) if b.power_mw else 0,
            emissions_kt=d.emissions_t.sum() / 1000,
            emissions_served_kt=d.emissions_served_t.sum() / 1000,     # unserved load counted at MOER
            moer_charging=d.charge_co2_t.sum() * 1000 / max(d.charged_mwh.sum(), 1e-9) if b.power_mw else np.nan,
            moer_discharging=d.discharge_co2_t.sum() * 1000 / max(d.discharged_mwh.sum(), 1e-9) if b.power_mw else np.nan,
        )
        if base is None:
            base = summ
        summ["energy_savings_k$"] = (base["energy_cost_M"] - summ["energy_cost_M"]) * 1000
        summ["avoided_unserved_mwh"] = base["unserved_mwh"] - summ["unserved_mwh"]
        summ["demand_savings_k$"] = (base["demand_charge_M"] - summ["demand_charge_M"]) * 1000
        # energy_savings_k$ alone is understated when the battery serves load that No BESS
        # shed (it has to buy that energy); total_savings_k$ = energy savings + avoided VOLL
        summ["total_savings_k$"] = (base["total_cost_M"] - summ["total_cost_M"]) * 1000
        # avoided CO2 with unserved load counted at the marginal rate (like-for-like)
        summ["avoided_emissions_t"] = (base["emissions_served_kt"] - summ["emissions_served_kt"]) * 1000
        rows.append(summ)
annual = pd.DataFrame(rows)

# ---------------------------------------------------------------- 1b. peak reduction
# Peak reduction is reported from PEAK-objective runs (year-long, SoC carried over:
# avoid unserved load, then minimise the sum of daily max 4-9 PM grid draws, then cost),
# not from the cost runs above.
print("1b. annual peak-objective runs ...")
pk_rows, peak_daily = [], []
for gscale in growth:
    nb = None
    for b in bats:
        d, _ = m.run_period(yr, pr, b, site, mode="peak", load_scale=gscale)
        peak_daily.append(d.assign(growth=gscale))
        r = dict(growth=gscale, battery=b.name,
                 peakobj_max_window_mw=d.peak_window_mw.max(),
                 peakobj_mean_window_mw=d.peak_window_mw.mean(),
                 peakobj_p95_window_mw=d.peak_window_mw.quantile(.95),
                 peakobj_emissions_served_kt=d.emissions_served_t.sum() / 1000)
        if nb is None:
            nb = r
        r["peakobj_max_reduction_mw"] = nb["peakobj_max_window_mw"] - r["peakobj_max_window_mw"]
        r["peakobj_mean_reduction_mw"] = nb["peakobj_mean_window_mw"] - r["peakobj_mean_window_mw"]
        r["peakobj_avoided_emissions_t"] = (nb["peakobj_emissions_served_kt"] - r["peakobj_emissions_served_kt"]) * 1000
        pk_rows.append(r)
pk = pd.DataFrame(pk_rows)
annual = annual.merge(pk, on=["growth", "battery"])
annual.round(3).to_csv(f"{a.out}/annual_summary.csv", index=False)
pd.concat(daily_all).to_csv(f"{a.out}/daily_results.csv", index=False)
print(annual[["growth", "battery", "energy_savings_k$", "demand_savings_k$", "total_savings_k$",
              "peakobj_max_window_mw", "peakobj_mean_window_mw", "unserved_mwh", "days_with_shed"]]
      .round(1).to_string(index=False))

# Day boundaries from the year-long runs, so single-day charts / tradeoff / stress tests
# show each day as part of the continuous year (SoC at midnight as the year-long LP left it;
# cost mode also keeps that month's demand cap and RA commitment).
_bnd = {}
for dd, md in ((pd.concat(daily_all), "cost"), (pd.concat(peak_daily), "peak")):
    for r in dd.itertuples(index=False):
        _bnd[(md, float(r.growth), r.battery, pd.Timestamp(r.date).normalize())] = r


def soc_kw(mode, gs, b, day):
    if b.power_mw == 0:
        return {}
    r = _bnd.get(("peak" if mode in ("peak", "eps") else "cost", float(gs), b.name, pd.Timestamp(day).normalize()))
    if r is None:
        return {}
    kw = dict(soc_start=float(r.soc_start_frac), soc_end=(r.soc_end_frac - 1e-5, r.soc_end_frac + 1e-5))
    if mode == "cost":
        if not np.isnan(r.month_cap_mw):
            kw["grid_cap"] = float(r.month_cap_mw)
        kw["ra_mw"] = max(float(r.ra_commit_mw) - 1e-6, 0.0)
    return kw


def solve_bnd(L, lmp, hrs, b, mode, gs, day, **extra):
    """solve_day with the year-long run's boundaries; relax them if numerically infeasible."""
    kw = soc_kw(mode, gs, b, day)
    for drop in ((), ("ra_mw",), ("ra_mw", "grid_cap"), ("ra_mw", "grid_cap", "soc_start", "soc_end")):
        r = m.solve_day(L, lmp, hrs, b, site, mode=mode, **{k: v for k, v in kw.items() if k not in drop}, **extra)
        if r is not None:
            return r

fig, axs = plt.subplots(1, len(growth), figsize=(3.2 * len(growth), 3.8), sharey=True)
for ax, gs in zip(np.atleast_1d(axs), growth):
    s = pk[pk.growth == gs].set_index("battery").loc[[b.name for b in bats]]
    x = np.arange(len(bats))
    ax.bar(x - .2, s.peakobj_max_window_mw, .38, color="#257de0", label="highest day of the year")
    ax.bar(x + .2, s.peakobj_mean_window_mw, .38, color="#9fc6f0", label="average day")
    ax.axhline(site.import_limit_mw, color="red", ls="--", lw=1, label=f"{site.import_limit_mw:.0f} MW import limit")
    for xi, v in zip(x, s.peakobj_max_window_mw):
        ax.text(xi - .2, v + .5, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([b.name.replace(" x ", "\nx") for b in bats], fontsize=7)
    ax.set_title(f"load x{gs:.1f}", fontsize=10)
    ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
np.atleast_1d(axs)[0].set_ylabel("max grid draw 4-9 PM (MW)")
np.atleast_1d(axs)[0].legend(fontsize=7, loc="lower left")
fig.suptitle(f"4-9 PM peak with the battery dispatched to minimise it, {a.year}", fontsize=11)
fig.tight_layout(); fig.savefig(f"{a.out}/peak_reduction.png", dpi=130); plt.close(fig)

if co2_path:
    fig, axs = plt.subplots(1, len(growth), figsize=(3.2 * len(growth), 3.8), sharey=True)
    for ax, gs in zip(np.atleast_1d(axs), growth):
        s = annual[(annual.growth == gs) & (annual.battery != "No BESS")].set_index("battery")
        x = np.arange(len(s))
        for off_, col, c, lab in ((-.2, "avoided_emissions_t", "#257de0", "cost-minimising dispatch"),
                                  (.2, "peakobj_avoided_emissions_t", "#9fc6f0", "peak-minimising dispatch")):
            ax.bar(x + off_, s[col], .38, color=c, label=lab)
            for xi, v in zip(x, s[col]):
                ax.text(xi + off_, v + (40 if v >= 0 else -40), f"{v:,.0f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=6.5)
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(x); ax.set_xticklabels([n.replace(" x ", "\nx") for n in s.index], fontsize=7)
        ax.set_title(f"load x{gs:.1f}", fontsize=10); ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    np.atleast_1d(axs)[0].set_ylabel("avoided CO2, t/yr (marginal)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.suptitle(f"Avoided CO2 vs No BESS, SGIP marginal emissions (PG&E), {a.year}. "
                 "Negative = battery adds emissions; unserved load counted at the marginal rate", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{a.out}/emissions.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2. day charts
FULL = bats[1].soc_max   # 'full battery' = max allowed SOC (95%)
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


GRID_COL = "#00B4FF"   # grid import: bright light blue for every battery, drawn on top
LOAD_COL = "#8C8C8C"   # load: gray
LMP_COL = "#E65C00"    # LMP: dark orange, dotted


def dispatch_chart(day, mode, gscale, fname, title, soc_start=None, soc_end="same"):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    g = day_slice(day)
    fig, axes = plt.subplots(len(bats), 1, figsize=(10, 2.5 * len(bats)), sharex=True)
    t = g.index
    dt = t[1] - t[0]
    win_lo = t[0].normalize() + pd.Timedelta(hours=site.peak_start_hr)
    win_hi = t[0].normalize() + pd.Timedelta(hours=site.peak_end_hr)
    L_, p_ = g.total_mw.values * gscale, pr.loc[t, "lmp"].values
    if soc_start is None:   # default: this day as part of the year-long run
        res = [solve_bnd(L_, p_, t.hour, b, mode, gscale, day, smooth_dispatch=True) for b in bats]
    else:
        res = [m.solve_day(L_, p_, t.hour, b, site, mode=mode, soc_start=soc_start, soc_end=soc_end,
                           smooth_dispatch=True) for b in bats]
    for ax, b, r in zip(axes, bats, res):
        L = g.total_mw.values * gscale
        ax.axvspan(win_lo, win_hi, color="#FFE8B0", alpha=.6, lw=0, zorder=0)
        ax.text(win_lo + (win_hi - win_lo) / 2, 0.97, "4-9 PM peak window",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7, color="#8A6D00", zorder=6)
        ax.fill_between(t, L, r["grid"], where=r["grid"] < L, color="#2CA02C", alpha=.35, lw=0, zorder=1)
        ax.fill_between(t, L, r["grid"], where=r["grid"] > L, color="#FF7F0E", alpha=.35, lw=0, zorder=1)
        if r["unserved"].sum() > 0:
            ax.fill_between(t, r["grid"], r["grid"] + r["unserved"], color="red", alpha=.6, lw=0, zorder=2)
        ax.axhline(site.import_limit_mw, color="red", ls="--", lw=1, zorder=3)
        ax.plot(t, L, color=LOAD_COL, lw=1.2, zorder=4)
        ax.plot(t, r["grid"], color=GRID_COL, lw=2.2, zorder=5)
        ax.set_ylabel("MW")
        shed = r["unserved_mwh"] > 1e-3
        cheap_by_shed = shed and any(o["unserved_mwh"] < r["unserved_mwh"] - 1e-3
                                     and o["energy_cost"] > r["energy_cost"] for o in res)
        ax.set_title(f"{b.name}: 4-9 PM peak {r['peak_window_mw']:.1f} MW, energy ${r['energy_cost']/1e3:,.0f}k"
                     + (f" + {r['unserved_mwh']:.1f} MWh unserved @ VOLL ${r['unserved_cost']/1e3:,.0f}k"
                        f" = total ${r['total_cost']/1e3:,.0f}k" if shed else "")
                     + ("\nNOTE: energy cost is lower than a battery case only because load is shed"
                        if cheap_by_shed else "")
                     + (f", pre-charge used {r['soc_drawdown_mwh']:.1f} MWh" if r['soc_drawdown_mwh'] > 0.05 else ""),
                     fontsize=9, loc="left")
        ax.tick_params(labelbottom=True, labelsize=8)     # time labels on every panel
        ax.set_xlim(t[0], t[-1] + dt)
    ax2 = axes[0].twinx()
    ax2.plot(t, pr.loc[t, "lmp"].values, color=LMP_COL, lw=1.3, ls=":")
    ax2.set_ylabel("LMP $/MWh", color=LMP_COL, fontsize=8); ax2.tick_params(colors=LMP_COL, labelsize=8)
    axes[-1].xaxis.set_major_locator(matplotlib.dates.HourLocator(byhour=range(0, 24, 3)))
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel("time of day")
    handles = [
        Line2D([], [], color=LOAD_COL, lw=1.2, label="load"),
        Line2D([], [], color=GRID_COL, lw=2.2, label="grid import"),
        Patch(color="#2CA02C", alpha=.35, label="battery discharge"),
        Patch(color="#FF7F0E", alpha=.35, label="battery charge"),
        Patch(color="red", alpha=.6, label=f"unserved load (priced at VOLL ${site.voll:,.0f}/MWh)"),
        Line2D([], [], color="red", ls="--", lw=1, label=f"{site.import_limit_mw:.0f} MW import limit"),
        Patch(color="#FFE8B0", alpha=.6, label="4-9 PM peak window (no charging)"),
        Line2D([], [], color=LMP_COL, ls=":", lw=1.3, label="LMP, right axis (top panel)"),
    ]
    fig.suptitle(title, fontsize=11)
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.975))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{a.out}/{fname}", dpi=130)
    plt.close(fig)


for gs in (1.0, max(growth)):
    for mode in ("cost", "peak"):
        for day, lab in ((hw_day, "heatwave"), (typ_day, "typical")):
            dispatch_chart(day, mode, gs, f"dispatch_{lab}_{mode}_g{gs:.1f}.png",
                           f"{lab.title()} day {day.date()}  |  objective: min {mode}  |  load x{gs:.1f}")
# sensitivity: battery starts the heat-wave day full (charged the night before) and
# may end it at the 5% floor, instead of start = end = 50%
for gs in (1.0, max(growth)):
    dispatch_chart(hw_day, "peak", gs, f"dispatch_heatwave_peak_g{gs:.1f}_fullstart.png",
                   f"Heatwave day {hw_day.date()}  |  objective: min peak  |  load x{gs:.1f}  |  "
                   f"battery starts full ({FULL:.0%}), may end at {bats[1].soc_min:.0%}",
                   soc_start=FULL, soc_end="free")

# ---------------------------------------------------------------- 3. tradeoff
print("3. tradeoff curves ...")
curves = []
for gs in (1.0, max(growth)):
    for b in bats[1:]:
        kw = {k: v for k, v in soc_kw("peak", gs, b, hw_day).items() if k in ("soc_start", "soc_end")}
        c = m.tradeoff_curve(day_slice(hw_day), pr, b, site, load_scale=gs, **kw)
        c["growth"] = gs
        curves.append(c)
curves = pd.concat(curves)
curves.to_csv(f"{a.out}/tradeoff_heatwave.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, gs in zip(axs, (1.0, max(growth))):
    g = day_slice(hw_day)
    nb = m.solve_day(g.total_mw.values * gs, pr.loc[g.index, "lmp"].values, g.index.hour, bats[0], site)
    nb_shed = nb["unserved_mwh"] > 1e-3
    ax.scatter(nb["peak_window_mw"], nb["energy_cost"] / 1e3, s=50, label="No BESS", zorder=3,
               color="white" if nb_shed else "#888", edgecolor="#888", lw=1.5)
    shed_pts = []
    for b in bats[1:]:
        c = curves[(curves.battery == b.name) & (curves.growth == gs)]
        ax.plot(c.peak_window_mw, c.energy_cost / 1e3, "o-", ms=3, color=COL[b.name], label=b.name)
        s = c[c.unserved_mwh > 1e-3]
        if len(s):
            ax.scatter(s.peak_window_mw, s.energy_cost / 1e3, s=40, facecolor="white",
                       edgecolor=COL[b.name], lw=1.5, zorder=4)
            shed_pts.append(f"{b.name}: {s.unserved_mwh.max():.1f} MWh shed")
    if nb_shed:
        ax.annotate(f"No BESS looks cheapest only because\n{nb['unserved_mwh']:.1f} MWh is shed (not bought).\n"
                    f"With VOLL: ${nb['total_cost']/1e3:,.0f}k total",
                    (nb["peak_window_mw"], nb["energy_cost"] / 1e3), xytext=(-10, 40),
                    textcoords="offset points", ha="right", va="bottom",
                    arrowprops=dict(arrowstyle="-", color="#888", lw=.8), fontsize=7.5, color="#444")
    if shed_pts:
        ax.text(.02, .02, "hollow markers = load shed, not priced here:\n" + "\n".join(shed_pts),
                transform=ax.transAxes, fontsize=7, color="#444", va="bottom")
    ax.set_xlabel("max grid draw 4-9 PM (MW)")
    ax.set_ylabel("daily energy cost, $k\n(excludes unserved load; see labels)")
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
        r = solve_bnd(L, lmp, hrs, b, "peak", 1.0, hw_day)
        stress.append(dict(test="one chiller out" if frac else "normal", battery=b.name,
                           peak_window_mw=r["peak_window_mw"], cost_k=r["energy_cost"] / 1e3, total_cost_k=r["total_cost"] / 1e3,
                           unserved_mwh=r["unserved_mwh"]))
# (b) battery full at start of the heat-wave day (pre-charged the night before),
#     may end at soc_min; vs the SoC the year-long run actually carries in/out. Min peak.
#     The pre-charge energy was bought on the previous day and is NOT in cost_k;
#     soc_drawdown_mwh says how much of it was used.
for gs in (1.0, max(growth)):
    L = g.total_mw.values * gs
    for b in bats[1:]:
        for lab, kw in (("SoC carried over (year-long run)", None),
                        ("full at start, end free", dict(soc_start=FULL, soc_end="free"))):
            r = (solve_bnd(L, lmp, hrs, b, "peak", gs, hw_day) if kw is None
                 else m.solve_day(L, lmp, hrs, b, site, mode="peak", **kw))
            stress.append(dict(test=f"heat wave x{gs:.1f}: {lab}", growth=gs, battery=b.name,
                               peak_window_mw=r["peak_window_mw"], cost_k=r["energy_cost"] / 1e3, total_cost_k=r["total_cost"] / 1e3,
                               unserved_mwh=r["unserved_mwh"], soc_drawdown_mwh=r["soc_drawdown_mwh"]))
# (c) export allowed, annual, min-cost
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
import npv_report
_, sens = npv_report.make(a.out, annual, site, f", {a.year} prices")
print(sens.to_string())
print("done ->", a.out)
