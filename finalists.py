"""
Charts for the finalist batteries (default 15 MW x 8h and 34 MW x 4h, from lifetime.py):

  1. demand_vs_battery.png  how far campus load rises above the 54 MW import limit each year
                            2027-2041 (EIA growth range), against each battery's MW and usable MWh
  2. dispatch_year.png      a full year of dispatch at the last year's load (2041, middle rate):
                            battery charge/discharge by day and hour
     monthly_peak.png       each month's peak grid import (sets the B-20 demand charge) at 2027 and
                            2041 load, with each battery's annual demand-charge savings
  3. heatday.png            the extreme heat day (default 2022-09-06) at actual load and at 2041
                            load: load, grid import, battery, unserved load; that day's savings
  4. savings_by_year.png    nominal savings per year by stream, top-ups and payback year for one battery
                            (--savings-battery, default 15 MW x 8h); savings_by_year.csv has both finalists

usage:
  python finalists.py --load "../261111 Electric Load Data Request.xlsx" --out results_finalists_2025

Lifetime numbers reuse the cached annual runs (--cache); the year-long dispatch series for charts
2 and 3 are solved here (one year LP per battery and load level, in parallel).
Outputs (in --out): the five PNGs, heatday_savings.csv, savings_by_year.csv, demand_vs_battery.csv, monthly_peak.csv
"""
import argparse, os
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--year", type=int, default=2025, help="price/load year for the lifetime and year charts")
ap.add_argument("--heat-day", default="2022-09-06")
ap.add_argument("--batteries", default="15 MW x 8h,34 MW x 4h")
ap.add_argument("--rates", default="0.009,0.0125,0.016")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3")
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv")
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--savings-battery", default="15 MW x 8h", help="battery drawn in savings_by_year.png (CSV has all)")
ap.add_argument("--out", default="results_finalists_2025")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BAT_COL = ["#00b894", "#6a4ce2", "#f2a600"]          # finalists (categorical slots 3, 7, 4)
NB_COL = "#8c8c8c"
DIS, CHG, SHED = "#257de0", "#ec4647", "#f2a600"      # discharge, charge, unserved
STREAMS = [("energy", "Energy (LMP)", "#257de0"), ("demand", "B-20 Demand Charge", "#6a4ce2"),
           ("ra", "Avoided RA", "#00b894"), ("reliability", "Avoided Unserved Load (VOLL)", "#f2a600"),
           ("om", "O&M", "#f47230"), ("augmentation", "Augmentation Top-Ups", "#ee7fac")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})

_W = {}


def _init(frames, site):
    _W.update(frames=frames, site=site)


def _run(task):
    year, scale, name = task
    yr, pr = _W["frames"][year]
    d, ser = m.run_period(yr, pr, m.battery_from_name(name), _W["site"], mode="cost",
                          load_scale=scale, keep_series=True)
    return task, d, ser


def style(ax):
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    site, ec = m.Site(), m.Econ()
    lim = site.import_limit_mw
    names = [s.strip() for s in a.batteries.split(",")]
    bats = [m.battery_from_name(n) for n in names]
    col = dict(zip(names, BAT_COL)); col["No BESS"] = NB_COL
    rates = [float(r) for r in a.rates.split(",")]
    mid = rates[len(rates) // 2]
    levels = [round(float(x), 6) for x in a.levels.split(",")]
    years = np.arange(ec.start_year, ec.start_year + ec.years)
    gp = {r: m.growth_path(r, ec, a.year) for r in rates}
    g_first, g_last = float(gp[mid][0]), float(gp[mid][-1])
    hday = pd.Timestamp(a.heat_day)

    df = m.load_stanford_file(a.load)
    frames = {}
    for y in sorted({a.year, hday.year}):
        co2 = f"data/moer_{y}_pge.csv"
        pr = m.load_prices(f"data/lmp_{y}_dlap.csv", df.index, co2 if os.path.exists(co2) else None)
        frames[y] = (df.loc[str(y)], pr)

    # ------------------------------------------------------------ year-long dispatch series
    tasks = [(a.year, s, n) for s in (g_first, g_last) for n in ["No BESS"] + names]
    tasks += [(hday.year, s, n) for s in (1.0, g_last) for n in ["No BESS"] + names]
    workers = a.workers or m.default_workers(0.6)
    print(f"{len(tasks)} year-long runs on {workers} processes ...", flush=True)
    R = {}
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                initializer=_init, initargs=(frames, site)) as ex:
        for f in cf.as_completed([ex.submit(_run, t) for t in tasks]):
            t, d, ser = f.result()
            R[t] = (d, ser)
            print(f"  {t[0]} x{t[1]:.3f} {t[2]} done", flush=True)

    # ------------------------------------------------------------ 1. rising demand vs battery
    def excess(year, scale):
        """Max MW above the limit, and the worst day's MWh above it, for load x scale."""
        days = m.collect_days(*frames[year], load_scale=scale)
        ex = [np.maximum(L - lim, 0) for _, _, L, _ in days]
        return max(e.max() for e in ex), max(e.sum() * 0.25 for e in ex)

    rows = []
    for wy in sorted({a.year, hday.year}):
        for r in rates if wy == a.year else [mid]:
            for y, g in zip(years, gp[r]):
                mw, mwh = excess(wy, g)
                rows.append(dict(weather=wy, rate=r, year=y, load_x=g, peak_over_limit_mw=mw, worst_day_mwh_over=mwh))
    dem = pd.DataFrame(rows)
    dem.round(3).to_csv(f"{a.out}/demand_vs_battery.csv", index=False)

    cache = pd.read_csv(a.cache)
    cache = cache[cache.growth.round(6).isin(levels)]
    unserved = {}
    for n in names:
        rb = cache[cache.battery == n].drop_duplicates("growth").sort_values("growth")
        unserved[n] = max(np.interp(gp[r], rb.growth, rb.unserved_mwh).max() for r in rates)

    usable = {b.name: (b.soc_max - b.soc_min) * b.energy_mwh * np.sqrt(b.rte) for b in bats}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, cap, ylab in ((axs[0], "peak_over_limit_mw", {b.name: b.power_mw for b in bats},
                                "MW above the 54 MW import limit"),
                               (axs[1], "worst_day_mwh_over", usable, "MWh above the limit on the worst day")):
        w = dem[dem.weather == a.year]
        lo_, hi_ = (w[w.rate == rates[0]].set_index("year")[key], w[w.rate == rates[-1]].set_index("year")[key])
        ax.fill_between(years, lo_.values, hi_.values, color="#b6d5f8", lw=0,
                        label=f"{a.year} weather, {rates[0]:.1%}-{rates[-1]:.1%}/yr growth")
        ax.plot(years, w[w.rate == mid][key].values, color="#1757ac", lw=2, label=f"{a.year} weather, {mid:.2%}/yr")
        if hday.year != a.year:
            h = dem[dem.weather == hday.year]
            ax.plot(years, h[key].values, color="#1757ac", lw=1.6, ls="--", label=f"{hday.year} heat-wave weather, {mid:.2%}/yr")
        for b in bats:
            ax.axhline(cap[b.name], color=col[b.name], lw=2)
            ax.text(years[0] + 0.1, cap[b.name], f" {b.name}: {cap[b.name]:.0f} {'MW' if 'MW above' in ylab else 'MWh usable'}",
                    va="bottom", ha="left", fontsize=8.5, color=INK)
        ax.set_ylabel(ylab); ax.set_xlim(years[0], years[-1]); ax.set_ylim(0, max(cap.values()) * 1.18)
        style(ax)
    axs[0].set_title("Peak load above the limit: the battery's MW must cover it", loc="left", fontsize=10)
    axs[1].set_title("Worst day's energy above the limit: the battery's MWh must cover it", loc="left", fontsize=10)
    axs[0].legend(loc="center left", bbox_to_anchor=(0, 0.6), frameon=False, fontsize=8)
    msg = ", ".join(f"{n} {unserved[n]:.1f} MWh" for n in names)
    fig.suptitle("Both finalists cover the projected growth in campus load through 2041", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.875, f"Full model, {a.year} weather, all three EIA rates: most unserved load in any year = {msg}.\n"
             f"Usable MWh = 90% state-of-charge window x discharge efficiency; augmentation keeps it at nameplate.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(f"{a.out}/demand_vs_battery.png", dpi=160); plt.close(fig)

    # ------------------------------------------------------------ 2. a year of dispatch
    cmap = LinearSegmentedColormap.from_list("div", ["#b8312f", "#f08b8b", "#efefef", "#84b9f3", "#1757ac"])
    fig = plt.figure(figsize=(12, 3.0 * len(names) + 1.2))
    gs_ = fig.add_gridspec(len(names), 2, width_ratios=[40, 1], hspace=.45, wspace=.03)
    for i, n in enumerate(names):
        ser = R[(a.year, g_last, n)][1]
        net = (ser.discharge - ser.charge)
        grid = net.groupby([net.index.normalize(), net.index.hour + net.index.minute / 60]).mean().unstack()
        ax = fig.add_subplot(gs_[i, 0]); cax = fig.add_subplot(gs_[i, 1])
        P = m.battery_from_name(n).power_mw
        x = mdates.date2num(grid.index)
        im = ax.pcolormesh(np.r_[x, x[-1] + 1], np.r_[grid.columns.values, 24], grid.T.values, cmap=cmap,
                           norm=TwoSlopeNorm(0, -P, P), shading="flat", rasterized=True)
        ax.axhline(16, color=INK, lw=.7, ls=":"); ax.axhline(21, color=INK, lw=.7, ls=":")
        ax.set_yticks([0, 6, 12, 18, 24]); ax.set_yticklabels(["0:00", "6:00", "12:00", "18:00", "24:00"])
        ax.invert_yaxis(); ax.set_ylabel("time of day")
        ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        cyc = R[(a.year, g_last, n)][0].discharged_mwh.sum() / m.battery_from_name(n).energy_mwh
        ax.set_title(f"{n}: net battery power ({cyc:.0f} full cycles/yr)", loc="left", fontsize=10)
        cb = fig.colorbar(im, cax=cax); cb.set_label("MW (+ discharge, - charge)", fontsize=8); cb.outline.set_visible(False)
    fig.suptitle(f"A year of dispatch at 2041 load ({a.year} weather x{g_last:.2f}, {mid:.2%}/yr growth)",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.945, "Blue = discharging, red = charging; dotted lines mark 4-9 PM. The battery discharges through every 4-9 PM window to "
             "hold its RA commitment and recharges overnight or midday when prices are low.", fontsize=8, color=INK2)
    fig.savefig(f"{a.out}/dispatch_year.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------ 2b. monthly peak import (B-20 demand charge)
    # type sizes and boxed keys match results_finalists_2025/heatwave_compare_15x8.png
    dc = site.demand_charge_per_kw_month
    mrows = []
    pretty = lambda n: "No Battery" if n == "No BESS" else n.replace(" x ", " × ")
    with plt.rc_context({"font.size": 13}):
        fig, axs = plt.subplots(1, 2, figsize=(15, 7.4), sharey=True)
        for ax, (s, lab) in zip(axs, ((g_first, f"2027 Load (×{g_first:.2f})"), (g_last, f"2041 Load (×{g_last:.2f})"))):
            peaks = {}
            for n in ["No BESS"] + names:
                d = R[(a.year, s, n)][0]
                dd = d.assign(month=pd.to_datetime(d.date).dt.to_period("M"))
                peaks[n] = dd.groupby("month").day_peak_mw.max()
                shed = dd.groupby("month").unserved_mwh.sum()
                for mo, v in peaks[n].items():
                    mrows.append(dict(load=lab, load_x=s, battery=n, month=str(mo), peak_import_mw=v,
                                      unserved_mwh=shed[mo]))
            sav_lines = []
            for n in ["No BESS"] + names:
                pk = peaks[n]
                x = pk.index.to_timestamp() + pd.Timedelta(days=14)
                ax.plot(x, pk.values, "-o", ms=8, lw=2.6, color=col[n], mec="white", mew=1.2,
                        zorder=3 if n != "No BESS" else 2)
                if n != "No BESS":
                    sav = (peaks["No BESS"] - pk).sum() * 1000 * dc / 1e3
                    sign = "+" if sav >= 0 else "−"
                    sav_lines.append((col[n], f"{pretty(n)}: {sign}\\${abs(sav):,.0f}k/yr"))
            ax.axhline(lim, color=INK, lw=1.2, ls="--")
            ax.text(.015, lim + .55, "54 MW Import Limit", transform=ax.get_yaxis_transform(), va="bottom",
                    fontsize=12.5, color=INK)
            nb_cap = peaks["No BESS"][peaks["No BESS"] >= lim - 1e-3]
            if len(nb_cap):
                ax.text(.985, lim + .55, f"No Battery: Load Shed in {len(nb_cap)} Months",
                        transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=12.5, color=INK2)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.tick_params(labelsize=14, colors=INK)
            ax.set_title(lab, fontsize=16, fontweight="bold", color=INK, pad=10)
            # savings box: the yearly demand-charge saving of each battery, large and bold
            lg = ax.legend([Line2D([], [], color=c, lw=3, marker="o", ms=9, mec="white") for c, _ in sav_lines],
                           [t for _, t in sav_lines], loc="lower right", fontsize=15, prop=dict(weight="bold", size=15),
                           title="Demand-Charge Savings vs No Battery", title_fontsize=13, frameon=True, fancybox=False,
                           edgecolor=INK2, framealpha=1, borderpad=.7, handlelength=1.8)
            lg._legend_box.align = "left"
            style(ax)
        axs[0].set_ylabel("Monthly Peak Grid Import (MW)", fontsize=15)
        lo = min(r_["peak_import_mw"] for r_ in mrows)
        axs[0].set_ylim(min(lo - 12, 30), lim + 2.6)
        # batteries are named in each panel's savings box and the limit is labelled on the line,
        # so the main key only needs the no-battery baseline
        handles = [Line2D([], [], color=col["No BESS"], lw=2.6, marker="o", ms=8, mec="white", label="No Battery")]
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=True, fancybox=False, edgecolor=INK2,
                   framealpha=1, fontsize=13.5, bbox_to_anchor=(.985, .9), borderpad=.7, borderaxespad=0,
                   columnspacing=1.6)
        fig.suptitle(f"Monthly Peak Grid Import Sets the B-20 Demand Charge (\\${dc:.2f}/kW-Month)",
                     x=.012, ha="left", fontsize=18, y=.985)
        fig.subplots_adjust(left=.065, right=.985, top=.76, bottom=.08, wspace=.06)
        fig.savefig(f"{a.out}/monthly_peak.png", dpi=160); plt.close(fig)
    pd.DataFrame(mrows).round(3).to_csv(f"{a.out}/monthly_peak.csv", index=False)

    # ------------------------------------------------------------ 3. the heat day
    scales = [(1.0, f"actual {hday.year} load"), (g_last, f"2041 load (x{g_last:.2f}, {mid:.2%}/yr)")]
    rows = []
    fig, axs = plt.subplots(len(names) + 1, 2, figsize=(12, 2.7 * (len(names) + 1) + 1.0), sharex=True, sharey=True)
    for j, (s, lab) in enumerate(scales):
        nb_d = R[(hday.year, s, "No BESS")][0]
        nb_day = nb_d[pd.to_datetime(nb_d.date).dt.normalize() == hday].iloc[0]
        month = pd.to_datetime(nb_d.date).dt.to_period("M") == hday.to_period("M")
        nb_mpeak = nb_d[month].day_peak_mw.max()
        for i, n in enumerate(["No BESS"] + names):
            d, ser = R[(hday.year, s, n)]
            day = d[pd.to_datetime(d.date).dt.normalize() == hday].iloc[0]
            z = ser.loc[str(hday.date())]
            t = z.index
            ax = axs[i, j]
            ax.axvspan(t[0].normalize() + pd.Timedelta(hours=16), t[0].normalize() + pd.Timedelta(hours=21),
                       color="#fff1c9", lw=0, zorder=0)
            served = z.grid + z.discharge - z.charge
            ax.fill_between(t, z.grid, z.grid + z.discharge, color=DIS, alpha=.45, lw=0, step="post", zorder=1)
            ax.fill_between(t, z.grid - z.charge, z.grid, color=CHG, alpha=.45, lw=0, step="post", zorder=1)
            if z.unserved.sum() > 0:
                ax.fill_between(t, z.load - z.unserved, z.load, facecolor=SHED, edgecolor=INK, hatch="////",
                                lw=0, alpha=.8, step="post", zorder=2)
            ax.step(t, z.load, where="post", color=NB_COL, lw=1.4, zorder=3)
            ax.step(t, z.grid, where="post", color=INK, lw=1.8, zorder=4)
            ax.axhline(lim, color=INK, ls="--", lw=.9)
            mpeak = d[month].day_peak_mw.max()
            r = dict(load=lab, battery=n, peak_load_mw=z.load.max(), peak_import_mw=z.grid.max(),
                     unserved_mwh=day.unserved_mwh, energy_cost_k=day.energy_cost / 1e3,
                     day_savings_energy_k=(nb_day.energy_cost - day.energy_cost) / 1e3,
                     day_savings_unserved_k=(nb_day.unserved_mwh - day.unserved_mwh) * site.voll / 1e3,
                     month_peak_mw=mpeak,
                     month_demand_savings_k=(nb_mpeak - mpeak) * 1000 * site.demand_charge_per_kw_month / 1e3)
            rows.append(r)
            if n == "No BESS":
                ttl = (f"No battery: peak load {r['peak_load_mw']:.1f} MW"
                       + (f", {r['unserved_mwh']:.0f} MWh shed (\\${r['unserved_mwh'] * site.voll / 1e6:.2f}M at VOLL)"
                          if r["unserved_mwh"] > 0.05 else ", no load shed"))
            else:
                sav = r["day_savings_energy_k"] + r["day_savings_unserved_k"]
                ttl = (f"{n}: peak import {r['peak_import_mw']:.1f} MW, day saves \\${sav:,.0f}k"
                       + (f" (\\${r['day_savings_unserved_k']:,.0f}k is avoided shedding)" if r["day_savings_unserved_k"] > 0.5 else "")
                       + (f"\n+ \\${r['month_demand_savings_k']:,.0f}k off the {hday:%B} demand charge"
                          if r["month_demand_savings_k"] > 0.5 else f"\nno change to the {hday:%B} demand charge (peak at the 54 MW limit)"))
            ax.set_title(ttl, loc="left", fontsize=8.5)
            ax.set_ylabel("MW"); style(ax)
        axs[0, j].annotate(lab, xy=(0, 1.22), xycoords="axes fraction", fontsize=10.5, fontweight="bold", color=INK)
    for ax in axs[-1]:
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    handles = [Line2D([], [], color=NB_COL, lw=1.4, label="campus load"), Line2D([], [], color=INK, lw=1.8, label="grid import"),
               Patch(color=DIS, alpha=.45, label="battery discharge"), Patch(color=CHG, alpha=.45, label="battery charge"),
               Patch(facecolor=SHED, edgecolor=INK, hatch="////", label="unserved load"),
               Line2D([], [], color=INK, ls="--", lw=.9, label="54 MW import limit"),
               Patch(color="#fff1c9", label="4-9 PM window")]
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"Heat day {hday:%B %-d, %Y}: dispatch and savings", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{a.out}/heatday.png", dpi=150); plt.close(fig)
    hs = pd.DataFrame(rows)
    hs.round(2).to_csv(f"{a.out}/heatday_savings.csv", index=False)
    print(hs.round(1).to_string(index=False))

    # ------------------------------------------------------------ 4. savings by year
    out, lives = [], {}
    for b in bats:
        rb = cache[cache.battery == b.name].drop_duplicates("growth")
        life = m.lifetime_npv(rb, b, gp[mid], site, ec, by_year=True)
        y = life["by_year"]; y["battery"] = b.name; out.append(y)
        lives[b.name] = (life, y)
    pd.concat(out).round(0).to_csv(f"{a.out}/savings_by_year.csv", index=False)

    chart_bat = a.savings_battery if a.savings_battery in lives else names[0]
    life, y = lives[chart_bat]
    op = y[y.year >= ec.start_year]
    cum = y.net.cumsum()
    pb = y.year[cum >= 0]
    payback = f"Pays Back in {int(pb.iloc[0])}" if len(pb) else "No Payback in 15 Years"
    with plt.rc_context({"font.size": 13}):
        fig, ax = plt.subplots(figsize=(13, 7.6))
        up = np.zeros(len(op)); dn = np.zeros(len(op))
        for k, lab, c in STREAMS:
            v = op[k].values / 1e6
            ax.bar(op.year, np.clip(v, 0, None), bottom=up, color=c, edgecolor="white", lw=1.2, width=.78, label=lab)
            ax.bar(op.year, np.clip(v, None, 0), bottom=dn, color=c, edgecolor="white", lw=1.2, width=.78)
            up += np.clip(v, 0, None); dn += np.clip(v, None, 0)
        for x_, u, d_ in zip(op.year, up, dn):      # yearly totals, bold
            ax.text(x_, u + .12, f"\\${u:.1f}M", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
            if d_ < -1:                               # top-up years
                ax.text(x_, d_ - .12, f"−\\${-d_:.1f}M", ha="center", va="top", fontsize=12.5, fontweight="bold",
                        color=INK)
        ax.axhline(0, color=INK, lw=1); style(ax); ax.grid(axis="x", visible=False)
        ax.set_ylim(dn.min() - 1.0, up.max() + 1.0)
        ax.set_xticks(op.year[::2])
        ax.tick_params(labelsize=14, colors=INK)
        ax.set_ylabel("Savings per Year (Nominal \\$M)", fontsize=15)
        ax.set_title(f"Capex \\${-y.capex.sum() / 1e6:.1f}M in {ec.start_year}   ·   {payback}   ·   "
                     f"Lifetime NPV \\${life['npv']:.1f}M", loc="left", fontsize=15.5, fontweight="bold", color=INK, pad=12)
        h, l = ax.get_legend_handles_labels()
        fig.legend(h[:len(STREAMS)], l[:len(STREAMS)], loc="upper right", ncol=3, frameon=True, fancybox=False,
                   edgecolor=INK2, framealpha=1, fontsize=13.5, bbox_to_anchor=(.985, .875), borderpad=.7,
                   borderaxespad=0, columnspacing=1.6)
        fig.suptitle(f"What Stanford Saves Each Year with {chart_bat.replace(' x ', ' × ')}",
                     x=.012, ha="left", fontsize=18, y=.985)
        fig.text(.012, .925, f"{mid:.2%}/yr Load Growth · {a.year} Prices Escalated {ec.inflation:.1%}/yr",
                 ha="left", va="top", fontsize=14, color=INK2)
        fig.subplots_adjust(left=.075, right=.985, top=.685, bottom=.075)
        fig.savefig(f"{a.out}/savings_by_year.png", dpi=160); plt.close(fig)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
