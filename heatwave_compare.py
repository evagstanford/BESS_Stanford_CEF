"""
No battery vs 15 MW x 8h on the 2022-09-06 heat wave, at actual load and at x1.3 (one figure).

    python heatwave_compare.py --load "261111 Electric Load Data Request.xlsx"

Four year-long runs (2022 prices and load, cost-minimizing dispatch with the RA commitment, state of charge
carried over all year), solved in parallel; the heat-wave day is cut out of each.
Output: results_finalists_2025/heatwave_compare_15x8.png and heatwave_compare_15x8.csv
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--day", default="2022-09-06")
ap.add_argument("--battery", default="15 MW x 8h")
ap.add_argument("--growth", type=float, default=1.3, help="load multiplier for the right-hand column")
ap.add_argument("--out", default="results_finalists_2025")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LOAD_COL, DIS, CHG, SHED, WIN = "#8c8c8c", "#257de0", "#ec4647", "#f2a600", "#fff1c9"

_W = {}


def _init(frames, site):
    _W.update(frames=frames, site=site)


def _run(task):
    scale, name = task
    yr, pr = _W["frames"]
    d, ser = m.run_period(yr, pr, m.battery_from_name(name), _W["site"], mode="cost",
                          load_scale=scale, keep_series=True)
    return task, d, ser


def main():
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    day = pd.Timestamp(a.day)
    site = m.Site()
    lim = site.import_limit_mw
    df = m.load_stanford_file(a.load)
    co2 = f"data/moer_{day.year}_pge.csv"
    pr = m.load_prices(f"data/lmp_{day.year}_dlap.csv", df.index, co2 if os.path.exists(co2) else None)
    frames = (df.loc[str(day.year)], pr)

    names = ["No BESS", a.battery]
    scales = [1.0, a.growth]
    tasks = [(s, n) for s in scales for n in names]
    R = {}
    with cf.ProcessPoolExecutor(max_workers=min(len(tasks), m.default_workers(0.6)),
                                mp_context=mp.get_context("spawn"), initializer=_init, initargs=(frames, site)) as ex:
        for f in cf.as_completed([ex.submit(_run, t) for t in tasks]):
            t, d, ser = f.result()
            R[t] = (d[pd.to_datetime(d.date).dt.normalize() == day].iloc[0], ser.loc[str(day.date())])
            print(f"  x{t[0]:g} {t[1]} done", flush=True)

    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    rows = []
    for j, s in enumerate(scales):
        nb = R[(s, "No BESS")][0]
        for i, n in enumerate(names):
            r, z = R[(s, n)]
            ax = axs[i, j]
            t = z.index
            t0 = t[0].normalize()
            ax.axvspan(t0 + pd.Timedelta(hours=16), t0 + pd.Timedelta(hours=21), color=WIN, lw=0, zorder=0)
            ax.fill_between(t, z.grid, z.grid + z.discharge, color=DIS, alpha=.45, lw=0, step="post", zorder=1)
            ax.fill_between(t, z.grid - z.charge, z.grid, color=CHG, alpha=.40, lw=0, step="post", zorder=1)
            if z.unserved.sum() > 1e-3:
                ax.fill_between(t, z.load - z.unserved, z.load, facecolor=SHED, edgecolor=INK, hatch="////",
                                lw=0, alpha=.85, step="post", zorder=2)
            ax.step(t, z.load, where="post", color=LOAD_COL, lw=1.6, zorder=3)
            ax.step(t, z.grid, where="post", color=INK, lw=2.2, zorder=4)
            ax.axhline(lim, color=INK, ls="--", lw=1)

            shed_cost = r.unserved_mwh * site.voll
            row = dict(load_x=s, battery=n, peak_load_mw=z.load.max(), peak_4_9pm_import_mw=r.peak_window_mw,
                       unserved_mwh=r.unserved_mwh, energy_cost_k=r.energy_cost / 1e3,
                       unserved_cost_k=shed_cost / 1e3, total_cost_k=(r.energy_cost + shed_cost) / 1e3)
            rows.append(row)
            who = "No Battery" if n == "No BESS" else n.replace(" x ", " × ")
            line1 = f"{who}: 4–9 PM Peak Import {r.peak_window_mw:.1f} MW"
            if n == "No BESS":
                line2 = (f"{r.unserved_mwh:.0f} MWh of Load Shed (\\${shed_cost / 1e3:,.0f}k at VOLL)"
                         if r.unserved_mwh > 0.05 else "No Load Shed")
            else:
                nb_total = nb.energy_cost + nb.unserved_mwh * site.voll
                sav = nb_total - (r.energy_cost + shed_cost)
                sav_e = nb.energy_cost - r.energy_cost
                sav_s = (nb.unserved_mwh - r.unserved_mwh) * site.voll
                if sav_s > 500:      # growth case: the saving is avoided shedding
                    line2 = (f"Shed Cut From {nb.unserved_mwh:.0f} to {r.unserved_mwh:.0f} MWh: "
                             f"Saves \\${sav / 1e3:,.0f}k This Day")
                else:
                    line2 = f"Saves \\${sav_e / 1e3:,.0f}k in Energy This Day"
            ax.set_title(f"{line1}\n{line2}", loc="left", fontsize=14, color=INK)
            ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=14, colors=INK)
            ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        lab = "Actual 2022 Load" if s == 1.0 else f"Load × {s:g} (Campus Growth)"
        axs[0, j].annotate(lab, (0.5, 1.21), xycoords="axes fraction", ha="center", fontsize=16, fontweight="bold", color=INK)
    for ax in axs[:, 0]:
        ax.set_ylabel("Power (MW)", fontsize=15)
    for ax in axs[1, :]:
        ax.set_xlabel("Time of Day", fontsize=15)
    axs[0, 0].set_xlim(mdates.date2num(t0), mdates.date2num(t0 + pd.Timedelta(hours=23, minutes=45)))

    handles = [Line2D([], [], color=LOAD_COL, lw=1.6, label="Campus Load"),
               Line2D([], [], color=INK, lw=2.2, label="Grid Import"),
               Patch(color=DIS, alpha=.45, label="Battery Discharge"),
               Patch(color=CHG, alpha=.40, label="Battery Charge"),
               Patch(facecolor=SHED, edgecolor=INK, hatch="////", alpha=.85, label="Unserved Load"),
               Line2D([], [], color=INK, ls="--", lw=1, label=f"{lim:.0f} MW Import Limit")]
    # key right-aligned with the right edge of the plots (subplots_adjust right=.985)
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=True, fancybox=False, edgecolor=INK2,
               framealpha=1, fontsize=13.5, bbox_to_anchor=(.985, .958), handlelength=2.0, columnspacing=1.6,
               borderpad=.7, borderaxespad=0)
    # the shaded window is labelled once, on the first panel, instead of in the key
    ax0 = axs[0, 0]
    ax0.text(mdates.date2num(t0 + pd.Timedelta(hours=18, minutes=30)), .97, "4–9 PM\nPeak",
             transform=ax0.get_xaxis_transform(), ha="center", va="top", fontsize=13.5, color="#8a6d00")
    fig.suptitle(f"Heat Wave of {day:%B} {day.day}, {day.year}: No Battery vs {a.battery.replace(' x ', ' × ')}",
                 fontsize=18, color=INK, x=.012, ha="left", y=.988)
    fig.subplots_adjust(left=.07, right=.985, top=.765, bottom=.085, hspace=.26, wspace=.08)
    png = f"{a.out}/heatwave_compare_{a.battery.split(' MW')[0]}x{a.battery.split('x ')[1].rstrip('h')}.png"
    fig.savefig(png, dpi=170); plt.close(fig)
    pd.DataFrame(rows).round(2).to_csv(png.replace(".png", ".csv"), index=False)
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    print("->", png)


if __name__ == "__main__":
    main()
