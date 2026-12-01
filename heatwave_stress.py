"""
Heat-wave stress case: the battery value with 2022 weather (the September 2022 heat wave) but
typical prices, next to the base case.

  A. Base case    : 2023-2025 weather years, each with its own LMPs, averaged (same as bill_co2.py).
  B. Heat wave    : the 2022 15-min load shape (that year's heat wave included) paired with each of the
                    2023, 2024 and 2025 LMP years, averaged. Prices are matched by calendar date and time
                    (2022-09-06 14:00 load with 2025-09-06 14:00 price), so B differs from A only in the
                    load shape: the 2022 gas-crisis price level is left out on purpose.
                    Caveat: the price spikes that came with the 2022 heat wave are left out too.

Both scale the load by the same growth path from the 2025 baseline and use the same bill / VOLL
accounting as bill_co2.py (bill() is imported from there).

Outputs (in --out):
  stress_totals.csv    15-yr totals per case set (base / heatwave), growth rate and battery, incl. the
                       min / max across the three years averaged
  stress_value.png     base vs heat wave: bill saving + avoided outage cost per finalist (--rate)
  shed_vs_load.png     MWh shed per year vs load level, no battery and each finalist, base vs heat wave
  heatwave_dispatch.png the 2022 heat wave at the --rate 2041 load: load vs the 54 MW limit, shed with
                       no battery, each finalist's dispatch and state of charge (2025 prices)
  stress_summary.csv / .png  headline table
  heat_<H>load_<P>prices.csv (annual-run caches), prices_<H>load_<P>.csv (shifted LMPs)

usage:
  python heatwave_stress.py --load "../261111 Electric Load Data Request.xlsx" --out results_bill_2025
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m
import bill_co2 as bc
from bill_co2 import INK, INK2, GRID, BAT_COL, NB_COL, SHED, style

ap = argparse.ArgumentParser()
ap.add_argument("--load", help="Stanford load file (needed to solve runs not yet cached, and the dispatch chart)")
ap.add_argument("--year", type=int, default=2025, help="baseline year: growth is measured from it; uses --cache")
ap.add_argument("--base-years", default="2023,2024,2025", help="weather years averaged for the base case")
ap.add_argument("--heat-year", type=int, default=2022, help="load-shape year of the heat-wave case")
ap.add_argument("--seed-cache", default="results_lifetime_2025/cache_{y}.csv")
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv", help="annual runs for --year")
ap.add_argument("--batteries", default="15 MW x 8h,34 MW x 4h")
ap.add_argument("--rates", default="0,0.009,0.0125,0.016")
ap.add_argument("--rate", type=float, default=0.0125, help="growth case drawn in the charts")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3")
ap.add_argument("--dispatch-prices", type=int, default=2025, help="LMP year for the heat-wave dispatch chart")
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--out", default="results_bill_2025")
ap.add_argument("--ra", default=None, help="avoided RA $/kW-month: \"Q3,other\" or one value; 0 = no RA (use a separate --out and --cache)")

KEEP = ["saving_vs_no_battery_15yr_M", "avoided_outage_15yr_M", "total_value_15yr_M", "total_value_pv_M",
        "npv_without_voll_M", "unserved_mwh_15yr", "outage_cost_voll_15yr_M"]
SETS = {"base": "Base case", "heatwave": "Heat-wave stress"}


def shifted_prices(df_index, H, P, out):
    """LMPs of year P moved onto year H's calendar (same month, day and time), aligned to df_index."""
    path = f"{out}/prices_{H}load_{P}.csv"
    if not os.path.exists(path):
        p = pd.read_csv(f"data/lmp_{P}_dlap.csv", parse_dates=["timestamp"])
        p = p[p.timestamp.dt.year == P]
        p = p[~((p.timestamp.dt.month == 2) & (p.timestamp.dt.day == 29))]       # leap day has no match
        p["timestamp"] = p.timestamp.apply(lambda t: t.replace(year=H))
        p.drop_duplicates("timestamp").to_csv(path, index=False)
    return m.load_prices(path, df_index)


def heat_rows(H, P, a, names, levels, site, state):
    path = f"{a.out}/heat_{H}load_{P}prices.csv"
    need = ["No BESS"] + names
    have = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["growth", "battery"])
    got = {(round(float(g), 6), b) for g, b in zip(have.growth, have.battery)}
    if any((l, n) not in got for l in levels for n in need):
        if not a.load:
            raise SystemExit(f"{path}: runs missing; pass --load to solve them")
        df = state.setdefault("df", m.load_stanford_file(a.load))
        pr = shifted_prices(df.index, H, P, a.out)
        print(f"heat wave: {H} load with {P} prices, {pr.loc[str(H), 'lmp'].isna().mean():.1%} intervals without a price")
        bats = [m.Battery("No BESS", 0, 4)] + [m.battery_from_name(n) for n in names]
        have = m.run_sizes_cached(path, df.loc[str(H)], pr, site, bats, levels,
                                  workers=a.workers or m.default_workers(0.6))
    return have[have.growth.round(6).isin(levels) & have.battery.isin(need)]


# ------------------------------------------------------------------ charts
def value_chart(T, names, col, rate, site, H, base_years, path):
    """Base vs heat wave at one growth rate: stacked bill saving + avoided outage, range across years."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.36
    xl = []
    for i, s in enumerate(SETS):
        d = T[(T["set"] == s) & (T.growth_rate == rate)].set_index("case")
        for j, n in enumerate(names):
            x = i + (j - (len(names) - 1) / 2) * (w + .04)
            b, o = d.loc[n, "saving_vs_no_battery_15yr_M"], d.loc[n, "avoided_outage_15yr_M"]
            ax.bar(x, b, color=col[n], edgecolor="white", lw=1.2, width=w)
            ax.bar(x, o, bottom=b, facecolor=SHED, edgecolor="white", hatch="////", lw=1.2, width=w)
            lo, hi = d.loc[n, "total_value_15yr_M_min"], d.loc[n, "total_value_15yr_M_max"]
            ax.errorbar(x, b + o, yerr=[[b + o - lo], [hi - b - o]], color=INK, lw=1.2, capsize=4, zorder=4)
            ax.text(x, hi + 1, f"${b + o:.0f}M\nNPV ${d.loc[n, 'total_value_pv_M']:.0f}M", ha="center",
                    va="bottom", fontsize=8, color=INK)
        nb = d.loc["No BESS"]
        what = (f"{', '.join(map(str, base_years))} weather, each with its own prices" if s == "base" else
                f"{H} weather (heat wave), {', '.join(map(str, base_years))} prices")
        xl.append(f"{SETS[s]}\n{what}\nno battery sheds {nb.unserved_mwh_15yr:,.0f} MWh over 15 yr "
                  f"(${nb.outage_cost_voll_15yr_M:.1f}M)")
    ax.set_xticks(range(len(SETS))); ax.set_xticklabels(xl, fontsize=8.5)
    style(ax); ax.grid(axis="x", visible=False)
    ax.set_ylabel("15-year value vs no battery, nominal $M"); ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=col[n], label=f"{n}: bill saving") for n in names]
    h.append(Patch(facecolor=SHED, edgecolor="white", hatch="////", label=f"avoided outage cost (VOLL ${site.voll:,.0f}/MWh)"))
    h.append(Line2D([], [], color=INK, lw=1.2, marker="_", ms=8, label="range across the 3 years averaged"))
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Battery value in a typical year vs a heat-wave year, {rate:.2%}/yr load growth (2027-2041, nominal $)",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "Same prices in both cases, so the difference is the weather. NPV = present value of "
             "bill saving + avoided outage minus battery cost.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=160); plt.close(fig)


def shed_chart(rows, names, col, rates, gp, H, path):
    """MWh shed per year vs load level: no battery and each finalist, base (solid) vs heat wave (dashed)."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for s, ls in (("base", "-"), ("heatwave", "--")):
        r = rows[rows["set"] == s].groupby(["battery", "growth"]).unserved_mwh.mean().reset_index()
        for c in ["No BESS"] + names:
            d = r[r.battery == c].sort_values("growth")
            ax.plot(d.growth, d.unserved_mwh, ls, marker="o", ms=4.5, lw=2, color=col[c], mec="white", mew=1)
            last = d.iloc[-1]
            if c == "No BESS" or last.unserved_mwh > 0.5:
                ax.annotate(f"{last.unserved_mwh:,.0f} MWh", (last.growth, last.unserved_mwh), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=col[c])
    top = ax.get_ylim()[1]
    for k, r in enumerate(rates):
        if r <= 0:
            continue
        g41 = gp[r][-1]
        ax.axvline(g41, color=INK2, lw=.8, ls=":")
        ax.text(g41, top * (.97 - .06 * k), f" 2041 at {r:.2%}/yr\n (x{g41:.2f})", fontsize=7.5, color=INK2, va="top")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col[c], lw=2, label="no battery" if c == "No BESS" else c) for c in ["No BESS"] + names]
    h += [Line2D([], [], color=INK, lw=2, ls="-", label="base case weather (2023-2025 avg)"),
          Line2D([], [], color=INK, lw=2, ls="--", label=f"heat-wave weather ({H})")]
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper left")
    style(ax); ax.set_xlim(right=ax.get_xlim()[1] + .03)
    ax.set_xlabel("campus load relative to 2025"); ax.set_ylabel("load shed per year, MWh")
    fig.suptitle("Load shed at the 54 MW import limit as campus load grows", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "Year-long dispatch at each load level. Lines at 0 = no load shed. Both finalists keep "
             "campus under the limit unless a line leaves zero.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=160); plt.close(fig)


def heat_window(df, H, level, site):
    """Days around the hottest Jul-Sep day of year H that would exceed the import limit at `level`, +1 day each side."""
    y = df.loc[f"{H}-07-01":f"{H}-09-30"]
    y = y[~y.index.normalize().isin(m.OUTAGE_DAYS)]
    dmax = y.total_mw.groupby(y.index.normalize()).max() * level
    pk = dmax.idxmax()
    near = dmax[(dmax.index >= pk - pd.Timedelta(days=7)) & (dmax.index <= pk + pd.Timedelta(days=7))]
    over = near[near > site.import_limit_mw].index
    start, end = (over.min(), over.max()) if len(over) else (pk, pk)
    return start - pd.Timedelta(days=1), end + pd.Timedelta(days=1)


def dispatch_chart(df, H, P, a, names, col, site, level, year_lab, path):
    start, end = heat_window(df, H, level, site)
    win = df.loc[start:end + pd.Timedelta(hours=23, minutes=45)]
    pr = shifted_prices(df.index, H, P, a.out)
    runs = {}
    for c in ["No BESS"] + names:
        b = m.Battery("No BESS", 0, 4) if c == "No BESS" else m.battery_from_name(c)
        _, s = m.run_period(win, pr, b, site, mode="cost", load_scale=level, keep_series=True)
        runs[c] = (b, s)
    nb = runs["No BESS"][1]
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    lim = site.import_limit_mw
    a1.plot(nb.index, nb.load, color=INK, lw=1.3, label=f"campus load (x{level:.2f} of {H})")
    a1.axhline(lim, color="#d03b3b", lw=1, ls="--", label=f"{lim:.0f} MW import limit")
    a1.fill_between(nb.index, lim, nb.load, where=nb.load > lim, color=SHED, alpha=.8, lw=0,
                    label=f"shed with no battery: {nb.unserved.sum() * .25:,.0f} MWh "
                          f"(${nb.unserved.sum() * .25 * site.voll / 1e6:.1f}M at VOLL)")
    a1.set_ylabel("MW"); a1.set_ylim(25, max(nb.load.max(), lim) + 6)
    a1.legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
    a1.set_title("Campus load vs the import limit. With either battery: " +
                 ", ".join(f"{c} sheds {runs[c][1].unserved.sum() * .25:,.0f} MWh" for c in names),
                 loc="left", fontsize=10)
    for c in names:
        s = runs[c][1]
        a2.plot(s.index, s.discharge - s.charge, color=col[c], lw=1.1, label=c)
        b = runs[c][0]
        a3.plot(s.index, 100 * s.soc / b.energy_mwh, color=col[c], lw=1.5, label=c)
    a2.axhline(0, color=INK2, lw=.6)
    a2.set_ylabel("MW (+ discharge)"); a2.legend(frameon=False, fontsize=8, loc="upper left")
    a2.set_title("Battery output", loc="left", fontsize=10)
    a3.set_ylabel("% of rated MWh"); a3.set_ylim(0, 100); a3.legend(frameon=False, fontsize=8, loc="lower left")
    a3.set_title("State of charge", loc="left", fontsize=10)
    for ax in (a1, a2, a3):
        style(ax)
    import matplotlib.dates as mdates
    a3.xaxis.set_major_locator(mdates.DayLocator()); a3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle(f"The {H} heat wave at {year_lab} load: can each battery keep campus under the limit?",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.925, f"{start:%b %d} - {end:%b %d} {H} load shape scaled x{level:.2f}, {P} prices on the same dates. "
             "Least-cost dispatch over the window (demand charge, RA commitment, shed priced at VOLL);\n"
             "the battery ends the window at the charge it started with.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160); plt.close(fig)
    return {c: runs[c][1].unserved.sum() * .25 for c in runs}, (start, end)


def table_png(tab, title, note, path):
    fig, ax = plt.subplots(figsize=(13, 0.4 * len(tab) + 0.9))
    ax.axis("off")
    t = ax.table(cellText=tab.values, rowLabels=tab.index, colLabels=tab.columns, cellLoc="center",
                 rowLoc="left", loc="center", colLoc="center", bbox=[0.3, 0, 0.7, 1])
    t.auto_set_font_size(False); t.set_fontsize(9)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
    ax.set_title(title, loc="left", x=-0.0, fontsize=12, pad=14)
    ax.text(0, -0.08, note, transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)


def main():
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    site, ec = m.Site(), m.Econ()
    m.apply_ra(site, a.ra)
    names = [s.strip() for s in a.batteries.split(",")]
    col = dict(zip(names, BAT_COL)); col["No BESS"] = NB_COL
    levels = [round(float(x), 6) for x in a.levels.split(",")]
    rates = [float(r) for r in a.rates.split(",")]
    if a.rate not in rates:
        rates.append(a.rate)
    gp = {r: m.growth_path(r, ec, a.year) for r in rates}
    base_years = [int(y) for y in a.base_years.split(",")]
    H = a.heat_year
    need = ["No BESS"] + names

    # base: same caches as bill_co2.py; heat wave: H load with each base year's prices
    state, rows, tots = {}, [], []
    for s in SETS:
        for y in base_years:
            if s == "base":
                r_ = bc.weather_rows(y, a, names, levels, site, need, state)
            else:
                r_ = heat_rows(H, y, a, names, levels, site, state)
            rows.append(r_.assign(set=s, sample=y))
            for r in rates:
                _, tot = bc.bill(r_, names, gp[r], site, ec)
                tots.append(tot.assign(set=s, sample=y, growth_rate=r))
    rows = pd.concat(rows, ignore_index=True)
    tw = pd.concat(tots, ignore_index=True)
    g = tw.groupby(["set", "growth_rate", "case"], sort=False)
    T = g[KEEP].mean()
    for k in ("total_value_15yr_M", "total_value_pv_M"):
        T[f"{k}_min"], T[f"{k}_max"] = g[k].min(), g[k].max()
    T = T.reset_index()
    T.round(3).assign(growth_rate=T.growth_rate).to_csv(f"{a.out}/stress_totals.csv", index=False)

    value_chart(T, names, col, a.rate, site, H, base_years, f"{a.out}/stress_value.png")
    shed_chart(rows, names, col, rates, gp, H, f"{a.out}/shed_vs_load.png")

    lvl = gp[a.rate][-1]
    year_lab = f"2041 ({a.rate:.2%}/yr growth)"
    disp = None
    if a.load:
        df = state.setdefault("df", m.load_stanford_file(a.load))
        disp, win = dispatch_chart(df, H, a.dispatch_prices, a, names, col, site, lvl, year_lab,
                                   f"{a.out}/heatwave_dispatch.png")
    else:
        print("heatwave_dispatch.png skipped: needs --load")

    # headline table at --rate
    R = T[T.growth_rate == a.rate].set_index(["set", "case"])
    one = rows.groupby(["set", "battery"]).apply(lambda d: bc.interp(d.groupby("growth", as_index=False)
                                                                     .unserved_mwh.mean(), "unserved_mwh", lvl))
    cols = {}
    for s in SETS:
        for n in names:
            v = R.loc[(s, n)]
            cols[f"{SETS[s]}\n{n}"] = [
                f"${v.saving_vs_no_battery_15yr_M:.1f}M", f"${v.avoided_outage_15yr_M:.1f}M",
                f"${v.total_value_15yr_M:.1f}M", f"${v.total_value_pv_M:.1f}M",
                f"{R.loc[(s, 'No BESS')].unserved_mwh_15yr:,.0f} -> {v.unserved_mwh_15yr:,.0f}",
                f"{one[(s, 'No BESS')]:,.0f} MWh (${one[(s, 'No BESS')] * site.voll / 1e6:.1f}M) -> "
                f"{one[(s, n)]:,.0f}"]
    tab = pd.DataFrame(cols, index=["15-yr bill saving", "15-yr avoided outage (VOLL)", "15-yr total value",
                                    "NPV (incl. VOLL)", "MWh shed over 15 yr: none -> battery",
                                    f"Shed in one year at 2041 load (x{lvl:.2f}): none -> battery"])
    tab.to_csv(f"{a.out}/stress_summary.csv")
    note = (f"{a.rate:.2%}/yr load growth, nominal $ over 2027-2041. Base = {', '.join(map(str, base_years))} weather "
            f"and prices, averaged. Heat-wave stress = {H} load shape with the same prices.")
    if disp:
        note += (f"\nHeat-wave window {win[0]:%b %d}-{win[1]:%b %d} at x{lvl:.2f} load: no battery sheds "
                 f"{disp['No BESS']:,.0f} MWh; " + ", ".join(f"{n} {disp[n]:,.1f} MWh" for n in names) + ".")
    table_png(tab, "Heat-wave stress test: headline numbers", note, f"{a.out}/stress_summary.png")
    pd.set_option("display.width", 200)
    print(tab.to_string())
    print(note)
    print(T[T.case != "No BESS"].round(2).to_string(index=False))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
