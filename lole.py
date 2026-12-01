"""
Reliability metrics: LOLE, LOLH, LOLP and EUE at Stanford's 54 MW import limit, 2027-2041, with no
battery and with each finalist, for the base case (2023-2025 weather) and the heat-wave stress case
(2022 load with 2023-2025 prices), as in heatwave_stress.py.

  LOLE  loss-of-load expectation, days/yr with any load shed. Planning standard: 0.1 day/yr (1 day in 10 yr).
  LOLH  loss-of-load hours, hours/yr with any load shed.
  EUE   expected unserved energy, MWh/yr.
  LOLP  loss-of-load probability: per day (= LOLE / 365) and per year (chance of at least one shed day).

No battery: load shed = max(0, load x growth - 54 MW) in each 15-min interval, over the same days the
dispatch model uses (outage days, data gaps and days without prices skipped). This matches the
model's No BESS runs exactly.

With a battery: the dispatch model sheds nothing unless the battery itself runs short (only 15 MW x 8h,
heat-wave weather, at x1.3 load). Those runs are re-solved here with the 15-min series kept, to count
hours. Battery availability is added with a forced outage rate f (fraction of time on forced outage):
on a day the battery is out, campus sheds what it would with no battery. With N = no-battery shed
days and B = days the battery itself sheds (B within N):
    LOLE = B + f (N - B)      (same form for LOLH and EUE)
    annual LOLP = 1 - (1 - f)^(N - B) if B = 0, else 1      (days independent)
Each day is treated as an independent draw; real outages can last several days, so the annual LOLP
is somewhat optimistic.

FOR: base 5.4 % = CPUC SERVM battery storage EFOR, RA 2024 study year (CPUC Energy Division,
"Workshop 9 outage rate slides", 2022-01-17, p. 4; built from NERC GADS records). Low 2.1 % = failure
to start only (1 - 97.9 % startup probability, same table). High 10.8 % = 2x base, an assumption for
early-life problems of a new installation (not sourced).

Operating-year load = growth path from 2025 (as bill_co2.py). Battery-own shed is interpolated
linearly between the dispatched load levels (--levels).

Outputs (in --out): lole_by_year.csv, lole_summary.csv/.png (2041, every growth rate), lole.png,
                    lole_battery_shed.csv (cache of the re-solved battery runs)

usage:
  python lole.py --load "../261111 Electric Load Data Request.xlsx" --out results_bill_2025
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m
import heatwave_stress as hs
from bill_co2 import INK, INK2, GRID, BAT_COL, NB_COL, SHED, style

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True, help="Stanford load file")
ap.add_argument("--year", type=int, default=2025, help="baseline year: growth is measured from it")
ap.add_argument("--base-years", default="2023,2024,2025")
ap.add_argument("--heat-year", type=int, default=2022)
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv", help="annual runs for --year")
ap.add_argument("--batteries", default="15 MW x 8h,34 MW x 4h")
ap.add_argument("--rates", default="0,0.009,0.0125,0.016")
ap.add_argument("--rate", type=float, default=0.0125, help="growth case drawn in lole.png")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3")
ap.add_argument("--for-base", type=float, default=0.054, help="battery forced outage rate (CPUC SERVM EFOR)")
ap.add_argument("--for-low", type=float, default=0.021, help="failure to start only")
ap.add_argument("--for-high", type=float, default=0.108, help="2x base (assumption)")
ap.add_argument("--standard", type=float, default=0.1, help="LOLE planning standard, days/yr")
ap.add_argument("--out", default="results_bill_2025")
ap.add_argument("--ra", default=None, help="avoided RA $/kW-month: \"Q3,other\" or one value; 0 = no RA (use a separate --out and --cache)")
DT = 0.25


def samples(a, df):
    """(set, sample label, run-cache path, price frame, load year) for every weather sample."""
    out = []
    for y in [int(v) for v in a.base_years.split(",")]:
        cache = a.cache if y == a.year else f"{a.out}/weather_{y}.csv"
        out.append(("base", str(y), cache, lambda y=y: m.load_prices(f"data/lmp_{y}_dlap.csv", df.index), y))
    H = a.heat_year
    for P in [int(v) for v in a.base_years.split(",")]:
        out.append(("heatwave", f"{H} load, {P} prices", f"{a.out}/heat_{H}load_{P}prices.csv",
                    lambda P=P: hs.shifted_prices(df.index, H, P, a.out), H))
    return out


def no_battery(days, g, lim):
    """Shed days, hours and MWh with no battery at load multiplier g."""
    d = h = e = 0.0
    for _, _, L, _ in days:
        s = np.maximum(L * g - lim, 0.0)
        if (s > 1e-6).any():
            d += 1; h += (s > 1e-6).sum() * DT; e += s.sum() * DT
    return d, h, e


def battery_shed(a, df, site, smp, names, levels):
    """Battery-own shed days / hours / MWh at each dispatched level; re-solves runs that shed."""
    path = f"{a.out}/lole_battery_shed.csv"
    have = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["sample", "battery", "growth"])
    rows = have.to_dict("records")
    done = {(r["sample"], r["battery"], round(float(r["growth"]), 6)) for r in rows}
    for s, lab, cache, prices, y in smp:
        c = pd.read_csv(cache)
        c = c[c.battery.isin(names) & c.growth.round(6).isin(levels)]
        for _, r in c.iterrows():
            k = (lab, r.battery, round(float(r.growth), 6))
            if k in done:
                continue
            if r.unserved_mwh <= 1e-6:
                rows.append(dict(sample=lab, battery=r.battery, growth=k[2], days=0.0, hours=0.0, mwh=0.0))
            else:
                print(f"re-solving {r.battery} x{r.growth:g}, {lab} (sheds {r.unserved_mwh:.1f} MWh) for shed hours")
                b = m.battery_from_name(r.battery)
                _, ser = m.run_period(df.loc[str(y)], prices(), b, site, mode="cost", load_scale=k[2], keep_series=True)
                u = ser.unserved
                dd = int((u.groupby(u.index.normalize()).sum() > 1e-6).sum())
                rows.append(dict(sample=lab, battery=r.battery, growth=k[2], days=float(dd),
                                 hours=float((u > 1e-6).sum() * DT), mwh=float(u.sum() * DT)))
                if abs(rows[-1]["mwh"] - r.unserved_mwh) > 0.05 or dd != r.days_with_shed:
                    print(f"  note: re-solve gives {rows[-1]['mwh']:.2f} MWh / {dd} days vs cache "
                          f"{r.unserved_mwh:.2f} MWh / {r.days_with_shed} days")
            done.add(k)
            pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def metrics(N, B, f):
    """(LOLE, LOLH, EUE, annual LOLP) with battery forced outage rate f. N, B: (days, hours, MWh)."""
    lole, lolh, eue = (b + f * (n - b) for n, b in zip(N, B))
    p_year = 1.0 if B[0] > 0.5 else (1 - (1 - f) ** max(N[0] - B[0], 0))
    return lole, lolh, eue, p_year


def lole_chart(Y, names, col, rate, a, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    floor = 1e-3
    for ax, (s, title) in zip(axes, hs.SETS.items()):
        d = Y[(Y["set"] == s) & (Y.growth_rate == rate)]
        nb = d[d.case == "No BESS"]
        ax.plot(nb.year, np.maximum(nb.lole_days, floor), "-o", color=NB_COL, lw=2.2, ms=4.5, mec="white",
                label="no battery")
        for n in names:
            b = d[d.case == n]
            ax.fill_between(b.year, np.maximum(b.lole_days_low, floor), np.maximum(b.lole_days_high, floor),
                            color=col[n], alpha=.15, lw=0)
            ax.plot(b.year, np.maximum(b.lole_days, floor), marker="o", color=col[n], lw=1.8, ms=4, mec="white",
                    label=f"{n} (FOR {a.for_base:.1%}; band {a.for_low:.1%}-{a.for_high:.1%})",
                    ls="-" if n == names[0] else (0, (4, 2)))
        ax.axhline(a.standard, color="#d03b3b", lw=1, ls="--")
        ax.text(d.year.min(), a.standard * 1.15, f"planning standard {a.standard:g} day/yr (1 day in 10 years)",
                fontsize=8, color="#d03b3b")
        ax.set_yscale("log"); ax.set_ylim(floor * 0.8, 60)
        ax.set_title(f"{title}: " + ("2023-2025 weather" if s == "base" else f"{a.heat_year} weather (heat wave)"),
                     loc="left", fontsize=10)
        ax.set_xticks(d.year.unique()[::2]); style(ax)
        last = nb.iloc[-1]
        ax.annotate(f"{last.lole_days:.0f} days\n{last.lolh_hours:.0f} h, {last.eue_mwh:.0f} MWh",
                    (last.year, max(last.lole_days, floor)), xytext=(-4, 10), textcoords="offset points",
                    ha="right", fontsize=8, color=INK)
    axes[0].set_ylabel("LOLE: days per year with load shed (log scale)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Loss-of-load expectation at the 54 MW import limit, {rate:.2%}/yr load growth",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "With a battery, load is shed only when the battery is on forced outage (or, at the highest "
             "loads, runs short). Values below 0.001 day/yr drawn at the bottom of the axis.\nThe two finalists "
             "overlap except where 15 MW x 8h runs short. Shaded band: forced outage rate "
             f"{a.for_low:.1%}-{a.for_high:.1%}.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=160); plt.close(fig)


def main():
    a = ap.parse_args()
    site, ec = m.Site(), m.Econ()
    m.apply_ra(site, a.ra)
    lim = site.import_limit_mw
    names = [s.strip() for s in a.batteries.split(",")]
    col = dict(zip(names, BAT_COL)); col["No BESS"] = NB_COL
    levels = [round(float(x), 6) for x in a.levels.split(",")]
    rates = [float(r) for r in a.rates.split(",")]
    if a.rate not in rates:
        rates.append(a.rate)
    years = np.arange(ec.start_year, ec.start_year + ec.years)
    df = m.load_stanford_file(a.load)
    smp = samples(a, df)
    bshed = battery_shed(a, df, site, smp, names, levels)

    out = []
    for s, lab, cache, prices, y in smp:
        days = m.collect_days(df.loc[str(y)], prices())
        # check: no-battery shed here = the dispatch model's No BESS runs
        c = pd.read_csv(cache)
        for _, r in c[(c.battery == "No BESS") & c.growth.round(6).isin(levels)].iterrows():
            d_, _, e_ = no_battery(days, r.growth, lim)
            if abs(e_ - r.unserved_mwh) > 0.05 or d_ != r.days_with_shed:
                print(f"  check {lab} x{r.growth:g}: {e_:.2f} MWh / {d_:.0f} days vs model "
                      f"{r.unserved_mwh:.2f} / {r.days_with_shed}")
        for rate in rates:
            for yr, g in zip(years, m.growth_path(rate, ec, a.year)):
                N = no_battery(days, g, lim)
                out.append(dict(set=s, sample=lab, growth_rate=rate, year=yr, load_x=g, case="No BESS",
                                lole_days=N[0], lolh_hours=N[1], eue_mwh=N[2],
                                lolp_year=float(N[0] > 0.5), lole_days_low=N[0], lole_days_high=N[0]))
                for n in names:
                    bb = bshed[(bshed["sample"] == lab) & (bshed.battery == n)].sort_values("growth")
                    B = tuple(float(np.interp(g, bb.growth, bb[k])) for k in ("days", "hours", "mwh"))
                    lo, hi = metrics(N, B, a.for_low)[0], metrics(N, B, a.for_high)[0]
                    lole, lolh, eue, py = metrics(N, B, a.for_base)
                    out.append(dict(set=s, sample=lab, growth_rate=rate, year=yr, load_x=g, case=n,
                                    lole_days=lole, lolh_hours=lolh, eue_mwh=eue, lolp_year=py,
                                    lole_days_low=lo, lole_days_high=hi))
    W = pd.DataFrame(out)
    Y = (W.groupby(["set", "growth_rate", "year", "case"], sort=False)
          [["load_x", "lole_days", "lolh_hours", "eue_mwh", "lolp_year", "lole_days_low", "lole_days_high"]]
          .mean().reset_index())
    Y["lolp_day"] = Y.lole_days / 365
    Y.round(5).to_csv(f"{a.out}/lole_by_year.csv", index=False)
    lole_chart(Y, names, col, a.rate, a, f"{a.out}/lole.png")

    # first year the no-battery / battery case misses the standard
    S = Y[Y.year == years[-1]].copy()
    first = (Y[Y.lole_days > a.standard].groupby(["set", "growth_rate", "case"]).year.min()
             .rename("first_year_over_standard"))
    S = S.merge(first, on=["set", "growth_rate", "case"], how="left")
    S.round(4).to_csv(f"{a.out}/lole_summary.csv", index=False)

    tab = {}
    for s, title in hs.SETS.items():
        for rate in rates:
            if rate == 0:
                continue
            row = []
            for c in ["No BESS"] + names:
                r = S[(S["set"] == s) & (S.growth_rate == rate) & (S.case == c)].iloc[0]
                fy = "" if np.isnan(r.first_year_over_standard) else f"; over 0.1 from {r.first_year_over_standard:.0f}"
                row.append(f"{r.lole_days:.2f} d, {r.lolh_hours:.1f} h, {r.eue_mwh:.1f} MWh\n"
                           f"P(shed in yr) {r.lolp_year:.0%}{fy}")
            tab[f"{title}, {rate:.2%}/yr (x{S[S.growth_rate == rate].load_x.iloc[0]:.2f})"] = row
    tab = pd.DataFrame(tab, index=["no battery"] + names).T
    fig, ax = plt.subplots(figsize=(14, 0.62 * len(tab) + 1.2))
    ax.axis("off")
    t = ax.table(cellText=tab.values, rowLabels=tab.index, colLabels=tab.columns, cellLoc="center",
                 rowLoc="left", loc="center", bbox=[0.25, 0, 0.75, 1])
    t.auto_set_font_size(False); t.set_fontsize(8.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
    ax.set_title("Reliability in 2041: LOLE (days/yr), LOLH (hours/yr), EUE (MWh/yr) and annual LOLP",
                 loc="left", fontsize=12, pad=14)
    ax.text(0, -0.06, f"Battery forced outage rate {a.for_base:.1%} (CPUC SERVM battery EFOR, RA 2024 study). "
            f"Standard: {a.standard:g} day/yr. Annual LOLP = chance of at least one shed day, days independent.",
            transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    fig.savefig(f"{a.out}/lole_summary.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    pd.set_option("display.width", 220)
    print(tab.to_string())
    print("done ->", a.out)


if __name__ == "__main__":
    main()
