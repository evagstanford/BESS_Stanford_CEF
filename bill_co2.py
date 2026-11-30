"""
Bill comparison and CO2 for the finalist batteries (method in the finalists write-up).

BILL: Stanford's whole electricity bill per year 2027-2041, with and without each battery.
    No battery   = energy + B-20 demand charge
    With battery = energy + demand charge + battery cost - avoided RA
    battery cost = capex (net of ITC, incl. day-1 oversize) paid as a level loan payment at the
                   discount rate over the life, + O&M + augmentation top-ups in the year they occur
    Avoided RA is shown as a credit. Unserved load valued at VOLL is NOT a bill item; it is
    reported in separate columns (avoided outage cost).
    Nominal dollars, escalated at Econ.inflation. 15-yr totals are given undiscounted and as a
    present value; PV(no-battery bill - battery bill) = lifetime NPV without the VOLL benefit.

CO2: marginal emissions, per 15 min, from the year-long cost-optimal dispatch:
    CO2 change = sum charge(t) x MOER(t) - sum discharge(t) x MOER(t)    (+ = battery adds CO2)
    MOER = SGIP GHG signal, CAISO PG&E (data/moer_<year>_pge.csv, see README > Emissions).
    The year's MOER is held for every year unless --moer-decline is set (fractional decline per year).
    Needs annual runs WITH MOER loaded; they are solved here (No BESS + finalists x --levels,
    cached in <out>/co2_annual.csv) the first time. Without the MOER file the CO2 part is skipped.

Every growth case in --rates is computed; the per-year charts show --rate, and bill_growth.png
compares the 15-yr saving across all cases, split by component.

usage:
  python bill_co2.py --load "../261111 Electric Load Data Request.xlsx" --out results_bill_2025

Outputs (in --out): bill_by_year.csv, bill_totals.csv (one block per growth_rate), bill_by_year.png,
                    bill_growth.png, voll.png (outage cost at VOLL and total value);
                    with MOER: co2_annual.csv (cache), co2_by_year.csv, co2_totals.csv, co2_by_year.png
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", help="Stanford load file (needed only to solve the CO2 runs)")
ap.add_argument("--year", type=int, default=2025, help="price / load / MOER year")
ap.add_argument("--batteries", default="15 MW x 8h,34 MW x 4h")
ap.add_argument("--rates", default="0,0.009,0.0125,0.016",
                help="annual load growth cases: 0 = no-growth reference, then the EIA low / middle / high")
ap.add_argument("--rate", type=float, default=0.0125, help="growth case drawn in the per-year charts (EIA middle)")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3", help="load levels dispatched (interpolated)")
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv", help="annual runs for the bill")
ap.add_argument("--moer", default=None, help="MOER file (default data/moer_<year>_pge.csv)")
ap.add_argument("--moer-decline", type=float, default=0.0,
                help="MOER falls this fraction per year after --year (e.g. 0.03); 0 = held flat")
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--out", default="results_bill_2025")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BAT_COL = ["#00b894", "#6a4ce2", "#f2a600"]          # same slots as finalists.py
NB_COL = "#8c8c8c"
DIS, CHG = "#257de0", "#ec4647"
PARTS = [("energy", "energy (LMP)", "#257de0"), ("demand", "B-20 demand charge", "#6a4ce2"),
         ("battery_payment", "battery capex (loan payment)", "#f47230"),
         ("om_topups", "O&M + augmentation top-ups", "#ee7fac"), ("ra_credit", "avoided RA (credit)", "#00b894")]
CAR_T_PER_YR = 4.6   # t CO2 per typical passenger vehicle per year (EPA GHG equivalencies)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})


def style(ax):
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def interp(rows, col, g):
    rows = rows.drop_duplicates("growth").sort_values("growth")
    return np.interp(g, rows.growth.values.astype(float), rows[col].values.astype(float))


def bill(cache, names, g, site, ec):
    """Per-year nominal bill for No BESS and each battery, plus 15-yr totals."""
    t = np.arange(1, ec.years + 1)
    years = ec.start_year + t - 1
    esc = (1 + ec.inflation) ** (t - 1)
    disc = 1 / (1 + ec.discount) ** t
    r, n = ec.discount, ec.years
    annuity = r / (1 - (1 + r) ** -n)                      # level payment per $ of capex
    nb = cache[cache.battery == "No BESS"]
    rows, totals = [], []

    def add(case, energy, demand, pay, om, top, ra, unserved):
        total = energy + demand + pay + om + top - ra
        df = pd.DataFrame(dict(case=case, year=years, load_x=g, energy=energy, demand=demand,
                               battery_payment=pay, om=om, topups=top, om_topups=om + top, ra_credit=-ra,
                               total=total, unserved_mwh=unserved, outage_cost_voll=unserved * site.voll * esc))
        rows.append(df)
        return df

    def pv(d, col="total"):
        """PV at the discount rate: costs at year end, except top-ups, paid at the start of their
        year (as in lifetime_npv)."""
        v = d[col].values - (d.topups.values if col == "total" else 0)
        return float(np.sum(v * disc) + (np.sum(d.topups.values * disc * (1 + r)) if col == "total" else 0)) / 1e6

    base = add("No BESS", interp(nb, "energy_cost_M", g) * 1e6 * esc, interp(nb, "demand_charge_M", g) * 1e6 * esc,
               0 * g, 0 * g, 0 * g, 0 * g, interp(nb, "unserved_mwh", g))
    totals.append(dict(case="No BESS", npv_M=np.nan))
    for name in names:
        b = m.battery_from_name(name)
        rb = cache[cache.battery == name]
        life = m.lifetime_npv(rb, b, g, site, ec, by_year=True)
        y = life["by_year"]
        op = y[y.year >= ec.start_year].reset_index(drop=True)
        capex_net = -y.capex.sum()
        df = add(name, interp(rb, "energy_cost_M", g) * 1e6 * esc, interp(rb, "demand_charge_M", g) * 1e6 * esc,
                 np.full(n, capex_net * annuity), -op.om.values, -op.augmentation.values, op.ra.values,
                 interp(rb, "unserved_mwh", g))
        # consistency with the NPV model: bill difference = energy + demand + RA - O&M - top-ups - capex
        pv_sav = pv(base) - pv(df)
        pv_no_voll = life["npv"] - life["pv_reliability"]
        assert abs(pv_sav - pv_no_voll) < 0.01, (name, pv_sav, pv_no_voll)
        totals.append(dict(case=name, npv_M=life["npv"], npv_without_voll_M=pv_no_voll,
                           capex_net_M=capex_net / 1e6, annual_payment_M=capex_net * annuity / 1e6,
                           payback_year=next((int(yy) for yy, c in zip(y.year, y.net.cumsum()) if c >= 0), None)))
    out = pd.concat(rows, ignore_index=True)
    tot = []
    for c in ["No BESS"] + names:
        d = out[out.case == c]
        row = dict(case=c)
        for k in ["energy", "demand", "battery_payment", "om", "topups", "om_topups", "ra_credit", "total",
                  "outage_cost_voll"]:
            row[f"{k}_15yr_M"] = d[k].sum() / 1e6
        row["total_pv_M"] = pv(d)
        row["outage_cost_voll_pv_M"] = pv(d, "outage_cost_voll")
        row["unserved_mwh_15yr"] = d.unserved_mwh.sum()
        tot.append(row)
    tot = pd.DataFrame(tot).merge(pd.DataFrame(totals), on="case", how="left")
    nbt = tot.set_index("case").loc["No BESS"]
    tot["saving_vs_no_battery_15yr_M"] = nbt.total_15yr_M - tot.total_15yr_M
    tot["saving_vs_no_battery_pv_M"] = nbt.total_pv_M - tot.total_pv_M
    # avoided outage cost (unserved load at VOLL) is outside the bill; total value = bill saving + it
    tot["avoided_outage_15yr_M"] = nbt.outage_cost_voll_15yr_M - tot.outage_cost_voll_15yr_M
    tot["avoided_outage_pv_M"] = nbt.outage_cost_voll_pv_M - tot.outage_cost_voll_pv_M
    tot["total_value_15yr_M"] = tot.saving_vs_no_battery_15yr_M + tot.avoided_outage_15yr_M
    tot["total_value_pv_M"] = tot.saving_vs_no_battery_pv_M + tot.avoided_outage_pv_M
    return out, tot


def bill_chart(by, tot, names, col, rate, ec, year, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for c in ["No BESS"] + names:
        d = by[by.case == c]
        a1.plot(d.year, d.total / 1e6, "-o", ms=4.5, lw=2, color=col[c], mec="white", mew=1,
                label="no battery" if c == "No BESS" else c)
    for yy in sorted(by.loc[by.topups > 0, "year"].unique()):
        top = by[(by.year == yy) & (by.case != "No BESS")].total.max() / 1e6
        a1.annotate("augmentation\ntop-ups", (yy, top), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK2)
    a1.set_ylabel("electricity bill per year, nominal $M"); a1.set_xticks(by.year.unique()[::2]); style(a1)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.set_title("Total bill each year (energy + demand charge + battery cost - avoided RA)", loc="left", fontsize=10)
    cases = ["No BESS"] + names
    x = np.arange(len(cases))
    up, dn = np.zeros(len(cases)), np.zeros(len(cases))
    T = tot.set_index("case").loc[cases]
    for k, lab, c in PARTS:
        v = T[f"{k}_15yr_M"].values
        a2.bar(x, np.clip(v, 0, None), bottom=up, color=c, edgecolor="white", lw=1.5, width=.6, label=lab)
        a2.bar(x, np.clip(v, None, 0), bottom=dn, color=c, edgecolor="white", lw=1.5, width=.6)
        up += np.clip(v, 0, None); dn += np.clip(v, None, 0)
    a2.scatter(x, T.total_15yr_M, color=INK, s=28, zorder=5, label="net bill")
    for xi, c in zip(x, cases):
        s = f"${T.loc[c, 'total_15yr_M']:.0f}M"
        if c != "No BESS":
            s += f"\nsaves ${T.loc[c, 'saving_vs_no_battery_15yr_M']:.0f}M"
        a2.text(xi + .33, T.loc[c, "total_15yr_M"], s, va="center", fontsize=8, color=INK)
    a2.axhline(0, color=INK, lw=.8)
    a2.set_xticks(x); a2.set_xticklabels(["no battery"] + names); a2.set_xlim(-.5, len(cases) - .1)
    a2.set_ylabel("15-year total, nominal $M"); style(a2); a2.grid(axis="x", visible=False)
    a2.set_title("15-year totals by component (2027-2041)", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3)
    fig.suptitle(f"Stanford's electricity bill with and without a battery, {rate:.2%}/yr load growth "
                 f"({year} prices, escalated {ec.inflation:.1%}/yr)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, f"Capex paid as a level {ec.discount:.0%}, {ec.years}-yr loan payment; avoided RA shown as a credit. "
             "Avoided unserved load (valued at VOLL) is not a bill item and is excluded; see bill_totals.csv.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=160); plt.close(fig)


SAVE_PARTS = [("energy", "energy (LMP)", "#257de0"), ("demand", "B-20 demand charge", "#6a4ce2"),
              ("ra_credit", "avoided RA", "#00b894"), ("battery_payment", "battery capex (loan payment)", "#f47230"),
              ("om_topups", "O&M + augmentation top-ups", "#ee7fac")]


def growth_chart(tot, names, col, ec, year, path):
    """15-yr nominal saving vs no battery, split by component, for every growth case."""
    rates = sorted(tot.growth_rate.unique())
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    w = 0.36
    xt, xl = [], []
    for i, r in enumerate(rates):
        T = tot[tot.growth_rate == r].set_index("case")
        nb = T.loc["No BESS"]
        for j, n in enumerate(names):
            x = i + (j - (len(names) - 1) / 2) * (w + .04)
            up = dn = 0.0
            for k, lab, c in SAVE_PARTS:
                v = nb[f"{k}_15yr_M"] - T.loc[n, f"{k}_15yr_M"]          # saving: + helps Stanford
                if v >= 0:
                    ax.bar(x, v, bottom=up, color=c, edgecolor="white", lw=1.2, width=w,
                           label=lab if (i == 0 and j == 0) else None); up += v
                else:
                    ax.bar(x, v, bottom=dn, color=c, edgecolor="white", lw=1.2, width=w,
                           label=lab if (i == 0 and j == 0) else None); dn += v
            net = T.loc[n, "saving_vs_no_battery_15yr_M"]
            ax.scatter(x, net, color=INK, s=30, zorder=5, label="net saving" if (i == 0 and j == 0) else None)
            ax.text(x, up + 2, f"{n}\nnet ${net:.0f}M", ha="center", va="bottom", fontsize=7.5, color=INK)
        xt.append(i)
        shed = nb["unserved_mwh_15yr"]
        xl.append(f"{r:.2%}/yr" + (" (no growth)" if r == 0 else "") +
                  (f"\nno battery sheds {shed:,.0f} MWh\n(${nb['outage_cost_voll_15yr_M']:.1f}M at VOLL, not in bill)"
                   if shed > 1 else "\nno load shed"))
    ax.axhline(0, color=INK, lw=.8); style(ax); ax.grid(axis="x", visible=False)
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_ylabel("15-year saving vs no battery, nominal $M")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    ax.legend(frameon=False, fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(.5, -.2))
    fig.suptitle(f"15-year bill saving by load growth (2027-2041, {year} prices, escalated {ec.inflation:.1%}/yr)",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "Above zero: what the battery saves (energy, demand charge, avoided RA). Below zero: what it costs "
             f"(capex as a level {ec.discount:.0%}, {ec.years}-yr loan payment; O&M and top-ups). Dot = net saving.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160); plt.close(fig)


GROWTH_COL = ["#c9c9c9", "#9fc6f0", "#257de0", "#1757ac"]     # 0 % gray, then light -> dark blue
SHED = "#f2a600"


def voll_chart(by, tot, names, col, site, ec, year, path):
    """Left: outage cost with no battery per year, by growth case. Right: 15-yr total value per
    finalist = bill saving + avoided outage cost."""
    rates = sorted(tot.growth_rate.unique())
    gcol = dict(zip(rates, GROWTH_COL[-len(rates):] if len(rates) <= len(GROWTH_COL) else None))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for r in rates:
        d = by[(by.growth_rate == r) & (by.case == "No BESS")]
        a1.plot(d.year, d.outage_cost_voll / 1e6, "-o", ms=4.5, lw=2, color=gcol[r], mec="white", mew=1)
        t = tot[(tot.growth_rate == r) & (tot.case == "No BESS")].iloc[0]
        lab = f"{r:.2%}/yr: " + (f"{t.unserved_mwh_15yr:,.0f} MWh, ${t.outage_cost_voll_15yr_M:.1f}M"
                                  if t.unserved_mwh_15yr > 1 else "no load shed")
        a1.annotate(lab, (d.year.iloc[-1], d.outage_cost_voll.iloc[-1] / 1e6), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    shed_b = tot[(tot.case != "No BESS")].unserved_mwh_15yr.max()
    a1.text(.02, .97, "With either finalist:\n" + ("no load shed in any year or growth case" if shed_b < 1
                                                   else f"up to {shed_b:,.0f} MWh shed"),
            transform=a1.transAxes, va="top", fontsize=8.5, color=INK)
    a1.set_xlim(right=a1.get_xlim()[1] + 4.2)
    a1.set_xticks(by.year.unique()[::2]); style(a1)
    a1.set_ylabel("outage cost per year, nominal $M")
    a1.set_title(f"No battery: load shed at the 54 MW limit x VOLL (${site.voll:,.0f}/MWh)", loc="left", fontsize=10)
    w = 0.36
    xt, xl = [], []
    for i, r in enumerate(rates):
        T = tot[tot.growth_rate == r].set_index("case")
        for j, n in enumerate(names):
            x = i + (j - (len(names) - 1) / 2) * (w + .04)
            b, o = T.loc[n, "saving_vs_no_battery_15yr_M"], T.loc[n, "avoided_outage_15yr_M"]
            a2.bar(x, b, color=col[n], edgecolor="white", lw=1.2, width=w)
            a2.bar(x, o, bottom=b, facecolor=SHED, edgecolor="white", hatch="////", lw=1.2, width=w)
            a2.text(x, b + o + 1, f"${b + o:.0f}M", ha="center", va="bottom", fontsize=8, color=INK)
        xt.append(i); xl.append(f"{r:.2%}/yr" + ("\n(no growth)" if r == 0 else ""))
    a2.set_xticks(xt); a2.set_xticklabels(xl); style(a2); a2.grid(axis="x", visible=False)
    a2.set_ylabel("15-year value vs no battery, nominal $M")
    a2.set_ylim(top=a2.get_ylim()[1] * 1.08)
    a2.set_title("Total value = bill saving + avoided outage cost", loc="left", fontsize=10)
    from matplotlib.patches import Patch
    h = [Patch(color=col[n], label=f"{n}: bill saving") for n in names]
    h.append(Patch(facecolor=SHED, edgecolor="white", hatch="////", label="avoided outage cost (VOLL)"))
    a2.legend(handles=h, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Value of lost load: what the battery avoids beyond the bill (2027-2041, {year} weather, "
                 f"escalated {ec.inflation:.1%}/yr)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "VOLL is the cost of an outage to campus, not money paid to a utility, so it is kept out of the bill. "
             "Shedding grows quickly with load: the battery's value moves from the bill to reliability.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=160); plt.close(fig)


def co2(rows, names, g, years, year, decline):
    f = (1 - decline) ** (years - year)                   # MOER scaling by calendar year
    out = []
    for name in names:
        rb = rows[rows.battery == name]
        ch = interp(rb, "charge_co2_t", g) * f
        dis = interp(rb, "discharge_co2_t", g) * f
        chk = interp(rb, "avoided_emissions_t", g) * f     # = discharge - charge, with load fixed
        assert np.allclose(dis - ch, chk, atol=1.0), name
        out.append(pd.DataFrame(dict(case=name, year=years, load_x=g, moer_factor=f,
                                     charged_mwh=interp(rb, "charged_mwh", g), discharged_mwh=interp(rb, "discharged_mwh", g),
                                     moer_charging=interp(rb, "moer_charging", g) * f,
                                     moer_discharging=interp(rb, "moer_discharging", g) * f,
                                     co2_added_charging_t=ch, co2_avoided_discharging_t=dis,
                                     co2_change_t=ch - dis)))
    by = pd.concat(out, ignore_index=True)
    tot = by.groupby("case", sort=False).agg(co2_added_charging_t=("co2_added_charging_t", "sum"),
                                             co2_avoided_discharging_t=("co2_avoided_discharging_t", "sum"),
                                             co2_change_t=("co2_change_t", "sum"),
                                             avg_change_t_per_yr=("co2_change_t", "mean")).reset_index()
    tot["cars_off_road_equiv"] = -tot.avg_change_t_per_yr / CAR_T_PER_YR
    return by, tot


def co2_chart(by, names, col, rate, year, decline, path):
    fig, axs = plt.subplots(1, len(names), figsize=(6.2 * len(names), 4.6), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, names):
        d = by[by.case == n]
        ax.bar(d.year, d.co2_added_charging_t / 1e3, color=CHG, alpha=.75, width=.75, edgecolor="white",
               label="added by charging (charge x MOER)")
        ax.bar(d.year, -d.co2_avoided_discharging_t / 1e3, color=DIS, alpha=.75, width=.75, edgecolor="white",
               label="avoided by discharging (discharge x MOER)")
        ax.plot(d.year, d.co2_change_t / 1e3, "-o", color=INK, ms=4.5, lw=1.8, mec="white", mew=1,
                label="net change (+ = more CO2)")
        ax.axhline(0, color=INK, lw=.8); style(ax); ax.grid(axis="x", visible=False)
        net = d.co2_change_t.sum()
        ax.set_title(f"{n}: net {net:+,.0f} t CO2 over 15 yr ({net / len(d):+,.0f} t/yr)\n"
                     f"average MOER {d.moer_charging.mean():.0f} kg/MWh while charging, "
                     f"{d.moer_discharging.mean():.0f} while discharging",
                     loc="left", fontsize=9)
        ax.set_xticks(d.year.values[::2])
    axs[0].set_ylabel("thousand t CO2 per year")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, .9))
    mo = "held at its " + str(year) + " values" if decline == 0 else f"falling {decline:.0%}/yr after {year}"
    fig.suptitle(f"Marginal CO2 from the cost-optimal dispatch, {rate:.2%}/yr load growth (SGIP MOER, PG&E, {mo})",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=160); plt.close(fig)


def main():
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    site, ec = m.Site(), m.Econ()
    names = [s.strip() for s in a.batteries.split(",")]
    col = dict(zip(names, BAT_COL)); col["No BESS"] = NB_COL
    levels = [round(float(x), 6) for x in a.levels.split(",")]
    rates = [float(r) for r in a.rates.split(",")]
    if a.rate not in rates:
        rates.append(a.rate)
    gp = {r: m.growth_path(r, ec, a.year) for r in rates}
    years = np.arange(ec.start_year, ec.start_year + ec.years)

    # ------------------------------------------------------------ bill, every growth case
    cache = pd.read_csv(a.cache)
    cache = cache[cache.growth.round(6).isin(levels) & cache.battery.isin(["No BESS"] + names)]
    bys, tots = [], []
    for r in rates:
        by, tot = bill(cache, names, gp[r], site, ec)
        bys.append(by.assign(growth_rate=r)); tots.append(tot.assign(growth_rate=r))
    by = pd.concat(bys, ignore_index=True); tot = pd.concat(tots, ignore_index=True)
    front = lambda d: d[["growth_rate"] + [c for c in d.columns if c != "growth_rate"]]
    front(by).round(0).assign(growth_rate=by.growth_rate).to_csv(f"{a.out}/bill_by_year.csv", index=False)
    front(tot).round(3).assign(growth_rate=tot.growth_rate).to_csv(f"{a.out}/bill_totals.csv", index=False)
    bill_chart(by[by.growth_rate == a.rate], tot[tot.growth_rate == a.rate], names, col, a.rate, ec, a.year,
               f"{a.out}/bill_by_year.png")
    growth_chart(tot, names, col, ec, a.year, f"{a.out}/bill_growth.png")
    voll_chart(by, tot, names, col, site, ec, a.year, f"{a.out}/voll.png")
    print(tot[["growth_rate", "case", "energy_15yr_M", "demand_15yr_M", "battery_payment_15yr_M", "om_topups_15yr_M",
               "ra_credit_15yr_M", "total_15yr_M", "saving_vs_no_battery_15yr_M", "saving_vs_no_battery_pv_M",
               "unserved_mwh_15yr", "outage_cost_voll_15yr_M"]].round(2).to_string(index=False))

    # ------------------------------------------------------------ CO2
    moer = a.moer or f"data/moer_{a.year}_pge.csv"
    if not os.path.exists(moer):
        print(f"\nCO2 skipped: no MOER file {moer} (see README > Emissions). Bill outputs written to {a.out}.")
        return
    if not a.load:
        raise SystemExit("--load is needed to solve the CO2 runs")
    df = m.load_stanford_file(a.load)
    pr = m.load_prices(f"data/lmp_{a.year}_dlap.csv", df.index, moer)
    miss = pr.loc[str(a.year), "co2"].isna().mean()
    print(f"\nMOER {moer}: {miss:.1%} of {a.year} intervals missing")
    bats = [m.Battery("No BESS", 0, 4)] + [m.battery_from_name(n) for n in names]
    rows = m.run_sizes_cached(f"{a.out}/co2_annual.csv", df.loc[str(a.year)], pr, site, bats, levels,
                              workers=a.workers or m.default_workers(0.6))
    rows = rows[rows.growth.round(6).isin(levels) & rows.battery.isin(names)]
    if rows.charge_co2_t.isna().any():
        raise SystemExit(f"{a.out}/co2_annual.csv has rows solved without MOER; delete it and rerun")
    cs = [co2(rows, names, gp[r], years, a.year, a.moer_decline) for r in rates]
    cby = pd.concat([c[0].assign(growth_rate=r) for c, r in zip(cs, rates)], ignore_index=True)
    ctot = pd.concat([c[1].assign(growth_rate=r) for c, r in zip(cs, rates)], ignore_index=True)
    front(cby).round(1).assign(growth_rate=cby.growth_rate).to_csv(f"{a.out}/co2_by_year.csv", index=False)
    front(ctot).round(1).assign(growth_rate=ctot.growth_rate).to_csv(f"{a.out}/co2_totals.csv", index=False)
    co2_chart(cby[cby.growth_rate == a.rate], names, col, a.rate, a.year, a.moer_decline, f"{a.out}/co2_by_year.png")
    print(ctot.round(0).to_string(index=False))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
