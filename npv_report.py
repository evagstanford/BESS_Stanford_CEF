"""
15-yr NPV from an annual_summary.csv, with the benefit stack split out and an
RA-price sensitivity.

Stanford buys energy through Direct Access (priced here at DLAP LMP) and pays PG&E
B-20 Transmission delivery charges. Exports earn $0. RA value = Stanford's avoided
RA procurement as its own DA load-serving entity: credited only for the MW the battery
actually holds through 4-9 PM every day of the month (from the dispatch), priced by
an RA schedule (base: $38/kW-mo Jul-Sep, $14 other months, ~$20 annual average).

usage (re-uses existing results, no LP re-run):
  python npv_report.py results_2025 [results_2024 ...]
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m

# RA schedules, $/kW-month as (Jul-Sep, other months). Sources: user-supplied estimate
# (38/14 seasonal; 18-25 flat). CPUC: system RA ~$14 (2023) -> ~$26 (2024).
RA_SCHEMES = {"$0": (0, 0), "$5 flat (DR, net)": (5, 5), "$14 flat": (14, 14),
              "$38 Q3 / $14 other": (38, 14), "$25 flat": (25, 25)}
RA_BASE = "$38 Q3 / $14 other"   # = Site.ra_q3/other_per_kw_month, used in the dispatch

# reference categorical palette (dataviz skill), slots in fixed order
C_ENERGY, C_RA, C_REL = "#257de0", "#00b894", "#f2a600"
C_DEM = "#6a4ce2"
C_OM, C_CAPEX = "#f47230", "#9a9a9a"
C_AUG = "#ee7fac"    # categorical slot 5 (magenta)
INK, INK2 = "#191919", "#666666"


def pv_factor(ec: m.Econ, fade=True):
    yr = np.arange(1, ec.years + 1)
    f = (1 + ec.inflation) ** (yr - 1) / (1 + ec.discount) ** yr
    if fade:
        f = f * (1 - ec.degradation_per_yr) ** (yr - 1)
    return f.sum()


def npv_table(annual: pd.DataFrame, site: m.Site, econ: m.Econ = None) -> pd.DataFrame:
    """econ: base finance/augmentation settings (default m.Econ()); ITC is swept 0 / 30 %."""
    import dataclasses
    econ = econ or m.Econ()
    rows = []
    for _, r in annual[annual.battery != "No BESS"].iterrows():
        b = m.battery_from_name(r.battery)
        for ra, (rs, ro) in RA_SCHEMES.items():
            ra_val = (r["ra_mw_months_q3"] * rs + r["ra_mw_months_other"] * ro) * 1000
            for itc in (0.0, 0.30):
                ec = dataclasses.replace(econ, itc=itc)
                dem = r.get("demand_savings_k$", 0.0) * 1000
                v = m.npv(b, r["energy_savings_k$"] * 1000, r["avoided_unserved_mwh"], site, ec,
                          annual_demand_savings=dem, annual_ra_value=ra_val,
                          cycles_per_yr=r["cycles"])
                fs, f = pv_factor(ec, True), pv_factor(ec, False)
                rows.append(dict(
                    growth=r.growth, battery=b.name, ra_scheme=ra, itc=itc,
                    ra_credited_mw_avg=(r["ra_mw_months_q3"] + r["ra_mw_months_other"]) / 12,
                    capex=v["capex"] / 1e6, capex_net=v["capex_net"] / 1e6,
                    energy_savings_yr=r["energy_savings_k$"] / 1e3, demand_savings_yr=dem / 1e6,
                    ra_value_yr=v["ra_value"] / 1e6, reliability_value_yr=v["reliability_value"] / 1e6,
                    om_yr=v["om"] / 1e6,
                    pv_energy=r["energy_savings_k$"] / 1e3 * fs, pv_demand=dem / 1e6 * fs,
                    pv_ra=v["ra_value"] / 1e6 * f,
                    pv_reliability=v["reliability_value"] / 1e6 * fs, pv_om=-v["om"] / 1e6 * f,
                    cycles_yr=r["cycles"], fade_per_yr=v.get("fade_per_yr", 0.0),
                    oversize_capex=v["oversize_capex"] / 1e6,
                    pv_augmentation=-v["pv_augmentation"] / 1e6,
                    npv=v["npv"] / 1e6))
    return pd.DataFrame(rows)


def stacked_chart(t: pd.DataFrame, fname: str, title: str):
    growth = sorted(t.growth.unique())
    bats = list(dict.fromkeys(t.battery))   # battery order as in the table
    base = t[(t.ra_scheme == RA_BASE) & (t.itc == 0.0)]
    itc30 = t[(t.ra_scheme == RA_BASE) & (t.itc == 0.3)]
    fig, axs = plt.subplots(1, len(growth), figsize=(3.4 * len(growth), 4.6), sharey=True)
    axs = np.atleast_1d(axs)
    x = np.arange(len(bats)); w = .6
    for ax, gs in zip(axs, growth):
        s = base[base.growth == gs].set_index("battery").loc[bats]
        s3 = itc30[itc30.growth == gs].set_index("battery").loc[bats]
        # positive parts stack up from 0, negative parts stack down from 0
        # (a component can be negative, e.g. a big battery charging for RA raises the
        #  monthly peak, so the demand-charge "saving" is a cost)
        up = np.zeros(len(bats)); dn = np.zeros(len(bats))
        for vals, c, lab in ((s.pv_energy.values, C_ENERGY, "energy savings (LMP)"),
                             (s.pv_demand.values, C_DEM, "B-20 max-demand charge (\\$17.19/kW-mo)"),
                             (s.pv_ra.values, C_RA, f"avoided RA ({RA_BASE.replace('$', '\\$')}/kW-mo, MW held 4-9 PM)"),
                             (s.pv_reliability.values, C_REL, "avoided unserved load (VOLL)"),
                             (s.pv_om.values, C_OM, "fixed O&M"),
                             (s.pv_augmentation.values, C_AUG, "augmentation top-ups"),
                             (-s.capex.values, C_CAPEX, "capex")):
            pos, neg = np.clip(vals, 0, None), np.clip(vals, None, 0)
            ax.bar(x, pos, w, bottom=up, color=c, edgecolor="white", lw=1.5, label=lab)
            ax.bar(x, neg, w, bottom=dn, color=c, edgecolor="white", lw=1.5)
            up += pos; dn += neg
        ax.scatter(x, s.npv, s=46, color=INK, zorder=5, label="NPV, no ITC")
        ax.scatter(x, s3.npv, s=46, facecolor="white", edgecolor=INK, lw=1.5, zorder=5,
                   label="NPV, 30% ITC")
        for xi, v in zip(x, s.npv):
            ax.annotate(f"{v:+.0f}", (xi, v), xytext=(9, -3), textcoords="offset points",
                        fontsize=7.5, color=INK)
        ax.axhline(0, color=INK, lw=.8)
        ax.grid(axis="y", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xticks(x); ax.set_xticklabels([b.replace(" x ", "\nx") for b in bats], fontsize=7.5)
        ax.set_title(f"load x{gs:.1f}", fontsize=10, color=INK)
    axs[0].set_ylabel("15-yr present value ($M)", color=INK)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(.5, .935))
    fig.suptitle(title, fontsize=11, color=INK)
    fig.text(.01, .01, "Direct Access: energy at DLAP LMP; PG&E B-20 Transmission delivery max-demand charge "
             "\\$17.19/kW-month (peak/part-peak delivery demand \\$0). Exports \\$0. RA: avoided procurement, "
             "MW held 4-9 PM every day of the month, chosen by the dispatch.\n"
             "VOLL \\$15k/MWh. Bars: no ITC. 5 % nominal discount, 2.5 % escalation. "
             "Capex includes day-1 oversize for fade; top-ups every 5 yr hold nameplate MWh. "
             "Negative demand-charge segment = RA charging raises the monthly peak.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .05, 1, .87))
    fig.savefig(fname, dpi=150); plt.close(fig)


def make(out: str, annual: pd.DataFrame, site: m.Site, label: str = "", econ: m.Econ = None):
    t = npv_table(annual, site, econ)
    t.round(3).to_csv(f"{out}/npv.csv", index=False)
    stacked_chart(t, f"{out}/npv.png", f"15-year NPV by benefit stream{label}")
    # compact sensitivity: NPV vs RA price, growth x1.0
    sens = (t[t.growth == 1.0].pivot_table(index=["battery", "itc"], columns="ra_scheme",
                                           values="npv").round(1))[list(RA_SCHEMES)]
    sens.to_csv(f"{out}/npv_ra_sensitivity.csv")
    return t, sens


if __name__ == "__main__":
    for out in sys.argv[1:]:
        annual = pd.read_csv(f"{out}/annual_summary.csv")
        yr = "".join(ch for ch in out if ch.isdigit())
        _, sens = make(out, annual, m.Site(), f", {yr} prices" if yr else "")
        print(f"== {out}  NPV $M at load x1.0 vs RA price\n{sens.to_string()}\n")
