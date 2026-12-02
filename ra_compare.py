"""
RA vs no RA: NPV and 15-yr value by component for each battery, base case (2023-2025 weather) and
heat-wave stress case, at one growth rate. Reads the outputs of bill_co2.py and heatwave_stress.py
run twice: with the default RA price (--ra-dir) and with --ra 0 (--nora-dir).

Outputs (in --out): ra_compare.png, ra_compare.csv

usage:
  python ra_compare.py
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bill_co2 import INK, INK2, style, SAVE_PARTS, SHED

ap = argparse.ArgumentParser()
ap.add_argument("--ra-dir", default="results_bill_2025")
ap.add_argument("--nora-dir", default="results_bill_2025_noRA")
ap.add_argument("--rate", type=float, default=0.0125)
ap.add_argument("--out", default="results_bill_2025_noRA")
CASES = {"ra": "With RA (\\$38 Jul-Sep / \\$14 other)", "nora": "No RA"}
NPV_COL = {"ra": "#257de0", "nora": "#c9c9c9"}


def main():
    a = ap.parse_args()
    st, parts = [], []
    for k, d in (("ra", a.ra_dir), ("nora", a.nora_dir)):
        s = pd.read_csv(f"{d}/stress_totals.csv")
        st.append(s[(s.growth_rate == a.rate) & (s.case != "No BESS")].assign(ra=k))
        b = pd.read_csv(f"{d}/bill_totals.csv")
        b = b[(b.weather_year == "avg") & (b.growth_rate == a.rate)].set_index("case")
        nb = b.loc["No BESS"]
        for c in b.index.drop("No BESS"):
            row = dict(ra=k, case=c)
            for col, lab, _ in SAVE_PARTS:
                row[lab] = nb[f"{col}_15yr_M"] - b.loc[c, f"{col}_15yr_M"]
            row["avoided outage (VOLL)"] = b.loc[c, "avoided_outage_15yr_M"]
            row["total value"] = b.loc[c, "total_value_15yr_M"]
            row["NPV"] = b.loc[c, "total_value_pv_M"]
            parts.append(row)
    S = pd.concat(st, ignore_index=True)
    P = pd.DataFrame(parts)
    order = list(dict.fromkeys(P[P.ra == "ra"].case.tolist() + P[P.ra == "nora"].case.tolist()))

    out = S.pivot_table(index="case", columns=["set", "ra"], values="total_value_pv_M").round(2)
    out.columns = [f"NPV_{s}_{r}" for s, r in out.columns]
    out = out.join(P.pivot_table(index="case", columns="ra", values="total value").round(2)
                   .add_prefix("total_value_15yr_base_"))
    out.to_csv(f"{a.out}/ra_compare.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    # left: NPV, base and heat wave, with vs without RA
    w = 0.2
    sets = [("base", "base case"), ("heatwave", "heat wave")]
    for i, c in enumerate(order):
        for j, (s, sl) in enumerate(sets):
            for k, r in enumerate(CASES):
                v = S[(S.case == c) & (S["set"] == s) & (S.ra == r)].total_value_pv_M
                if v.empty:
                    continue
                x = i + (j * 2 + k - 1.5) * (w + .02)
                a1.bar(x, v.iloc[0], width=w, color=NPV_COL[r], edgecolor="white",
                       hatch="////" if s == "heatwave" else None, lw=1)
                a1.text(x, v.iloc[0] + (0.8 if v.iloc[0] >= 0 else -0.8), f"{v.iloc[0]:.0f}", ha="center",
                        va="bottom" if v.iloc[0] >= 0 else "top", fontsize=7.5, color=INK)
    a1.axhline(0, color=INK, lw=.8)
    a1.set_xticks(range(len(order))); a1.set_xticklabels(order)
    a1.set_ylabel("NPV incl. avoided outages, $M"); style(a1); a1.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=NPV_COL[r], label=CASES[r]) for r in CASES] +
              [Patch(facecolor="white", edgecolor=INK2, label="base case (2023-2025 weather)"),
               Patch(facecolor="white", edgecolor=INK2, hatch="////", label="heat-wave stress (2022 weather)")],
              frameon=False, fontsize=7.5, loc="upper right")
    a1.set_title("NPV with and without RA", loc="left", fontsize=10)

    # right: 15-yr value by component, base case
    labs = [lab for _, lab, _ in SAVE_PARTS] + ["avoided outage (VOLL)"]
    cols = [c for _, _, c in SAVE_PARTS] + [SHED]
    xt, xl = [], []
    for i, c in enumerate(order):
        for k, r in enumerate(CASES):
            d = P[(P.case == c) & (P.ra == r)]
            if d.empty:
                continue
            d = d.iloc[0]
            x = i + (k - .5) * 0.42
            up = dn = 0.0
            for lab, colr in zip(labs, cols):
                v = d[lab]
                kw = dict(width=.38, color=colr, edgecolor="white", lw=1,
                          label=lab if (i == 0 and k == 0) else None)
                if lab == "avoided outage (VOLL)":
                    kw.update(hatch="////")
                if v >= 0:
                    a2.bar(x, v, bottom=up, **kw); up += v
                else:
                    a2.bar(x, v, bottom=dn, **kw); dn += v
            a2.scatter(x, d["total value"], color=INK, s=26, zorder=5, label="net 15-yr value" if (i == 0 and k == 0) else None)
            a2.text(x, up + 2, f"{'RA' if r == 'ra' else 'no RA'}\n${d['total value']:.0f}M", ha="center",
                    va="bottom", fontsize=7.5, color=INK)
        xt.append(i); xl.append(c)
    a2.axhline(0, color=INK, lw=.8); a2.set_xticks(xt); a2.set_xticklabels(xl)
    a2.set_ylabel("15-year value vs no battery, nominal $M"); style(a2); a2.grid(axis="x", visible=False)
    a2.set_ylim(top=a2.get_ylim()[1] * 1.1)
    a2.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.08))
    a2.set_title("Where the value comes from (base case)", loc="left", fontsize=10)
    fig.suptitle(f"What the battery is worth if Stanford can't capture RA, {a.rate:.2%}/yr load growth, 2027-2041",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.905, "No RA = battery re-dispatched with no RA commitment (demand charge, energy and outage "
             "avoidance only). 5 MW x 4h is the best size without RA.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(f"{a.out}/ra_compare.png", dpi=160); plt.close(fig)
    print(out.to_string())


if __name__ == "__main__":
    main()
