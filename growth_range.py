"""
Range (dumbbell) chart: lifetime NPV of the candidate batteries across the EIA load-growth range.

One row per battery (the best size per duration at any growth rate, from lifetime_best.csv);
a line from its NPV at the lowest rate to the highest, with a dot per rate. Uses only cached
full-model runs (no new dispatch): lifetime NPV is recomputed with bess_model.lifetime_npv.

usage:
  python growth_range.py --best results_lifetime_2025/lifetime_best.csv \
         --cache results_sweep_2025/sweep_annual.csv --out results_lifetime_2025

Outputs (in --out): growth_range.csv, growth_range.png
"""
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--best", default="results_lifetime_2025/lifetime_best.csv")
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3", help="same load levels as lifetime.py")
ap.add_argument("--year", type=int, default=2025)
ap.add_argument("--out", default="results_lifetime_2025")
a = ap.parse_args()

site, ec = m.Site(), m.Econ()
best = pd.read_csv(a.best)
rates = sorted(best.rate.unique())
levels = [round(float(x), 6) for x in a.levels.split(",")]
cache = pd.read_csv(a.cache)
cache = cache[cache.growth.round(6).isin(levels)]

# candidates: every size that won at some rate; note where it won
wins = best.groupby("best_battery").rate.apply(list)
rows = []
for b, won in wins.items():
    r_b = cache[cache.battery == b].drop_duplicates("growth")
    missing = set(levels) - set(r_b.growth.round(6))
    if missing:
        raise SystemExit(f"{b}: no cached run at load levels {sorted(missing)} - run lifetime.py first")
    rec = dict(battery=b, hours=m.battery_from_name(b).hours, won_at=", ".join(f"{r:.2%}" for r in won))
    for r in rates:
        g = m.growth_path(r, ec, a.year)
        rec[f"npv_{r:.4f}"] = m.lifetime_npv(r_b, m.battery_from_name(b), g, site, ec)["npv"]
    rows.append(rec)
res = pd.DataFrame(rows)
mid = rates[len(rates) // 2]
lo, hi = f"npv_{rates[0]:.4f}", f"npv_{rates[-1]:.4f}"
res = res.sort_values(f"npv_{mid:.4f}").reset_index(drop=True)      # best at mid rate on top
res.round(3).to_csv(f"{a.out}/growth_range.csv", index=False)
print(res.round(2).to_string(index=False))

# check against lifetime_best.csv (same method, so must match)
for _, w in best.iterrows():
    got = res.set_index("battery").loc[w.best_battery, f"npv_{w.rate:.4f}"]
    assert abs(got - w.best_npv) < 1e-3, (w.best_battery, w.rate, got, w.best_npv)

# ------------------------------------------------------------------ chart
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RATE_COL = dict(zip(rates, ["#84b9f3", "#257de0", "#0f4a96"]))      # ordinal blue ramp, light -> dark
fig, ax = plt.subplots(figsize=(9, 0.62 * len(res) + 1.9))
for i, rw in res.iterrows():
    v = [rw[f"npv_{r:.4f}"] for r in rates]
    ax.plot([min(v), max(v)], [i, i], color="#b9b9b9", lw=2, solid_capstyle="round", zorder=1)
    for r, x in zip(rates, v):
        ax.plot(x, i, "o", ms=9, color=RATE_COL[r], mec="white", mew=1.5, zorder=3)
    ax.text(rw[lo] - 0.45, i, f"{rw[lo]:.1f}", ha="right", va="center", fontsize=8, color=INK2)
    ax.text(rw[hi] + 0.45, i, f"{rw[hi]:.1f}", ha="left", va="center", fontsize=8, color=INK2)
labels = [f"{rw.battery}\n(best at {rw.won_at})" for _, rw in res.iterrows()]
ax.set_yticks(range(len(res)))
ax.set_yticklabels(labels, fontsize=8.5, color=INK)
xs = res[[f"npv_{r:.4f}" for r in rates]].values
ax.set_xlim(min(0, xs.min() - 2.5), xs.max() + 2.5)
ax.set_ylim(-0.6, len(res) - 0.4)
ax.set_xlabel("lifetime NPV 2027-2041 (\\$M)", color=INK)
ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=INK2)
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=RATE_COL[r], mec="white", mew=1.5,
                          label=f"{r:.2%}/yr" + (" (mid)" if r == mid else "")) for r in rates],
          title="load growth (EIA AEO)", title_fontsize=8, fontsize=8, frameon=False,
          loc="lower right")
fig.suptitle("Lifetime NPV of the candidate batteries across the EIA load-growth range",
             fontsize=11, color=INK, x=0.02, ha="left")
fig.text(0.02, 0.905, "One install in 2027, 15-yr life, PNNL augmentation, no ITC, 5 % nominal discount, "
         f"{a.year} prices. Sorted by NPV at {mid:.2%}/yr.", fontsize=7.5, color=INK2, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{a.out}/growth_range.png", dpi=160)
print("->", f"{a.out}/growth_range.png")
