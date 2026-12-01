"""
Find the best battery size for each allowed duration in two steps:

  1. Sizing LP (bess_model.size_year): one year-long LP per duration with the battery's MW
     as a decision variable (MWh = duration x MW) and annualized capex, O&M and augmentation
     in the objective -> continuous optimum, e.g. 33.2 MW x 4h.
  2. Neighbour check: run the full model (year-long dispatch + npv()) at the purchasable
     sizes around it (--step, default 1 MW: 33 and 34 MW). If the best is at the edge of
     what was checked, keep stepping that way until NPV falls. The chosen size is the
     highest full-model NPV.

usage:
  python optimize_size.py --load "../261111 Electric Load Data Request.xlsx" \
         --prices data/lmp_2025_dlap.csv --year 2025 --hours 2,4,8 --growth 1.0,1.1,1.2,1.3 \
         --out results_optsize_2025

Full-model runs are cached in --cache (shared with size_sweep.py / buildout.py; same price
year and site settings only).

Outputs (in --out)
  optimal_sizes.csv   per growth x duration: LP optimum, every size checked and its NPV, best size
  optimal_runs.csv    the full-model annual summary rows that were checked
"""
import argparse, math, os, time
import numpy as np
import pandas as pd
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--year", type=int, default=2025)
ap.add_argument("--hours", default="2,4,8", help="allowed durations")
ap.add_argument("--growth", default="1.0,1.1,1.2,1.3")
ap.add_argument("--step", type=float, default=1.0, help="purchasable MW increment (e.g. 1, 2.5, 5)")
ap.add_argument("--p-max", type=float, default=60.0, help="largest MW the LP may choose")
ap.add_argument("--itc", type=float, default=0.0)
ap.add_argument("--pf", type=float, default=1.0)
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv")
ap.add_argument("--out", default="results_optsize")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

site = m.Site(power_factor=a.pf)
ec = m.Econ(itc=a.itc)
hours = [float(h) for h in a.hours.split(",")]
growth = [float(g) for g in a.growth.split(",")]

df = m.load_stanford_file(a.load)
co2 = f"data/moer_{a.year}_pge.csv"
pr = m.load_prices(a.prices, df.index, co2 if os.path.exists(co2) else None)
yr = df.loc[str(a.year)]


def name(p, h):
    return f"{p:g} MW x {h:g}h"


def evaluate(sizes, h, gs):
    """Full-model NPV ($M) for each size (cached dispatch), dict size -> (npv, row)."""
    bats = [m.Battery("No BESS", 0, 4)] + [m.Battery(name(p, h), p, h) for p in sizes]
    allrows = m.run_sizes_cached(a.cache, yr, pr, site, bats, [gs], log=lambda s: None)
    sub = allrows[(allrows.growth.round(6) == round(gs, 6))].set_index("battery")
    return {p: (m.npv_from_row(sub.loc[name(p, h)].to_dict() | {"battery": name(p, h)}, site, ec),
                sub.loc[name(p, h)]) for p in sizes}


out, runs = [], []
for gs in growth:
    days = m.collect_days(yr, pr, load_scale=gs)
    for h in hours:
        t0 = time.time()
        lp = m.size_year(days, h, site, ec, p_max=a.p_max)
        t_lp = time.time() - t0
        s = a.step
        lo_ = max(s, math.floor(lp["power_mw"] / s) * s)
        hi_ = max(s, math.ceil(lp["power_mw"] / s) * s)
        checked = {}
        cand = sorted({round(lo_, 6), round(hi_, 6)})
        while True:
            new = [p for p in cand if p not in checked]
            if new:
                checked.update(evaluate(new, h, gs))
            best = max(checked, key=lambda p: checked[p][0])
            ps = sorted(checked)
            # best at an edge of what was checked -> step outward until NPV falls
            if best == ps[0] and best - s >= s - 1e-9:
                cand = [round(best - s, 6)]
            elif best == ps[-1] and best + s <= a.p_max + 1e-9:
                cand = [round(best + s, 6)]
            else:
                break
        for p, (v, row) in checked.items():
            runs.append(dict(row) | dict(battery=name(p, h), growth=gs, npv=v))
        out.append(dict(growth=gs, hours=h, lp_mw=lp["power_mw"], lp_mwh=lp["energy_mwh"], lp_npv=lp["npv_lp"],
                        lp_cycles=lp["cycles"], lp_seconds=t_lp,
                        checked=", ".join(f"{p:g} MW: {checked[p][0]:+.2f}" for p in sorted(checked)),
                        best_mw=best, best_battery=name(best, h), best_npv=checked[best][0]))
        print(f"x{gs:g} {h:g} h: LP {lp['power_mw']:.1f} MW (NPV est {lp['npv_lp']:+.2f} $M, {t_lp:.0f} s) -> "
              f"checked {out[-1]['checked']} -> best {name(best, h)} {checked[best][0]:+.2f} $M", flush=True)
        pd.DataFrame(out).round(3).to_csv(f"{a.out}/optimal_sizes.csv", index=False)
        pd.DataFrame(runs).round(4).to_csv(f"{a.out}/optimal_runs.csv", index=False)

res = pd.DataFrame(out)
print("\nBest size per duration (full-model NPV, $M):")
print(res.pivot_table(index="growth", columns="hours", values="best_npv").round(2).to_string())
print(res[["growth", "hours", "lp_mw", "best_battery", "best_npv"]].round(2).to_string(index=False))
best = res.loc[res.groupby("growth").best_npv.idxmax()]
print("\nOverall best per load level:")
print(best[["growth", "best_battery", "best_npv"]].round(2).to_string(index=False))
print("done ->", a.out)
