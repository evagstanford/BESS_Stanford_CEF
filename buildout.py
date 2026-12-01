"""
Phased battery build-out from 2027: an initial battery plus up to N later additions,
with load growing each year. Finds the build schedule with the highest NPV.

usage:
  python buildout.py --load "../261111 Electric Load Data Request.xlsx" \
         --prices data/lmp_2025_dlap.csv --year 2025 --hours 4,8 --out results_buildout_2025

How it works
  * Each tranche (block of batteries added in one year) is kept at nameplate MWh by
    oversizing + top-ups (augmentation), runs 15 years, then retires. All tranches in a
    schedule have the same duration, so the fleet in any year acts as one battery of
    (sum of MW) x hours: same-duration units in parallel are exactly one larger unit.
  * Load grows linearly from x1.0 in the start year to x<growth-end> in <ramp-end>, then
    stays flat. The fleet's annual savings come from the cached year-long dispatch runs
    (size_sweep cache) at fixed growth levels, linearly interpolated between them. Missing
    (size, growth) runs are solved and added to the cache first.
  * Prices/load shape: one weather/price year (--year), escalated at inflation, every year.
  * Cash flows run until the last tranche retires. Capex of a tranche installed in year k:
    ($217/kWh + $335/kW) x NREL 2025 cost path factor(k) (real) x inflation; fixed O&M
    O&M x the same factor (O&M is a % of capex). Fade and augmentation follow PNNL-33283
    (see bess_model.Econ): linear throughput fade, DC-block top-ups on the cost path.

Outputs (in --out)
  buildout_schedules.csv   top schedules per duration and variant, with PV by stream
  buildout_best.csv        best phased schedule vs best build-once-in-2027, per duration and variant
  buildout_fleet.png       installed MW per year for the best schedules + load path
"""
import argparse, itertools, os, dataclasses
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--year", type=int, default=2025, help="price/load year used for every operating year")
ap.add_argument("--hours", default="4,8")
ap.add_argument("--step", type=float, default=5, help="MW step for tranche sizes")
ap.add_argument("--max-mw", type=float, default=50, help="largest fleet (sum of active tranches)")
ap.add_argument("--max-adds", type=int, default=2, help="additions after the first install")
ap.add_argument("--start", type=int, default=2027)
ap.add_argument("--ramp-end", type=int, default=2041)
ap.add_argument("--growth-end", type=float, default=1.3)
ap.add_argument("--growth-levels", default="1.0,1.1,1.15,1.2,1.25,1.3",
                help="growth levels to dispatch at (interpolated in between)")
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv",
                help="dispatch cache shared with size_sweep.py (same price year!)")
ap.add_argument("--pf", type=float, default=1.0)
ap.add_argument("--out", default="results_buildout")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

site = m.Site(power_factor=a.pf)
S, L = a.start, m.Econ().years
hours = [float(h) for h in a.hours.split(",")]
levels = sorted(float(g) for g in a.growth_levels.split(","))
assert levels[0] <= 1.0 and levels[-1] >= a.growth_end, "growth levels must cover the load path"
sizes = [round(a.step * i, 6) for i in range(1, int(round(a.max_mw / a.step)) + 1)]


def growth_at(y):
    f = min(max((y - S) / (a.ramp_end - S), 0.0), 1.0)
    return 1.0 + (a.growth_end - 1.0) * f


# ---------------------------------------------------------------- dispatch runs (cached)
df = m.load_stanford_file(a.load)
co2 = f"data/moer_{a.year}_pge.csv"
pr = m.load_prices(a.prices, df.index, co2 if os.path.exists(co2) else None)
yr = df.loc[str(a.year)]
bats = m.battery_grid(sizes, hours)
cache = m.run_sizes_cached(a.cache, yr, pr, site, bats, levels)
cache["g"] = cache.growth.round(6)

# annual benefit of a fleet of P MW x h hours at growth g, interpolated across growth levels
ra_q3, ra_oth = site.ra_q3_per_kw_month, site.ra_other_per_kw_month
cols = dict(energy="energy_savings_k$", demand="demand_savings_k$", unserved="avoided_unserved_mwh",
            ra_q3="ra_mw_months_q3", ra_oth="ra_mw_months_other", cycles="cycles")
tab = {}
for h in hours:
    for P in sizes:
        name = m.Battery(f"{P:g} MW x {h:g}h", P, h).name
        sub = cache[cache.battery == name].set_index("g").reindex([round(g, 6) for g in levels])
        if sub.isna().any().any():
            raise RuntimeError(f"missing dispatch rows for {name}")
        tab[(P, h)] = {k: sub[c].values.astype(float) for k, c in cols.items()}

years_all = np.arange(S, S + L * (a.max_adds + 2))
G = np.array([growth_at(y) for y in years_all])


def benefit_streams(P, h):
    """Year-1-dollar annual benefit streams ($) for a fleet of P MW in each year of years_all."""
    t = tab[(P, h)]
    gi = lambda k: np.interp(G, levels, t[k])
    return dict(energy=gi("energy") * 1e3, demand=gi("demand") * 1e3,
                ra=(gi("ra_q3") * ra_q3 + gi("ra_oth") * ra_oth) * 1e3,
                reliability=gi("unserved") * site.voll, cycles=gi("cycles"))


BEN = {(P, h): benefit_streams(P, h) for h in hours for P in sizes}
ZERO = {k: np.zeros(len(years_all)) for k in ("energy", "demand", "ra", "reliability", "cycles")}


# ---------------------------------------------------------------- schedule economics
def evaluate(sched, h, ec: m.Econ):
    """sched: tuple of (install_year, MW). Returns PV breakdown in $M (2027 present value)."""
    r, i = ec.discount, ec.inflation
    end = max(k for k, _ in sched) + L - 1
    n = end - S + 1
    yrs = years_all[:n]
    t = yrs - S + 1                                     # operating year index (2027 -> 1)
    disc = (1 + i) ** (t - 1) / (1 + r) ** t            # year-1 $ -> PV (escalated, end of year)
    fleet = np.zeros(n)
    for k, P in sched:
        fleet[(yrs >= k) & (yrs < k + L)] += P
    pv = dict(energy=0.0, demand=0.0, ra=0.0, reliability=0.0, om=0.0, capex=0.0, augmentation=0.0)
    for j, Pf in enumerate(fleet):
        if Pf <= 0:
            continue
        b = BEN[(round(Pf, 6), h)]
        for s in ("energy", "demand", "ra", "reliability"):
            pv[s] += b[s][j] * disc[j]
    for k, P in sched:
        bat = m.Battery("t", P, h)
        cf = m.cost_factor(k, ec.cost_path, S)
        # fixed O&M while the tranche is active: $/kW-yr scaled with its install cost
        act = (yrs >= k) & (yrs < k + L)
        pv["om"] -= (P * 1000 * m.om_rate(ec) * cf * disc[act]).sum()
        # capex at the start of year k (oversize for fade included), real cost path x inflation
        cyc = BEN[(round(fleet[k - S], 6), h)]["cycles"][k - S]
        capex = (bat.energy_mwh * 1000 * ec.capex_per_kwh + P * 1000 * ec.capex_per_kw)
        aug_pv = 0.0
        if ec.augment:
            plan = m.augmentation_plan(bat, ec, cyc)
            capex += plan["oversize_mwh"] * 1000 * ec.capex_per_kwh
            for off, mwh in plan["topups"]:
                y_ = k + off
                aug_pv += (mwh * 1000 * m.aug_price(ec) * m.cost_factor(y_, ec.cost_path, S)
                           * (1 + i) ** (y_ - S) / (1 + r) ** (y_ - S))
            if ec.aug_itc:
                aug_pv *= (1 - ec.itc)
        pv["capex"] -= capex * cf * (1 - ec.itc) * (1 + i) ** (k - S) / (1 + r) ** (k - S)
        pv["augmentation"] -= aug_pv
    npv = sum(pv.values())
    crf = r / (1 - (1 + r) ** -n)
    return dict(npv=npv / 1e6, eav=npv * crf / 1e6, horizon=f"{S}-{end}", years=n,
                fleet_max_mw=fleet.max(), **{f"pv_{k}": v / 1e6 for k, v in pv.items()})


def schedules(h):
    """Initial tranche in S, plus up to max_adds additions in later years up to ramp-end."""
    add_years = range(S + 1, a.ramp_end + 1)
    for P0 in sizes:
        yield ((S, P0),)
        for n_add in range(1, a.max_adds + 1):
            for ys in itertools.combinations(add_years, n_add):
                for ps in itertools.product(sizes, repeat=n_add):
                    sched = ((S, P0),) + tuple(zip(ys, ps))
                    # fleet in any year must be a size we have dispatch for
                    if peak_fleet(sched) <= a.max_mw + 1e-9:
                        yield sched


def peak_fleet(sched):
    pts = sorted({k for k, _ in sched})
    return max(sum(P for k, P in sched if k <= y < k + L) for y in pts)


def label(sched, h):
    return " + ".join(f"{P:g} MW {k}" for k, P in sched) + f" ({h:g} h)"


VARIANTS = {
    "base (NREL mid cost path, PNNL augmentation + O&M, no ITC)": {},
    "30% ITC": dict(itc=0.30),
    "NREL low cost path": dict(cost_path="low"),
    "NREL high cost path": dict(cost_path="high"),
    "flat real cost": dict(cost_path="flat"),
    "NREL all-in O&M $48, no explicit augmentation": dict(augment=False),
}

rows, best = [], []
for h in hours:
    scheds = list(schedules(h))
    print(f"{h:g} h: {len(scheds)} schedules")
    for vname, kw in VARIANTS.items():
        ec = dataclasses.replace(m.Econ(start_year=S), **kw)
        res = pd.DataFrame([dict(hours=h, variant=vname, schedule=label(s, h), n_tranches=len(s),
                                 first_mw=s[0][1], **evaluate(s, h, ec)) for s in scheds])
        res = res.sort_values("npv", ascending=False)
        rows.append(res.head(25))
        once = res[res.n_tranches == 1].iloc[0]
        top = res.iloc[0]
        best.append(dict(hours=h, variant=vname,
                         best_schedule=top.schedule, best_npv=top.npv, best_eav=top.eav, best_horizon=top.horizon,
                         best_once=once.schedule, once_npv=once.npv, once_eav=once.eav, once_horizon=once.horizon,
                         best_by_eav=res.sort_values("eav", ascending=False).iloc[0].schedule))
sched_tab = pd.concat(rows)
sched_tab.round(3).to_csv(f"{a.out}/buildout_schedules.csv", index=False)
best = pd.DataFrame(best)
best.round(3).to_csv(f"{a.out}/buildout_best.csv", index=False)

# ---------------------------------------------------------------- chart: best phased fleet as a timeline
import charts
charts.plot_buildout_timeline(best, sched_tab, f"{a.out}/buildout_timeline.png", start=S, ramp_end=a.ramp_end,
                              growth_end=a.growth_end, year=a.year)
charts.plot_buildout_fleet(best, f"{a.out}/buildout_fleet.png", start=S, ramp_end=a.ramp_end,
                           growth_end=a.growth_end, year=a.year)

pd.set_option("display.width", 250)
print(best[["hours", "variant", "best_schedule", "best_npv", "best_horizon", "best_once", "once_npv",
            "best_by_eav"]].round(1).to_string(index=False))
print("done ->", a.out)
