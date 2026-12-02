"""
Lifetime results on the team's base case: the average of the 2023, 2024 and 2025 weather years.

Each weather year uses its own 15-min load shape and its own DLAP prices, scaled by the same growth path
from the 2025 data year (as in bill_co2.py). Every quantity is computed per year with the full model
(bess_model.lifetime_npv) and then averaged, so the 15 MW x 8h NPV here equals bill_co2.py's
`npv_M` for weather_year=avg. 2022 (heat wave + gas-crisis prices) is the separate stress case
(heatwave_stress.py), not part of the average.

    python weather_avg.py --load "261111 Electric Load Data Request.xlsx"

Writes (then run `python charts.py` to redraw):
  results_lifetime_2025/lifetime_curves_2023_25.csv   NPV vs MW per rate x duration (average + each year)
  results_lifetime_2025/lifetime_best_2023_25.csv     best size per rate x duration (1-MW hill climb on the average)
  results_lifetime_2025/tornado_2023_25.csv           one-at-a-time sensitivities of --battery, averaged
  results_finalists_2025/savings_by_year_2023_25.csv  nominal savings per year for each finalist, averaged
Runs are cached per year (2025: results_sweep_2025/sweep_annual.csv; others: results_lifetime_2025/cache_<y>.csv).
"""
import argparse, dataclasses, os
import numpy as np
import pandas as pd
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--years", default="2023,2024,2025", help="weather years to average (base case)")
ap.add_argument("--data-year", type=int, default=2025, help="year the growth path compounds from")
ap.add_argument("--rates", default="0.009,0.0125,0.016")
ap.add_argument("--hours", default="2,4,8")
ap.add_argument("--grid-mw", default="5,10,15,20,25,30,40,50")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3")
ap.add_argument("--battery", default="15 MW x 8h", help="battery for the tornado")
ap.add_argument("--finalists", default="15 MW x 8h,34 MW x 4h")
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--lifetime-dir", default="results_lifetime_2025")
ap.add_argument("--finalists-dir", default="results_finalists_2025")
ap.add_argument("--stress", default="results_bill_2025/stress_totals.csv", help="heat-wave stress NPVs, if present")


def main():
    a = ap.parse_args()
    workers = a.workers or m.default_workers(0.5)
    years = [int(y) for y in a.years.split(",")]
    rates = [float(r) for r in a.rates.split(",")]
    mid = rates[len(rates) // 2]
    hours = [float(h) for h in a.hours.split(",")]
    grid = [float(p) for p in a.grid_mw.split(",")]
    levels = [float(g) for g in a.levels.split(",")]
    site, ec = m.Site(), m.Econ()
    gpath = {r: m.growth_path(r, ec, a.data_year) for r in rates}
    name = lambda p, h: f"{p:g} MW x {h:g}h"
    sfx = f"{min(years)}_{str(max(years))[2:]}"          # e.g. 2023_25

    df = m.load_stanford_file(a.load)
    frames, caches = {}, {}
    for y in years:
        co2 = f"data/moer_{y}_pge.csv"
        pr = m.load_prices(f"data/lmp_{y}_dlap.csv", df.index, co2 if os.path.exists(co2) else None)
        frames[y] = (df.loc[str(y)], pr)
        caches[y] = "results_sweep_2025/sweep_annual.csv" if y == 2025 else f"{a.lifetime_dir}/cache_{y}.csv"

    memo = {}

    def rows_for(names):
        """{year: {battery: annual rows at every level}}, solving what the caches lack (all years in one go)."""
        need = [n for n in names if n not in memo]
        if need:
            bats = [m.Battery("No BESS", 0, 4)] + [m.battery_from_name(n) for n in need]
            for y in years:
                print(f"  {y}: {len(need)} sizes", flush=True)
                allr = m.run_sizes_cached(caches[y], *frames[y], site, bats, levels, workers=workers)
                allr = allr[allr.growth.round(6).isin([round(g, 6) for g in levels])]
                for n in need:
                    memo.setdefault(n, {})[y] = allr[allr.battery == n]
        return {n: memo[n] for n in names}

    def life_avg(n, rate, ec_=ec, site_=site, by_year=False):
        """Average over the weather years of lifetime_npv; also returns each year's NPV."""
        R = rows_for([n])[n]
        outs = {y: m.lifetime_npv(R[y], m.battery_from_name(n), gpath[rate], site_, ec_, by_year=by_year) for y in years}
        keys = [k for k in outs[years[0]] if k != "by_year"]
        avg = {k: float(np.mean([outs[y][k] for y in years])) for k in keys}
        avg.update({f"npv_{y}": outs[y]["npv"] for y in years})
        if by_year:
            tabs = [outs[y]["by_year"].set_index("year") for y in years]
            avg["by_year"] = (sum(t.drop(columns="load_x") for t in tabs) / len(tabs)).reset_index()
            avg["by_year"].insert(1, "load_x", tabs[0]["load_x"].values)
        return avg

    # ------------------------------------------------------------ grid curves
    print("grid curves ...", flush=True)
    rows_for([name(p, h) for h in hours for p in grid])
    curves = pd.DataFrame([dict(rate=r, hours=h, power_mw=p, battery=name(p, h), **life_avg(name(p, h), r))
                           for r in rates for h in hours for p in grid])
    curves.round(4).to_csv(f"{a.lifetime_dir}/lifetime_curves_{sfx}.csv", index=False)

    # ------------------------------------------------------------ best size: 1-MW hill climb on the average
    print("1-MW check around each best grid size ...", flush=True)
    state = []
    for r in rates:
        for h in hours:
            c = curves[(curves.rate == r) & (curves.hours == h)].set_index("power_mw").npv
            p0 = float(c.idxmax())
            state.append(dict(r=r, h=h, best=p0, checked={p0: float(c.max())}, cand=[p0 - 1, p0 + 1], done=False))
    while not all(s["done"] for s in state):
        need = sorted({name(p, s["h"]) for s in state if not s["done"] for p in s["cand"] if p > 0})
        rows_for(need)
        for s in state:
            if s["done"]:
                continue
            for p in s["cand"]:
                if p > 0 and p not in s["checked"]:
                    s["checked"][p] = life_avg(name(p, s["h"]), s["r"])["npv"]
            b = max(s["checked"], key=s["checked"].get)
            nxt = [q for q in (b - 1, b + 1) if q > 0 and q not in s["checked"]]
            if b == s["best"] or not nxt:
                s["done"], s["best"] = True, b
            else:
                s["best"], s["cand"] = b, nxt
    best = []
    for s in state:
        g = gpath[s["r"]]
        bn = name(s["best"], s["h"])
        la = life_avg(bn, s["r"])
        best.append(dict(rate=s["r"], hours=s["h"], load_2027=g[0], load_2041=g[-1], best_mw=s["best"],
                         best_battery=bn, best_npv=la["npv"],
                         checked=", ".join(f"{p:g}: {v:+.2f}" for p, v in sorted(s["checked"].items())),
                         **{f"npv_{y}": la[f"npv_{y}"] for y in years}))
        print(f"  {s['r']:.2%}/yr {s['h']:g} h: best {bn} {la['npv']:+.2f} $M", flush=True)
    best = pd.DataFrame(best)
    best.round(4).to_csv(f"{a.lifetime_dir}/lifetime_best_{sfx}.csv", index=False)

    # ------------------------------------------------------------ savings by year for each finalist
    out = []
    for n in [s.strip() for s in a.finalists.split(",")]:
        la = life_avg(n, mid, by_year=True)
        y_ = la["by_year"]; y_["battery"] = n; y_["npv"] = la["npv"]; out.append(y_)
    tab = pd.concat(out)
    money = [c for c in tab.columns if c not in ("year", "load_x", "battery", "npv")]
    tab[money] = tab[money].round(0)
    tab.round({"load_x": 4, "npv": 3}).to_csv(f"{a.finalists_dir}/savings_by_year_{sfx}.csv", index=False)

    # ------------------------------------------------------------ tornado, averaged over weather years
    tb = a.battery
    print(f"tornado for {tb} ...", flush=True)
    L = lambda **kw: life_avg(tb, kw.pop("rate", mid), **kw)["npv"]
    base_d = life_avg(tb, mid)
    base = base_d["npv"]
    lo27, mid27, hi27 = (m.NREL_2025_COST_NORM[2027][j] for j in range(3))
    ws = lambda **kw: dataclasses.replace(site, **kw)
    we = lambda **kw: dataclasses.replace(ec, **kw)
    cap = lambda f, path: we(capex_per_kwh=ec.capex_per_kwh * f, capex_per_kw=ec.capex_per_kw * f, cost_path=path)
    T = [("Load growth (EIA AEO)", f"{rates[0]:.1%}/yr", L(rate=rates[0]), f"{rates[-1]:.1%}/yr", L(rate=rates[-1])),
         ("RA price, $/kW-mo (CPUC system avg)", "$14 flat (2023)",
          L(site_=ws(ra_q3_per_kw_month=14, ra_other_per_kw_month=14)),
          "$26 flat (2024)", L(site_=ws(ra_q3_per_kw_month=26, ra_other_per_kw_month=26))),
         ("Capex + cost path (NREL 2025)", "low case", L(ec_=cap(lo27 / mid27, "low")),
          "high case", L(ec_=cap(hi27 / mid27, "high"))),
         ("O&M + augmentation method", "PNNL $4.59 + explicit aug (base)", base, "NREL $48 all-in", L(ec_=we(augment=False))),
         ("Capacity fade", "40% / 4,800 cycles", L(ec_=we(fade_per_efc=0.40 / 4800)),
          "+1%/yr calendar", L(ec_=we(fade_calendar_per_yr=0.01))),
         ("Discount rate (nominal)", "3%", L(ec_=we(discount=0.03)), "7%", L(ec_=we(discount=0.07))),
         ("Value of lost load", "$10k/MWh", L(site_=ws(voll=10_000)), "$20k/MWh", L(site_=ws(voll=20_000))),
         ("ITC (elective pay)", "0% (base)", base, "30%", L(ec_=we(itc=0.30)))]
    py = {y: base_d[f"npv_{y}"] for y in years}
    ylo, yhi = min(py, key=py.get), max(py, key=py.get)
    T.append(("Weather year (single year)", f"{ylo}", py[ylo], f"{yhi}", py[yhi]))
    if os.path.exists(a.stress):
        st = pd.read_csv(a.stress)
        st = st[(st.set == "heatwave") & (st.growth_rate.round(4) == round(mid, 4)) & (st.case == tb)]
        if len(st):
            T.append(("2022 heat-wave weather", "base (2023–25)", base, "2022 load, 2023–25 prices",
                      float(st.total_value_pv_M.iloc[0])))
    tor = pd.DataFrame(T, columns=["input", "low_label", "npv_a", "high_label", "npv_b"])
    tor["span"] = (tor.npv_a - tor.npv_b).abs()
    tor.sort_values("span").round(3).to_csv(f"{a.lifetime_dir}/tornado_{sfx}.csv", index=False)
    print(tor.sort_values("span", ascending=False).round(2).to_string(index=False))
    print(f"base {tb} at {mid:.2%}/yr, {sfx} average: {base:+.2f} $M (each year: "
          + ", ".join(f"{y} {v:+.2f}" for y, v in py.items()) + ")")


if __name__ == "__main__":      # parallel workers (spawn) re-import this file
    main()
