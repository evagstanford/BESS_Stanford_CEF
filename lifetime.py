"""
Best battery (one install in 2027, no additions) over its 15-year life with load growing at
EIA's projected rates, plus a tornado diagram of what moves its NPV.

usage:
  python lifetime.py --load "../261111 Electric Load Data Request.xlsx" \
         --prices data/lmp_2025_dlap.csv --year 2025 --out results_lifetime_2025

Load path: measured 2025 load x (1 + r)^(year - 2025) for 2027-2041 (compound, as EIA states
average annual growth; --linear for 1 + r (year - 2025)). Rates: EIA AEO range 0.9 % and
1.6 %/yr and the midpoint 1.25 %/yr.

Steps per rate and duration (2 / 4 / 8 h):
  1. Lifetime sizing LP (bess_model.size_lifetime): the 15 years as three 5-year blocks (the
     augmentation intervals), each dispatched at its PV-weighted average load and weighted by
     its share of the PV factor; one shared MW -> continuous optimum.
  2. Neighbour check with the full model: year-long dispatch at load levels --levels for each
     candidate size, every year interpolated to its own load, lifetime NPV with year-by-year
     augmentation (bess_model.lifetime_npv). Steps outward while NPV rises.
Plus the 5-MW grid as NPV curves, and a tornado for the best battery at the middle rate.

Outputs (in --out)
  lifetime_best.csv      per rate x duration: LP optimum, sizes checked, best size and NPV
  lifetime_curves.csv    lifetime NPV of the 5-MW grid sizes per rate
  lifetime_npv.png       NPV vs MW per duration, one panel per growth rate
  tornado.csv / .png     NPV of the chosen battery when each input moves low <-> high
"""
import argparse, dataclasses, math, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bess_model as m

ap = argparse.ArgumentParser()
ap.add_argument("--load", required=True)
ap.add_argument("--prices", required=True)
ap.add_argument("--year", type=int, default=2025)
ap.add_argument("--rates", default="0.009,0.0125,0.016", help="annual load growth rates")
ap.add_argument("--linear", action="store_true", help="linear instead of compound growth")
ap.add_argument("--hours", default="2,4,8")
ap.add_argument("--grid-mw", default="5,10,15,20,25,30,40,50", help="sizes for the NPV curves")
ap.add_argument("--step", type=float, default=1.0, help="purchasable MW increment")
ap.add_argument("--levels", default="1.0,1.1,1.2,1.25,1.3", help="load levels dispatched (interpolated)")
ap.add_argument("--p-max", type=float, default=60.0)
ap.add_argument("--cache", default="results_sweep_2025/sweep_annual.csv")
ap.add_argument("--price-years", default="2022,2023,2024", help="other years for the tornado's price-year bar")
ap.add_argument("--workers", type=int, default=None, help="parallel full-model runs (default: cores-1, RAM-capped)")
ap.add_argument("--lp-workers", type=int, default=None, help="parallel sizing LPs (default: RAM-capped, ~0.8 GB each)")
ap.add_argument("--out", default="results_lifetime")
ap.add_argument("--ra", default=None, help="avoided RA $/kW-month: \"Q3,other\" or one value; 0 = no RA (use a separate --out and --cache)")


def main():
    a = ap.parse_args()
    a.workers = a.workers or m.default_workers(0.5)
    a.lp_workers = a.lp_workers or m.default_workers(1.0)
    os.makedirs(a.out, exist_ok=True)

    site, ec = m.Site(), m.Econ()
    m.apply_ra(site, a.ra)
    rates = [float(r) for r in a.rates.split(",")]
    mid = rates[len(rates) // 2]
    hours = [float(h) for h in a.hours.split(",")]
    levels = [float(g) for g in a.levels.split(",")]
    gpath = {r: m.growth_path(r, ec, a.year, compound=not a.linear) for r in rates}
    assert max(p.max() for p in gpath.values()) <= max(levels) + 1e-9, "add a higher --levels value"
    assert min(p.min() for p in gpath.values()) >= min(levels) - 1e-9

    df = m.load_stanford_file(a.load)


    def setup(year, prices):
        co2 = f"data/moer_{year}_pge.csv"
        pr = m.load_prices(prices, df.index, co2 if os.path.exists(co2) else None)
        return df.loc[str(year)], pr


    yr, pr = setup(a.year, a.prices)
    name = lambda p, h: f"{p:g} MW x {h:g}h"


    def rows_for(bnames, cache=a.cache, yr_=None, pr_=None):
        """Full-model annual rows at every load level for these battery names (cached)."""
        bats = [m.Battery("No BESS", 0, 4)] + [m.battery_from_name(n) for n in bnames]
        allr = m.run_sizes_cached(cache, yr if yr_ is None else yr_, pr if pr_ is None else pr_,
                                  site, bats, levels, log=lambda s: None, workers=a.workers)
        allr = allr[allr.growth.round(6).isin([round(g, 6) for g in levels])]
        return {n: allr[allr.battery == n] for n in bnames}


    def life(n, rate, ec_=ec, site_=site, rows=None):
        rows = rows if rows is not None else rows_for([n])[n]
        return m.lifetime_npv(rows, m.battery_from_name(n), gpath[rate], site_, ec_)


    # ---------------------------------------------------------------- 5-MW grid curves
    grid = [float(p) for p in a.grid_mw.split(",")]
    print("grid curves ...", flush=True)
    R = rows_for([name(p, h) for h in hours for p in grid])
    curves = pd.DataFrame([dict(rate=r, hours=h, power_mw=p, battery=name(p, h), **life(name(p, h), r, rows=R[name(p, h)]))
                           for r in rates for h in hours for p in grid])
    curves.round(4).to_csv(f"{a.out}/lifetime_curves.csv", index=False)

    # ---------------------------------------------------------------- sizing LP + neighbour check
    F = m.pv_factor(ec)
    t_ = np.arange(1, ec.years + 1)
    disc = (1 + ec.inflation) ** (t_ - 1) / (1 + ec.discount) ** t_
    N = ec.aug_interval_yr
    cases = []                                       # (rate, hours, block loads, block weights)
    for r in rates:
        g = gpath[r]
        blocks_g, blocks_w = [], []
        for j, k in enumerate(range(0, ec.years, N)):
            sl = slice(k, min(k + N, ec.years))
            blocks_g.append(float(np.sum(g[sl] * disc[sl]) / disc[sl].sum()))
            blocks_w.append(float(disc[sl].sum() / F))
        cases += [(r, h, blocks_g, blocks_w) for h in hours]

    # all lifetime sizing LPs at once (each ~0.8 GB, ~10 min single-threaded)
    nw = min(a.lp_workers, len(cases))
    print(f"{len(cases)} lifetime sizing LPs on {nw} processes ...", flush=True)
    t0 = time.time()
    tasks = [(yr, pr, bg, bw, h, site, ec, a.p_max) for r, h, bg, bw in cases]
    if nw > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn")) as ex:
            lps = list(ex.map(m._lifetime_lp_task, tasks))
    else:
        lps = [m._lifetime_lp_task(t) for t in tasks]
    t_lp = time.time() - t0
    print(f"  LPs done in {t_lp / 60:.1f} min", flush=True)

    # neighbour checks, batched across all cases so the full-model runs go in parallel
    s = a.step
    state = []
    for (r, h, bg, bw), lp in zip(cases, lps):
        c0 = sorted({max(s, math.floor(lp["power_mw"] / s) * s), max(s, math.ceil(lp["power_mw"] / s) * s)})
        state.append(dict(r=r, h=h, bg=bg, lp=lp, checked={}, cand=c0, done=False))
    while not all(st["done"] for st in state):
        need = sorted({name(p, st["h"]) for st in state if not st["done"] for p in st["cand"] if p not in st["checked"]})
        RR = rows_for(need) if need else {}
        for st in state:
            if st["done"]:
                continue
            for p in st["cand"]:
                if p not in st["checked"]:
                    st["checked"][p] = life(name(p, st["h"]), st["r"], rows=RR[name(p, st["h"])])["npv"]
            ck = st["checked"]; best_p = max(ck, key=ck.get); ps = sorted(ck)
            if best_p == ps[0] and best_p - s >= s - 1e-9:
                st["cand"] = [best_p - s]
            elif best_p == ps[-1] and best_p + s <= a.p_max + 1e-9:
                st["cand"] = [best_p + s]
            else:
                st["done"], st["best"] = True, best_p

    best_rows = []
    for st in state:
        r, h, lp, ck, bp = st["r"], st["h"], st["lp"], st["checked"], st["best"]
        g = gpath[r]
        best_rows.append(dict(rate=r, hours=h, load_2027=g[0], load_2041=g[-1],
                              block_loads=" / ".join(f"{x:.3f}" for x in st["bg"]),
                              lp_mw=lp["power_mw"], lp_npv=lp["npv_lp"], lp_batch_minutes=t_lp / 60,
                              checked=", ".join(f"{p:g}: {ck[p]:+.2f}" for p in sorted(ck)),
                              best_mw=bp, best_battery=name(bp, h), best_npv=ck[bp]))
        print(f"{r:.2%}/yr {h:g} h: LP {lp['power_mw']:.1f} MW -> {best_rows[-1]['checked']} "
              f"-> best {name(bp, h)} {ck[bp]:+.2f} $M", flush=True)
    pd.DataFrame(best_rows).round(4).to_csv(f"{a.out}/lifetime_best.csv", index=False)
    best = pd.DataFrame(best_rows)

    # ---------------------------------------------------------------- chart: NPV vs MW per rate
    DUR_COL = {2.0: "#257de0", 4.0: "#f47230", 8.0: "#00b894"}
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axs = plt.subplots(1, len(rates), figsize=(5.0 * len(rates), 4.3), sharey=True, squeeze=False)
    for ax, r in zip(axs[0], rates):
        txt = []
        for h in hours:
            col = DUR_COL.get(h, "#888888")
            c = curves[(curves.rate == r) & (curves.hours == h)].sort_values("power_mw")
            ax.plot(c.power_mw, c.npv, "-o", color=col, lw=2, ms=5, label=f"{h:g} h")
            b = best[(best.rate == r) & (best.hours == h)].iloc[0]
            ax.plot(b.best_mw, b.best_npv, marker="*", ms=15, color=col, mec="white", mew=1.2, zorder=6)
            txt.append(f"{h:g} h: {b.best_mw:g} MW, {b.best_npv:+.1f} \\$M")
        ax.text(.98, .03, "best (★, 1-MW check)\n" + "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=INK, linespacing=1.4, bbox=dict(boxstyle="round,pad=.4", fc="white", ec=GRID))
        ax.axhline(0, color=INK, lw=.8); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        g = gpath[r]
        ax.set_title(f"load growth {r:.2%}/yr (x{g[0]:.2f} in 2027 -> x{g[-1]:.2f} in 2041)", fontsize=9.5, color=INK)
        ax.set_xlabel("battery power (MW)", color=INK)
    axs[0][0].set_ylabel("lifetime NPV 2027-2041 (\\$M)", color=INK)
    axs[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Battery installed 2027, 15-yr NPV with load growing at EIA AEO rates ({a.year} prices and load shape)",
                 fontsize=11, color=INK)
    fig.text(.01, .01, "Growth compounds from the 2025 data year. PNNL fade/augmentation and O&M; capex \\$217/kWh + \\$335/kW "
             "(NREL 2027); RA \\$38 Jul-Sep / \\$14 other; VOLL \\$15k/MWh; no ITC; 5 % discount, 2.5 % escalation.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .04, 1, .93))
    fig.savefig(f"{a.out}/lifetime_npv.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------------------- tornado
    bm = best[best.rate == mid].sort_values("best_npv", ascending=False).iloc[0]
    tb = bm.best_battery
    print(f"\ntornado for {tb} at {mid:.2%}/yr ...", flush=True)
    rows_tb = rows_for([tb])[tb]
    base = life(tb, mid, rows=rows_tb)["npv"]
    lo27, mid27, hi27 = (m.NREL_2025_COST_NORM[2027][j] for j in range(3))


    def with_site(**kw):
        return dataclasses.replace(site, **kw)


    def capex_ec(f, path):
        return dataclasses.replace(ec, capex_per_kwh=ec.capex_per_kwh * f, capex_per_kw=ec.capex_per_kw * f, cost_path=path)


    # (label, low-case label, low NPV, high-case label, high NPV)
    T = []
    T.append(("Load growth (EIA AEO)", f"{rates[0]:.1%}/yr", life(tb, rates[0], rows=rows_tb)["npv"],
              f"{rates[-1]:.1%}/yr", life(tb, rates[-1], rows=rows_tb)["npv"]))
    T.append(("RA price, $/kW-mo (CPUC system avg)", "$14 flat (2023)",
              life(tb, mid, site_=with_site(ra_q3_per_kw_month=14, ra_other_per_kw_month=14), rows=rows_tb)["npv"],
              "$26 flat (2024)", life(tb, mid, site_=with_site(ra_q3_per_kw_month=26, ra_other_per_kw_month=26), rows=rows_tb)["npv"]))
    T.append(("Capex + cost path (NREL 2025)", "low case", life(tb, mid, ec_=capex_ec(lo27 / mid27, "low"), rows=rows_tb)["npv"],
              "high case", life(tb, mid, ec_=capex_ec(hi27 / mid27, "high"), rows=rows_tb)["npv"]))
    T.append(("O&M + augmentation method", "PNNL $4.59 + explicit aug (base)", base,
              "NREL $48 all-in", life(tb, mid, ec_=dataclasses.replace(ec, augment=False), rows=rows_tb)["npv"]))
    T.append(("Capacity fade", "40% / 4,800 cycles", life(tb, mid, ec_=dataclasses.replace(ec, fade_per_efc=0.40 / 4800), rows=rows_tb)["npv"],
              "+1%/yr calendar", life(tb, mid, ec_=dataclasses.replace(ec, fade_calendar_per_yr=0.01), rows=rows_tb)["npv"]))
    T.append(("Discount rate (nominal)", "3%", life(tb, mid, ec_=dataclasses.replace(ec, discount=0.03), rows=rows_tb)["npv"],
              "7%", life(tb, mid, ec_=dataclasses.replace(ec, discount=0.07), rows=rows_tb)["npv"]))
    T.append(("Value of lost load", "$10k/MWh", life(tb, mid, site_=with_site(voll=10_000), rows=rows_tb)["npv"],
              "$20k/MWh", life(tb, mid, site_=with_site(voll=20_000), rows=rows_tb)["npv"]))
    T.append(("ITC (elective pay)", "0% (base)", base, "30%", life(tb, mid, ec_=dataclasses.replace(ec, itc=0.30), rows=rows_tb)["npv"]))
    py = {a.year: base}
    for y in [int(v) for v in a.price_years.split(",") if v]:
        ypr = f"data/lmp_{y}_dlap.csv"
        if not os.path.exists(ypr):
            continue
        yr_y, pr_y = setup(y, ypr)
        rr = rows_for([tb], cache=f"{a.out}/cache_{y}.csv", yr_=yr_y, pr_=pr_y)[tb]
        py[y] = life(tb, mid, rows=rr)["npv"]
        print(f"  price/load year {y}: {py[y]:+.2f} $M", flush=True)
    if len(py) > 1:
        ylo, yhi = min(py, key=py.get), max(py, key=py.get)
        T.append(("Price + load year", f"{ylo}", py[ylo], f"{yhi}", py[yhi]))
    tor = pd.DataFrame(T, columns=["input", "low_label", "npv_a", "high_label", "npv_b"])
    tor["span"] = (tor.npv_a - tor.npv_b).abs()
    tor = tor.sort_values("span", ascending=True)
    tor.round(3).to_csv(f"{a.out}/tornado.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(tor) + 1.8))
    y = np.arange(len(tor))
    for yi, rw in zip(y, tor.itertuples(index=False)):
        for v, lab, col in ((rw.npv_a, rw.low_label, "#257de0"), (rw.npv_b, rw.high_label, "#f47230")):
            left, width = min(base, v), abs(v - base)
            if width < 0.05:      # this side is the base case itself: no bar, no label
                continue
            ax.barh(yi, width, left=left, height=.6, color=col, edgecolor="white", lw=1.5)
            right = v >= base
            ax.text(v + (0.3 if right else -0.3), yi, f"{lab}: {v:+.1f}", va="center", ha="left" if right else "right",
                    fontsize=7.5, color=INK)
    ax.axvline(base, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(tor.input, fontsize=8.5, color=INK)
    ax.set_xlabel("lifetime NPV (\\$M)", color=INK)
    lo_x, hi_x = min(tor.npv_a.min(), tor.npv_b.min(), base), max(tor.npv_a.max(), tor.npv_b.max(), base)
    pad = (hi_x - lo_x) * 0.45 + 1
    ax.set_xlim(lo_x - pad, hi_x + pad)
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"What moves the NPV of {tb}?\nInstalled 2027, load +{mid:.2%}/yr, {a.year} prices: base {base:+.1f} \\$M",
                 fontsize=10.5, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#257de0", label="first value"), Patch(color="#f47230", label="second value")],
              frameon=False, fontsize=8, loc="lower right")
    fig.text(.01, .01, "One input changed at a time. RA bars revalue the base dispatch (tuned for \\$38/\\$14). "
             "Price-year bars re-dispatch with that year's prices and load shape.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(f"{a.out}/tornado.png", dpi=150); plt.close(fig)

    print("\nBest size per rate and duration (lifetime NPV, $M):")
    print(best[["rate", "hours", "lp_mw", "best_battery", "best_npv"]].round(2).to_string(index=False))
    print("\nTornado (sorted):")
    print(tor.iloc[::-1][["input", "low_label", "npv_a", "high_label", "npv_b", "span"]].round(2).to_string(index=False))
    print("done ->", a.out)


if __name__ == "__main__":      # required: parallel workers (spawn) re-import this file
    main()
