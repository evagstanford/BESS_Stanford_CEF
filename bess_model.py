"""
BESS dispatch model for the Stanford Central Energy Facility (CEF).

Replaces DER-CAM / HOMER / DER-VET with a small, transparent linear program.

What it does
------------
For each day in the load data, and for each battery size, it solves an LP that
chooses battery charge/discharge every 15 minutes:

    grid_import[t] + unserved[t] = load[t] + charge[t] - discharge[t]
    soc[t] = soc[t-1] + eta_c*charge[t]*dt - discharge[t]*dt/eta_d
    soc at end of day = soc at start of day (no free energy)
    grid_import[t] <= import limit (54 MVA * power factor)

Objectives (pick with `mode`):
    "cost"  : min  sum(LMP * grid * dt) + VOLL * unserved + degradation * discharge
               subject to  sum(discharge)*dt <= max_cycles_per_day * rated MWh
    "peak"  : min  max grid draw during 4-9 PM (+ tiny cost tie-breaker)
    "eps"   : min  cost  subject to  grid draw in 4-9 PM <= eps_cap   (tradeoff curve)

The measured CEF load already contains the chillers' response to thermal storage,
so the thermal plant is treated as a fixed load (the battery is added on top).
That is the same simplification DER-VET makes. See README for what this means.

Inputs
------
load file : the CSV/XLSX from Stanford, 15-min kWh, columns
            "CEF electric load (kWh)", "Campus Electric Load (kWh)",
            "Total Electric Load (kWh)"  (+ a timestamp column)
price file: CSV with a timestamp column and an "lmp" column in $/MWh
            (hourly or 15-min; it is forward-filled onto the load index).
            Optional "co2" column in kg/MWh for emissions.
"""
from __future__ import annotations

import dataclasses as dc
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dc.dataclass
class Battery:
    name: str
    power_mw: float
    hours: float
    rte: float = 0.85            # round-trip efficiency (AC-AC); NREL 4-h Li-ion (DER-VET doc)
    soc_min: float = 0.05        # fraction of energy
    soc_max: float = 0.95
    soc_start: float = 0.50      # start/end of each day

    @property
    def energy_mwh(self):
        return self.power_mw * self.hours


@dc.dataclass
class Site:
    import_limit_mva: float = 54.0
    power_factor: float = 1.0     # MW = MVA * pf ; DER-VET doc assumes pf ~1 (54 MW).
                                  # Energy Ops measured 0.97 +/- 0.02 -> run --pf 0.97 as a sensitivity
    voll: float = 15_000.0        # $/MWh value of lost load (unserved energy); raised from $10k on 2026-11-28
    degradation: float = 0.0      # $/MWh discharged; 0 = no cycle degradation (DER-VET Run 1)
    max_cycles_per_day: float = 1.0  # daily discharge <= this x rated MWh (DER-VET Run 1); None = no limit
    allow_export: bool = False    # sell battery energy back at LMP
    peak_start_hr: int = 16       # 4 PM
    peak_end_hr: int = 21         # 9 PM (exclusive)
    no_charge_in_window: bool = True  # forbid charging 4-9 PM (grid-relief rule)
    # PG&E B-20 Transmission, Direct Access delivery charges (Sheets 61081/61082-E, eff. 2026-03-01):
    # maximum demand, any 15 min in the billing month, summer and winter alike:
    # $11.03 transmission + $0.03 reliability services + $6.13 distribution.
    # Peak (4-9 PM) and part-peak delivery demand charges are $0 for DA transmission customers.
    demand_charge_per_kw_month: float = 17.19
    # Avoided RA (Stanford's own DA/ESP obligation) is set by load in the 4-9 PM window,
    # so the battery only earns it for MW it actually holds through that window on every
    # day of the month. ra_commit=True: each month's LP chooses that MW (0 .. ra_commit_mw)
    # against the demand charge and energy savings.
    ra_commit: bool = True
    # Avoided RA price used in the dispatch, $/kW-month (user-supplied estimate; CPUC system
    # RA averaged ~$14 in 2023 and ~$26 in 2024). Jul-Sep vs other months.
    ra_q3_per_kw_month: float = 38.0
    ra_other_per_kw_month: float = 14.0

    def ra_rate(self, month: int) -> float:
        return self.ra_q3_per_kw_month if month in (7, 8, 9) else self.ra_other_per_kw_month

    @property
    def import_limit_mw(self):
        return self.import_limit_mva * self.power_factor


# Days where measured load is not real demand (grid outages, confirmed by Stanford
# Energy Ops). Excluded from annual runs and typical-day selection.
KNOWN_OUTAGES = {
    "2022-06-21": "wildfire damaged PG&E Jefferson feed; partial supply on Cooley Landing feed",
    "2022-06-22": "same outage, campus under ~4 MW until morning, reduced capacity",
    "2022-06-23": "recovery from outage, load still well below normal",
    "2023-03-21": "full outage ~3.5 h, weather event",
    "2026-02-17": "full outage ~2 h, lightning strike",
}
OUTAGE_DAYS = pd.to_datetime(list(KNOWN_OUTAGES))

DEFAULT_BATTERIES = [
    Battery("No BESS", 0, 4),
    Battery("10 MW x 4h", 10, 4),
    Battery("20 MW x 4h", 20, 4),
    Battery("20 MW x 8h", 20, 8),
    Battery("50 MW x 4h", 50, 4),
]


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_stanford_file(path: str) -> pd.DataFrame:
    """Read the Stanford historian export and return MW at 15-min resolution.

    Returns a DataFrame indexed by timestamp with columns cef_mw, campus_mw, total_mw.
    Values are labeled "kWh" but are average kW per 15-min interval: annual sums
    as kW match Stanford's 2017 totals (274.9 GWh), as 15-min kWh they would be 4x too high.
    MW = kW / 1000
    """
    is_xl = str(path).lower().endswith((".xlsx", ".xls"))
    reader = pd.read_excel if is_xl else (lambda p, **k: pd.read_csv(p, low_memory=False, **k))
    # The real export has a few metadata rows (date range, "15m") above the
    # header, so locate the row that contains "electric load".
    peek = reader(path, header=None, nrows=30)
    hdr = 0
    for i, row in peek.iterrows():
        if any("electric load" in str(v).lower() for v in row.values):
            hdr = i
            break
    raw = reader(path, header=hdr)
    raw.columns = [f"col{j}" if str(c).startswith("Unnamed") else str(c)
                   for j, c in enumerate(raw.columns)]

    # The export has a second header row with SCADA tag names ("Device_1....").
    # Drop any row whose numeric columns are not numbers.
    cols = {c.lower(): c for c in raw.columns}

    def find(*keys):
        for lc, c in cols.items():
            if all(k in lc for k in keys):
                return c
        raise KeyError(f"No column containing {keys} in {list(raw.columns)}")

    c_cef = find("cef")
    c_campus = find("campus")
    c_total = find("total")
    # timestamp = first column that is not one of the load columns
    ts_candidates = [c for c in raw.columns if c not in (c_cef, c_campus, c_total)]
    c_ts = max(ts_candidates,
               key=lambda c: pd.to_datetime(raw[c], errors="coerce").notna().sum())

    df = raw[[c_ts, c_cef, c_campus, c_total]].copy()
    df.columns = ["ts", "cef", "campus", "total"]
    for c in ["cef", "campus", "total"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # "Total" is an Excel SUM formula, so it reads 0 (not blank) when the meters
    # are missing. Treat zero totals and rows with a missing part as gaps.
    bad = (df["total"] <= 0) | df["cef"].isna() | df["campus"].isna()
    df.loc[bad, ["cef", "campus", "total"]] = float("nan")
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"]).set_index("ts").sort_index()
    df = df[~df.index.duplicated()]

    # Regularize to 15 min and fill short gaps (<= 1 h); long gaps stay NaN and
    # those days are skipped.
    df = df.resample("15min").mean()
    df = df.interpolate(limit=4)

    out = pd.DataFrame(index=df.index)
    out["cef_mw"] = df["cef"] / 1000
    out["campus_mw"] = df["campus"] / 1000
    out["total_mw"] = df["total"] / 1000
    # If total missing but parts exist, rebuild it.
    miss = out["total_mw"].isna()
    out.loc[miss, "total_mw"] = out.loc[miss, "cef_mw"] + out.loc[miss, "campus_mw"]
    return out


def load_prices(path: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Read an LMP csv (timestamp, lmp[, co2]) and align it to the load index."""
    p = pd.read_csv(path)
    ts = [c for c in p.columns if c.lower() not in ("lmp", "co2")][0]
    p[ts] = pd.to_datetime(p[ts])
    p = p.set_index(ts).sort_index()
    p = p[~p.index.duplicated()]
    # hourly prices -> 15-min: carry forward at most 2 h (covers the DST spring-forward hour). Longer gaps
    # (e.g. missing days) stay NaN so run_period skips those days instead of
    # filling them with a flat stale price.
    p = p.reindex(p.index.union(index)).ffill(limit=8).reindex(index)
    if "co2" not in p:
        p["co2"] = np.nan
    return p[["lmp", "co2"]]


def ra_commit_mw(bat: "Battery", site: Site) -> float:
    """MW the battery can hold for the whole 4-9 PM window (5 h) from a full usable charge.
    4-h battery: 0.90 x 4 h x sqrt(0.85) / 5 h = 0.66 x nameplate; 8-h battery: nameplate."""
    if bat.power_mw <= 0:
        return 0.0
    hrs = site.peak_end_hr - site.peak_start_hr
    usable = (bat.soc_max - bat.soc_min) * bat.energy_mwh * np.sqrt(bat.rte)
    return 0.995 * min(bat.power_mw, usable / hrs)


# ----------------------------------------------------------------------------
# One-day LP
# ----------------------------------------------------------------------------
def solve_day(load_mw, lmp, hours_of_day, bat: Battery, site: Site,
              mode="cost", eps_cap=None, dt=0.25, soc_start=None, soc_end="same",
              smooth_shed=True, grid_cap=None, ra_mw=0.0):
    """Solve one day. Returns dict of arrays + scalars, or None if infeasible.

    smooth_shed : if load must go unserved, spread it as a constant shed level
                  instead of an arbitrary on/off pattern (2nd-stage LP, see below).

    ra_mw     : minimum discharge (MW) in every 4-9 PM interval (RA commitment)
    grid_cap  : cap on grid import in every interval (MW); set by run_period from the
                month's demand-charge optimum. None = only the 54 MVA import limit.
    soc_start : fraction of rated MWh at the start of the day (default bat.soc_start)
    soc_end   : "same" (default) = end at the start level, so the battery cannot
                use energy it did not buy that day; "free" = may end anywhere in
                [soc_min, soc_max] (e.g. pre-charged the night before a heat wave);
                or a fraction.
    """
    n = len(load_mw)
    load_mw = np.asarray(load_mw, float)
    lmp = np.asarray(lmp, float)
    hrs = np.asarray(hours_of_day)
    win = (hrs >= site.peak_start_hr) & (hrs < site.peak_end_hr)

    P = bat.power_mw
    E = bat.energy_mwh
    eta = np.sqrt(bat.rte) if P > 0 else 1.0
    e0 = (bat.soc_start if soc_start is None else soc_start) * E
    if soc_end == "same":
        end_lo = end_hi = e0
    elif soc_end == "free":
        end_lo, end_hi = bat.soc_min * E, bat.soc_max * E
    else:
        end_lo = end_hi = soc_end * E

    # variable blocks: c, d, e, g, s, z
    ic, id_, ie, ig, is_ = (np.arange(n) + k * n for k in range(5))
    iz = 5 * n
    nv = 5 * n + 1

    # ---- objective
    cost = np.zeros(nv)
    cost[ig] = lmp * dt
    cost[is_] = site.voll * dt
    cost[id_] = site.degradation * dt
    if mode == "peak":
        # lexicographic: first avoid unserved energy, then minimize the 4-9 PM peak,
        # then (tie-break) cost
        obj = cost * 1e-6
        obj[is_] = 1e3 * dt
        obj[iz] = 1.0
    else:
        obj = cost

    # ---- bounds
    g_hi = np.full(n, site.import_limit_mw if grid_cap is None else min(site.import_limit_mw, grid_cap))
    if mode == "eps" and eps_cap is not None:
        g_hi[win] = np.minimum(g_hi[win], eps_cap)
    g_lo = -P if site.allow_export else 0.0
    c_hi = np.where(win & site.no_charge_in_window, 0.0, P)
    bounds = (
        [(0, c_hi[t]) for t in range(n)]               # charge
        + [((ra_mw if win[t] else 0.0), P) for t in range(n)]  # discharge (>= RA MW in window)
        + [(bat.soc_min * E, bat.soc_max * E)] * (n - 1) + [(end_lo, end_hi)]  # soc, end
        + [(g_lo, g_hi[t]) for t in range(n)]          # grid
        + [(0, None)] * n                              # unserved
        + [(0, None)]                                  # z (peak)
    )

    # ---- equalities
    rows, cols, vals = [], [], []
    beq = []
    r = 0
    # power balance: g - c + d + s = L
    for t in range(n):
        rows += [r] * 4
        cols += [ig[t], ic[t], id_[t], is_[t]]
        vals += [1, -1, 1, 1]
        beq.append(load_mw[t]); r += 1
    # soc: e[t] - e[t-1] - eta*dt*c + dt/eta*d = 0   (e[-1] = e0)
    for t in range(n):
        rows += [r, r, r]
        cols += [ie[t], ic[t], id_[t]]
        vals += [1, -eta * dt, dt / eta]
        if t > 0:
            rows.append(r); cols.append(ie[t - 1]); vals.append(-1)
            beq.append(0.0)
        else:
            beq.append(e0)
        r += 1
    Aeq = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nv))

    # ---- inequalities
    ub_rows, ub_cols, ub_vals, bub = [], [], [], []
    k = 0
    if mode == "peak":   # g[t] - z <= 0 in window
        for t in np.where(win)[0]:
            ub_rows += [k, k]; ub_cols += [ig[t], iz]; ub_vals += [1, -1]
            bub.append(0.0); k += 1
    if P > 0 and site.max_cycles_per_day is not None:   # sum(d)*dt <= cycles * E
        ub_rows += [k] * n; ub_cols += list(id_); ub_vals += [dt] * n
        bub.append(site.max_cycles_per_day * E); k += 1
    Aub = sparse.csr_matrix((ub_vals, (ub_rows, ub_cols)), shape=(k, nv)) if k else None
    bub = np.array(bub) if k else None

    res = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.array(beq),
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = res.x

    # ---- stage 2: spread any unserved load evenly (constant shed level k)
    # Stage 1 fixes how MUCH load goes unserved, but every way of spreading it over
    # the day scores the same, so the solver returns an arbitrary on/off pattern.
    # Here we lock stage 1's results (unserved MWh within 1e-6, 4-9 PM peak within
    # 1e-6 MW in peak mode, cost within $1) and minimise s_max = the largest
    # unserved MW in any interval, via unserved[t] <= s_max for every 15-min interval.
    if smooth_shed and x[is_].sum() * dt > 1e-6:
        ismax = nv
        A1 = sparse.hstack([Aub, sparse.csr_matrix((Aub.shape[0], 1))]) if Aub is not None else None
        A_s = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n)],
                                 (np.r_[np.arange(n), np.arange(n)], np.r_[is_, np.full(n, ismax)])),
                                shape=(n, nv + 1))
        lock, lock_b = [np.r_[cost, 0.0]], [cost @ x + 1.0]   # $ cost <= stage 1 + $1
        u = np.zeros(nv + 1); u[is_] = dt                      # unserved MWh <= stage 1
        lock.append(u); lock_b.append(x[is_].sum() * dt + 1e-6)
        if mode == "peak":                                     # 4-9 PM peak <= stage 1
            zz = np.zeros(nv + 1); zz[iz] = 1.0
            lock.append(zz); lock_b.append(x[iz] + 1e-6)
        A_lock = sparse.csr_matrix(np.vstack(lock))
        A2 = sparse.vstack([M for M in (A1, A_s, A_lock) if M is not None]).tocsr()
        b2 = np.r_[bub if bub is not None else [], np.zeros(n), lock_b]
        Aeq2 = sparse.hstack([Aeq, sparse.csr_matrix((Aeq.shape[0], 1))]).tocsr()
        obj2 = np.zeros(nv + 1); obj2[ismax] = 1.0
        res2 = linprog(obj2, A_ub=A2, b_ub=b2, A_eq=Aeq2, b_eq=np.array(beq),
                       bounds=bounds + [(0, None)], method="highs")
        if res2.status == 0:
            x = res2.x[:nv]
    g = x[ig]; c = x[ic]; d = x[id_]; e = x[ie]; s = x[is_]
    return dict(
        grid=g, charge=c, discharge=d, soc=e, unserved=s,
        energy_cost=float(np.sum(lmp * g * dt)),
        peak_window_mw=float(g[win].max()),
        window_mwh=float(g[win].sum() * dt),
        day_peak_mw=float(g.max()),
        unserved_mwh=float(s.sum() * dt),
        # Unserved load is not bought, so energy_cost alone makes shedding look cheap.
        # total_cost prices it at VOLL; use total_cost whenever unserved_mwh > 0.
        unserved_cost=float(s.sum() * dt * site.voll),
        total_cost=float(np.sum(lmp * g * dt) + s.sum() * dt * site.voll),
        discharged_mwh=float(d.sum() * dt),
        exported_mwh=float(-np.minimum(g, 0).sum() * dt),
        soc_drawdown_mwh=float(e0 - e[-1]),   # stored energy used up, bought on an earlier day
        ra_window_min_mw=float(d[win].min()) if win.any() else 0.0,  # MW held through 4-9 PM
    )


# ----------------------------------------------------------------------------
# Multi-day runs
# ----------------------------------------------------------------------------
def run_period(df: pd.DataFrame, prices: pd.DataFrame, bat: Battery, site: Site,
               mode="cost", load_col="total_mw", load_scale=1.0, load_add_mw=0.0,
               keep_series=False, exclude_days=OUTAGE_DAYS):
    """Run day-by-day over df. Returns (daily results DataFrame, 15-min series or None).

    Days in `exclude_days` (default: known grid outages) are skipped.
    """
    out, series = [], []
    skip = set(pd.DatetimeIndex(exclude_days).normalize()) if exclude_days is not None else set()
    days = []
    for day, g in df.groupby(df.index.normalize()):
        if day in skip:
            continue
        if len(g) not in (92, 96, 100) or g[load_col].isna().any():
            continue  # skip partial / gappy days (92/100 = DST change days)
        L = g[load_col].values * load_scale + load_add_mw
        pr = prices.loc[g.index, "lmp"].values
        if np.isnan(pr).any():
            continue
        days.append((day, g, L, pr))

    # B-20 max-demand charge + RA commitment: one month LP picks the cap M and the
    # RA MW K together (solve_month); each day is then re-solved with M and K fixed.
    plan = {}
    if mode == "cost" and bat.power_mw > 0:
        months = {}
        for d in days:
            months.setdefault((d[0].year, d[0].month), []).append(d)
        for k, md in months.items():
            plan[k] = solve_month(md, bat, site, site.ra_rate(k[1]))

    for day, g, L, pr in days:
        cap, K = plan.get((day.year, day.month), (None, 0.0))
        r = solve_day(L, pr, g.index.hour, bat, site, mode=mode, grid_cap=cap, ra_mw=K)
        if r is None:   # numerical edge case: relax the RA commitment, then the cap
            r = solve_day(L, pr, g.index.hour, bat, site, mode=mode, grid_cap=cap)
        if r is None:
            r = solve_day(L, pr, g.index.hour, bat, site, mode=mode)
        if r is None:
            continue
        r["month_cap_mw"] = np.nan if cap is None else cap
        r["ra_commit_mw"] = K
        co2 = prices.loc[g.index, "co2"].values
        emis = float(np.nansum(co2 * r["grid"] * 0.25)) / 1000 if not np.isnan(co2).all() else np.nan
        out.append(dict(
            date=day, battery=bat.name, load_peak_mw=L.max(),
            hours_over_limit_nobess=float((L > site.import_limit_mw).sum() * 0.25),
            emissions_t=emis,
            **{k: v for k, v in r.items() if np.isscalar(v)},
        ))
        if keep_series:
            series.append(pd.DataFrame(dict(
                load=L, lmp=pr, grid=r["grid"], charge=r["charge"],
                discharge=r["discharge"], soc=r["soc"], unserved=r["unserved"]),
                index=g.index))
    daily = pd.DataFrame(out)
    ser = pd.concat(series) if series else None
    return daily, ser


def solve_month(month_days, bat: Battery, site: Site, ra_rate_per_kw_month: float, dt=0.25):
    """One LP for a whole billing month. Days keep their own SoC rule (start = end), but
    share two variables:
      M : monthly max grid import (MW)  -> B-20 max-demand charge, $/kW-month x M
      K : RA commitment (MW): discharge >= K in every 4-9 PM interval of every day,
          0 <= K <= ra_commit_mw(bat) (what the battery can hold for the 5-h window)
    min  sum(LMP * g * dt) + VOLL_lp * unserved + D * M - RA_rate * K
    Unserved load is priced prohibitively (1e6 $/MWh) here so the solver never sheds
    load to cut M or to meet K. Returns (M, K)."""
    P, E = bat.power_mw, bat.energy_mwh
    eta = np.sqrt(bat.rte)
    e0 = bat.soc_start * E
    Kmax = ra_commit_mw(bat, site) if site.ra_commit else 0.0
    D = site.demand_charge_per_kw_month * 1000
    R = ra_rate_per_kw_month * 1000
    N = sum(len(L) for _, _, L, _ in month_days)
    nv = 5 * N + 2
    iM, iK = 5 * N, 5 * N + 1
    obj = np.zeros(nv); lo = np.zeros(nv); hi = np.full(nv, np.inf)
    eq_r, eq_c, eq_v, beq = [], [], [], []
    ub_r, ub_c, ub_v, bub = [], [], [], []
    re = ru = 0
    o = 0
    for _, g, L, pr in month_days:
        n = len(L); hrs = np.asarray(g.index.hour)
        win = (hrs >= site.peak_start_hr) & (hrs < site.peak_end_hr)
        ic, id_, ie, ig, is_ = (o + np.arange(n) + k * N for k in range(5))
        obj[ig] = pr * dt; obj[is_] = 1e6 * dt; obj[id_] = site.degradation * dt
        hi[ic] = np.where(win & site.no_charge_in_window, 0.0, P)
        hi[id_] = P
        lo[ie] = bat.soc_min * E; hi[ie] = bat.soc_max * E
        lo[ie[-1]] = hi[ie[-1]] = e0
        lo[ig] = -P if site.allow_export else 0.0; hi[ig] = site.import_limit_mw
        t = np.arange(n)
        # balance: g - c + d + s = L
        rr = re + t
        eq_r += [rr] * 4; eq_c += [ig, ic, id_, is_]; eq_v += [np.ones(n), -np.ones(n), np.ones(n), np.ones(n)]
        beq.append(np.asarray(L, float)); re += n
        # soc: e[t] - e[t-1] - eta dt c + dt/eta d = 0
        rr = re + t
        eq_r += [rr, rr, rr, rr[1:]]; eq_c += [ie, ic, id_, ie[:-1]]
        eq_v += [np.ones(n), np.full(n, -eta * dt), np.full(n, dt / eta), -np.ones(n - 1)]
        b = np.zeros(n); b[0] = e0; beq.append(b); re += n
        # g - M <= 0
        rr = ru + t
        ub_r += [rr, rr]; ub_c += [ig, np.full(n, iM)]; ub_v += [np.ones(n), -np.ones(n)]
        bub.append(np.zeros(n)); ru += n
        # K - d <= 0 in window
        w = np.where(win)[0]; rr = ru + np.arange(len(w))
        ub_r += [rr, rr]; ub_c += [np.full(len(w), iK), id_[w]]; ub_v += [np.ones(len(w)), -np.ones(len(w))]
        bub.append(np.zeros(len(w))); ru += len(w)
        # cycles: sum d dt <= cycles * E
        if site.max_cycles_per_day is not None:
            ub_r.append(np.full(n, ru)); ub_c.append(id_); ub_v.append(np.full(n, dt))
            bub.append(np.array([site.max_cycles_per_day * E])); ru += 1
        o += n
    obj[iM] = D; obj[iK] = -R
    hi[iM] = site.import_limit_mw; hi[iK] = Kmax
    cat = np.concatenate
    Aeq = sparse.csr_matrix((cat(eq_v), (cat(eq_r), cat(eq_c))), shape=(re, nv))
    Aub = sparse.csr_matrix((cat(ub_v), (cat(ub_r), cat(ub_c))), shape=(ru, nv))
    res = linprog(obj, A_ub=Aub, b_ub=cat(bub), A_eq=Aeq, b_eq=cat(beq),
                  bounds=list(zip(lo, hi)), method="highs")
    if res.status != 0:
        return None, 0.0
    return float(res.x[iM]), float(res.x[iK])


def tradeoff_curve(day_df, prices, bat: Battery, site: Site, n_points=12,
                   load_col="total_mw", load_scale=1.0):
    """Epsilon-constraint sweep for one day: cap 4-9 PM draw, minimize cost."""
    L = day_df[load_col].values * load_scale
    pr = prices.loc[day_df.index, "lmp"].values
    hrs = day_df.index.hour
    lo = solve_day(L, pr, hrs, bat, site, mode="peak")
    hi = solve_day(L, pr, hrs, bat, site, mode="cost")
    if lo is None or hi is None:
        return pd.DataFrame()
    caps = np.linspace(lo["peak_window_mw"], hi["peak_window_mw"], n_points)
    rows = []
    for cap in caps:
        r = solve_day(L, pr, hrs, bat, site, mode="eps", eps_cap=cap + 1e-6)
        if r is None or r["unserved_mwh"] > lo["unserved_mwh"] + 1e-3:
            continue  # only keep caps reachable without extra load shedding
        rows.append(dict(battery=bat.name, cap_mw=cap,
                         peak_window_mw=r["peak_window_mw"],
                         energy_cost=r["energy_cost"],
                         unserved_mwh=r["unserved_mwh"], total_cost=r["total_cost"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Economics
# ----------------------------------------------------------------------------
@dc.dataclass
class Econ:
    # Values follow the DER-VET Run 1 doc (NREL 2025 cost update, scaled to a 2027 start).
    capex_per_kwh: float = 217.0     # $/kWh energy component
    capex_per_kw: float = 335.0      # $/kW power component
    fixed_om_per_kw_yr: float = 48.0 # $/kW-yr (NREL: 4 % of 4-h system $/kW capex)
    ra_per_kw_month: float = 5.0     # RA $/kW-month NET to Stanford, as demand response (PDR/DRAM or PG&E CBP/BIP);
                                     # haircut for DRP fees + baseline erosion. Range $4-6 (npv_report.py)
    ra_derate_4h: float = 1.0        # RA counts MW only if >= 4 h duration
    itc: float = 0.0                 # e.g. 0.30 with elective (direct) pay
    discount: float = 0.05           # nominal
    inflation: float = 0.025         # benefits and O&M escalate at this rate (constant in real terms)
    years: int = 15                  # = NREL Li-ion lifetime, so no replacement
    degradation_per_yr: float = 0.0  # savings fade; 0 = no degradation (O&M covers it at ~1 cycle/day)
    voll_counts: bool = True         # include avoided unserved energy as a benefit (not in DER-VET Run 1)


def npv(bat: Battery, annual_energy_savings: float, annual_avoided_unserved_mwh: float,
        site: Site, ec: Econ, annual_demand_savings: float = 0.0, annual_ra_value=None):
    if bat.power_mw == 0:
        return dict(capex=0, npv=0, annual_benefit=0)
    capex = bat.energy_mwh * 1000 * ec.capex_per_kwh + bat.power_mw * 1000 * ec.capex_per_kw
    capex_net = capex * (1 - ec.itc)
    ra = (bat.power_mw * 1000 * ec.ra_per_kw_month * 12 * (ec.ra_derate_4h if bat.hours >= 4 else bat.hours / 4)
          if annual_ra_value is None else annual_ra_value)
    rel = annual_avoided_unserved_mwh * site.voll if ec.voll_counts else 0.0
    om = bat.power_mw * 1000 * ec.fixed_om_per_kw_yr
    yr = np.arange(1, ec.years + 1)
    fade = (1 - ec.degradation_per_yr) ** (yr - 1)
    esc = (1 + ec.inflation) ** (yr - 1)   # year-1 values in today's $, escalated
    cash = ((annual_energy_savings + annual_demand_savings + rel) * fade + ra - om) * esc
    pv = np.sum(cash / (1 + ec.discount) ** yr)
    return dict(capex=capex, capex_net=capex_net, ra_value=ra, reliability_value=rel,
                om=om, annual_benefit=annual_energy_savings + annual_demand_savings + rel + ra - om,
                npv=pv - capex_net)
