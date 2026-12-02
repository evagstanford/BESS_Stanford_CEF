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
    Battery("15 MW x 8h", 15, 8),     # lifetime winner (lifetime.py, 1.25 %/yr)
    Battery("34 MW x 4h", 34, 4),     # best 4-hour size, same run
]


def battery_from_name(name: str) -> Battery:
    """'20 MW x 8h' -> Battery(20 MW, 8 h); 'No BESS' -> zero battery."""
    if name == "No BESS":
        return Battery("No BESS", 0, 4)
    import re
    mt = re.fullmatch(r"\s*([\d.]+)\s*MW x ([\d.]+)h\s*", name)
    if not mt:
        raise ValueError(f"can't parse battery name {name!r} (expected e.g. '20 MW x 4h')")
    return Battery(name, float(mt.group(1)), float(mt.group(2)))


def battery_grid(mw_list, hours_list) -> list:
    """No BESS + every (power, duration) combination, e.g. ([5, 10, 20], [4, 8])."""
    return [Battery("No BESS", 0, 4)] + [Battery(f"{p:g} MW x {h:g}h", float(p), float(h))
                                         for h in hours_list for p in mw_list]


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


def load_prices(path: str, index: pd.DatetimeIndex, co2_path: str = None) -> pd.DataFrame:
    """Read an LMP csv (timestamp, lmp[, co2]) and align it to the load index.
    co2_path: optional separate emissions file (timestamp, co2 in kg/MWh), e.g. the 15-min
    SGIP marginal emissions rate from prep_sgip_moer.py; overrides any co2 column."""
    p = pd.read_csv(path)
    ts = [c for c in p.columns if c.lower() not in ("lmp", "co2")][0]
    p[ts] = pd.to_datetime(p[ts])
    p = p.set_index(ts).sort_index()
    p = p[~p.index.duplicated()]
    # hourly prices -> 15-min: carry forward at most 2 h (covers the DST spring-forward hour). Longer gaps
    # (e.g. missing days) stay NaN so run_period skips those days instead of
    # filling them with a flat stale price.
    p = p.reindex(p.index.union(index)).ffill(limit=8).reindex(index)
    if co2_path:
        c = pd.read_csv(co2_path)
        c["timestamp"] = pd.to_datetime(c["timestamp"])
        c = c.set_index("timestamp").sort_index()
        c = c[~c.index.duplicated()]["co2"]
        p["co2"] = c.reindex(c.index.union(index)).ffill(limit=4).reindex(index)
    if "co2" not in p:
        p["co2"] = np.nan
    return p[["lmp", "co2"]]


def apply_ra(site: Site, spec) -> Site:
    """Set the avoided-RA price from a CLI string: "Q3,other" ($/kW-month) or one value for all months.
    A zero price also turns off the RA commitment, so the dispatch ignores RA entirely.
    None leaves the defaults. Use a separate run cache per RA setting (cache rows are keyed by size only)."""
    if spec is None or str(spec).strip() == "":
        return site
    v = [float(x) for x in str(spec).split(",")]
    site.ra_q3_per_kw_month, site.ra_other_per_kw_month = (v[0], v[0]) if len(v) == 1 else (v[0], v[1])
    site.ra_commit = site.ra_q3_per_kw_month > 0 or site.ra_other_per_kw_month > 0
    return site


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
              smooth_shed=True, grid_cap=None, ra_mw=0.0, smooth_dispatch=False):
    """Solve one day. Returns dict of arrays + scalars, or None if infeasible.

    smooth_shed : if load must go unserved, spread it as a constant shed level
                  instead of an arbitrary on/off pattern (2nd-stage LP, see below).

    smooth_dispatch : charts only. Among schedules with the same cost (within $1), unserved
                load and 4-9 PM peak, return the one with the smallest total change in
                battery power from one interval to the next. Hourly prices are flat across
                four 15-min intervals, so otherwise the solver may bunch an hour's
                discharge into one interval (a visual spike). Doesn't change any result.
    ra_mw     : minimum NET discharge (discharge - charge, MW) in every 4-9 PM interval (RA commitment)
    grid_cap  : cap on grid import in every interval (MW); set by run_period from the
                month's demand-charge optimum. None = only the 54 MVA import limit.
    soc_start : fraction of rated MWh at the start of the day (default bat.soc_start)
    soc_end   : (lo, hi) fraction range; or "same" = end at the start level, so the battery cannot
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
    elif isinstance(soc_end, tuple):          # (lo, hi) fractions
        end_lo, end_hi = soc_end[0] * E, soc_end[1] * E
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
        + [(0.0, P)] * n                               # discharge (RA: net discharge row below)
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
    if ra_mw > 0:   # RA: NET discharge d - c >= ra_mw in every 4-9 PM interval
        for t in np.where(win)[0]:
            ub_rows += [k, k]; ub_cols += [ic[t], id_[t]]; ub_vals += [1, -1]
            bub.append(-ra_mw); k += 1
    Aub = sparse.csr_matrix((ub_vals, (ub_rows, ub_cols)), shape=(k, nv)) if k else None
    bub = np.array(bub) if k else None

    res = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.array(beq),
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = res.x

    # ---- peak mode, stage 1b: lock the minimum unserved energy and 4-9 PM peak, then
    # minimise cost. (A 1e-6 cost weight in stage 1 is below solver tolerance, so the
    # schedule outside the window could come back arbitrary, e.g. a stray discharge.)
    if mode == "peak":
        u = np.zeros(nv); u[is_] = dt
        zz = np.zeros(nv); zz[iz] = 1.0
        A_l = sparse.csr_matrix(np.vstack([u, zz]))
        A_pk = sparse.vstack([M for M in (Aub, A_l) if M is not None]).tocsr()
        b_pk = np.r_[bub if bub is not None else [], x[is_].sum() * dt + 1e-6, x[iz] + 1e-6]
        res_c = linprog(cost, A_ub=A_pk, b_ub=b_pk, A_eq=Aeq, b_eq=np.array(beq),
                        bounds=bounds, method="highs")
        if res_c.status == 0:
            x = res_c.x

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

    # ---- stage 3 (charts only): smoothest battery profile at the same cost / peak / unserved
    if smooth_dispatch and P > 0:
        m_ = n - 1
        ir = nv + np.arange(m_)                     # ramp variables r[t] >= |b[t+1] - b[t]|
        rr, cc, vv = [], [], []
        for t in range(m_):                         # b = d - c
            for sign, row in ((1, 2 * t), (-1, 2 * t + 1)):
                rr += [row] * 5
                cc += [id_[t + 1], ic[t + 1], id_[t], ic[t], ir[t]]
                vv += [sign, -sign, -sign, sign, -1]
        A_r = sparse.csr_matrix((vv, (rr, cc)), shape=(2 * m_, nv + m_))
        lock, lock_b = [np.r_[cost, np.zeros(m_)]], [cost @ x + 1.0]
        if mode == "peak":
            zz = np.zeros(nv + m_); zz[iz] = 1.0
            lock.append(zz); lock_b.append(x[iz] + 1e-6)
        A_lock = sparse.csr_matrix(np.vstack(lock))
        A1 = sparse.hstack([Aub, sparse.csr_matrix((Aub.shape[0], m_))]) if Aub is not None else None
        A3 = sparse.vstack([M for M in (A1, A_r, A_lock) if M is not None]).tocsr()
        b3 = np.r_[bub if bub is not None else [], np.zeros(2 * m_), lock_b]
        Aeq3 = sparse.hstack([Aeq, sparse.csr_matrix((Aeq.shape[0], m_))]).tocsr()
        b3s = list(bounds)
        for t in range(n):                          # keep stage-2 unserved pattern
            b3s[is_[t]] = (0, x[is_[t]] + 1e-6)
        obj3 = np.r_[np.zeros(nv), np.ones(m_)]
        res3 = linprog(obj3, A_ub=A3, b_ub=b3, A_eq=Aeq3, b_eq=np.array(beq),
                       bounds=b3s + [(0, None)] * m_, method="highs")
        if res3.status == 0:
            x = res3.x[:nv]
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
        ra_window_min_mw=float((d - c)[win].min()) if win.any() else 0.0,  # net MW held through 4-9 PM
    )


# ----------------------------------------------------------------------------
# Multi-day runs
# ----------------------------------------------------------------------------
def collect_days(df: pd.DataFrame, prices: pd.DataFrame, load_col="total_mw", load_scale=1.0,
                 load_add_mw=0.0, exclude_days=OUTAGE_DAYS) -> list:
    """Usable days as (day, 15-min frame, load MW, LMP): skips outage days, partial or gappy
    days (92/100 intervals = DST change days are kept) and days without prices."""
    skip = set(pd.DatetimeIndex(exclude_days).normalize()) if exclude_days is not None else set()
    days = []
    for day, g in df.groupby(df.index.normalize()):
        if day in skip:
            continue
        if len(g) not in (92, 96, 100) or g[load_col].isna().any():
            continue
        L = g[load_col].values * load_scale + load_add_mw
        pr = prices.loc[g.index, "lmp"].values
        if np.isnan(pr).any():
            continue
        days.append((day, g, L, pr))
    return days


def run_period(df: pd.DataFrame, prices: pd.DataFrame, bat: Battery, site: Site,
               mode="cost", load_col="total_mw", load_scale=1.0, load_add_mw=0.0,
               keep_series=False, exclude_days=OUTAGE_DAYS):
    """Run day-by-day over df. Returns (daily results DataFrame, 15-min series or None).

    Days in `exclude_days` (default: known grid outages) are skipped.
    """
    out, series = [], []
    days = collect_days(df, prices, load_col, load_scale, load_add_mw, exclude_days)

    # Year-long LP (solve_year): SoC carried over day to day; in cost mode it also picks
    # each month's demand cap M and RA commitment K. Each day is then re-solved with its
    # start/end SoC (and M, K) fixed from that solution, which reproduces the year-long
    # dispatch day by day.
    plan = solve_year(days, bat, site, mode) if (bat.power_mw > 0 and mode in ("cost", "peak")) else None
    tol = 1e-5
    for i, (day, g, L, pr) in enumerate(days):
        kw, cap, K = {}, None, 0.0
        if plan is not None:
            s0, s1 = float(plan["soc0"][i]), float(plan["soc1"][i])
            kw = dict(soc_start=s0, soc_end=(s1 - tol, s1 + tol))
            if "cap" in plan:
                cap, K = float(plan["cap"][i]) + 1e-6, max(float(plan["K"][i]) - 1e-6, 0.0)
        r = solve_day(L, pr, g.index.hour, bat, site, mode=mode, grid_cap=cap, ra_mw=K, **kw)
        if r is None:   # numerical edge case: relax the RA commitment, then the cap
            r = solve_day(L, pr, g.index.hour, bat, site, mode=mode, grid_cap=cap, **kw)
        if r is None:
            r = solve_day(L, pr, g.index.hour, bat, site, mode=mode, **kw)
        if r is None:
            continue
        r["month_cap_mw"] = np.nan if cap is None else cap
        r["ra_commit_mw"] = K
        r["soc_start_frac"] = kw.get("soc_start", bat.soc_start)
        r["soc_end_frac"] = kw["soc_end"][0] + tol if kw else bat.soc_start
        co2 = prices.loc[g.index, "co2"].values          # kg/MWh (marginal, SGIP)
        has = not np.isnan(co2).all()
        dt_ = 0.25
        # emissions_t: grid import x MOER. emissions_served_t also counts unserved load at
        # the marginal rate, so shedding load never looks like an emissions reduction.
        emis = float(np.nansum(co2 * r["grid"] * dt_)) / 1000 if has else np.nan
        r["emissions_served_t"] = float(np.nansum(co2 * (r["grid"] + r["unserved"]) * dt_)) / 1000 if has else np.nan
        r["charge_co2_t"] = float(np.nansum(co2 * r["charge"] * dt_)) / 1000 if has else np.nan
        r["discharge_co2_t"] = float(np.nansum(co2 * r["discharge"] * dt_)) / 1000 if has else np.nan
        r["charged_mwh"] = float(r["charge"].sum() * dt_)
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


def annual_summary_row(d: pd.DataFrame, b: Battery, site: Site, growth: float) -> dict:
    """One row of annual_summary.csv from run_period's daily results (cost mode)."""
    # B-20 max-demand charge: highest 15-min import in each calendar month
    mon_peak = d.groupby(pd.to_datetime(d.date).dt.to_period("M")).day_peak_mw.max()
    demand_M = mon_peak.sum() * 1000 * site.demand_charge_per_kw_month / 1e6
    # RA credit: MW held through 4-9 PM on EVERY day of the month (min over days)
    K = ra_commit_mw(b, site) if site.ra_commit else 0.0
    if b.power_mw > 0:
        gm = d.groupby(pd.to_datetime(d.date).dt.to_period("M"))
        ra_mon = np.minimum(gm.ra_window_min_mw.min(), gm.ra_commit_mw.max())
    else:
        ra_mon = pd.Series(0.0, index=mon_peak.index)
    q3 = ra_mon.index.month.isin([7, 8, 9])
    return dict(
        growth=growth, battery=b.name, days=len(d),
        energy_cost_M=d.energy_cost.sum() / 1e6,
        # 4-9 PM draw in the COST-objective run (not a peak-reduction metric; see peakobj_*)
        costrun_max_peak_window_mw=d.peak_window_mw.max(),
        costrun_mean_peak_window_mw=d.peak_window_mw.mean(),
        window_mwh=d.window_mwh.sum(),
        unserved_mwh=d.unserved_mwh.sum(),
        unserved_cost_M=d.unserved_cost.sum() / 1e6,      # unserved MWh x VOLL
        mean_monthly_demand_mw=mon_peak.mean(),
        demand_charge_M=demand_M,                         # B-20 delivery max-demand charge
        ra_commit_max_mw=K,                              # most the battery could hold 4-9 PM
        ra_mw_avg=float(ra_mon.mean()),                  # MW actually committed, monthly avg
        ra_mw_months_q3=float(ra_mon[q3].sum()),          # sum of credited MW, Jul-Sep
        ra_mw_months_other=float(ra_mon[~q3].sum()),      # sum of credited MW, other months
        total_cost_M=d.total_cost.sum() / 1e6 + demand_M, # energy + unserved at VOLL + demand charge
        days_with_shed=int((d.unserved_mwh > 1e-6).sum()),
        hours_load_over_limit=d.hours_over_limit_nobess.sum(),
        cycles=d.discharged_mwh.sum() / max(b.energy_mwh, 1e-9) if b.power_mw else 0,
        # min_count=1: blank (NaN) when no MOER file was loaded, not a misleading 0
        emissions_kt=d.emissions_t.sum(min_count=1) / 1000,
        emissions_served_kt=d.emissions_served_t.sum(min_count=1) / 1000,     # unserved load counted at MOER
        charged_mwh=d.charged_mwh.sum(),
        discharged_mwh=d.discharged_mwh.sum(),
        charge_co2_t=d.charge_co2_t.sum(min_count=1),          # sum of charge x MOER
        discharge_co2_t=d.discharge_co2_t.sum(min_count=1),    # sum of discharge x MOER
        moer_charging=d.charge_co2_t.sum() * 1000 / max(d.charged_mwh.sum(), 1e-9) if b.power_mw else np.nan,
        moer_discharging=d.discharge_co2_t.sum() * 1000 / max(d.discharged_mwh.sum(), 1e-9) if b.power_mw else np.nan,
    )


def add_savings(summ: dict, base: dict) -> dict:
    """Savings columns vs the No BESS row (`base`) of the same growth level."""
    summ["energy_savings_k$"] = (base["energy_cost_M"] - summ["energy_cost_M"]) * 1000
    summ["avoided_unserved_mwh"] = base["unserved_mwh"] - summ["unserved_mwh"]
    summ["demand_savings_k$"] = (base["demand_charge_M"] - summ["demand_charge_M"]) * 1000
    # energy_savings_k$ alone is understated when the battery serves load that No BESS
    # shed (it has to buy that energy); total_savings_k$ = energy savings + avoided VOLL
    summ["total_savings_k$"] = (base["total_cost_M"] - summ["total_cost_M"]) * 1000
    # avoided CO2 with unserved load counted at the marginal rate (like-for-like)
    summ["avoided_emissions_t"] = (base["emissions_served_kt"] - summ["emissions_served_kt"]) * 1000
    return summ


# ---- parallel workers (spawn-safe: top-level functions; scripts that pass workers > 1 must
# guard their own code with `if __name__ == "__main__":`, because spawned workers import it)
_W = {}


def _init_worker(yr, prices, site):
    _W.update(yr=yr, prices=prices, site=site)


def _annual_task(task):
    gs, name, power, hours = task
    b = Battery(name, power, hours)
    d, _ = run_period(_W["yr"], _W["prices"], b, _W["site"], mode="cost", load_scale=gs)
    return gs, name, annual_summary_row(d, b, _W["site"], gs)


def _lifetime_lp_task(task):
    """Lifetime sizing LP for one (growth path, duration) case; builds its own day blocks."""
    yr, prices, block_loads, weights, hours, site, ec, p_max = task
    blocks = [(collect_days(yr, prices, load_scale=g), w, j) for j, (g, w) in enumerate(zip(block_loads, weights))]
    return size_lifetime(blocks, hours, site, ec, p_max)


def default_workers(per_task_gb: float = 1.0) -> int:
    """Processes to run at once: CPU cores - 1, capped by RAM (leave ~2 GB for the system)."""
    import os
    try:
        import subprocess
        ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 1e9
    except Exception:
        ram = 8.0
    return max(1, min((os.cpu_count() or 2) - 1, int((ram - 2) // per_task_gb)))


def run_sizes_cached(cache: str, yr: pd.DataFrame, prices: pd.DataFrame, site: Site,
                     bats: list, growth: list, log=print, workers: int = 1) -> pd.DataFrame:
    """Annual min-cost dispatch for every battery x growth level, cached in a CSV.

    Rows already in `cache` (same growth, same battery name) are reused, so adding sizes or
    growth levels only solves the new ones. `bats` must include No BESS (savings are relative
    to it). The cache must come from the same price year, site and RA settings.
    workers > 1 solves the missing runs in parallel processes; only this (main) process
    writes the cache. Returns all cached rows (including any not requested).
    """
    import os
    done = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["growth", "battery"])
    rows = done.to_dict("records")
    key = lambda g, n: (round(float(g), 6), n)
    have = {key(r["growth"], r["battery"]) for r in rows}
    base = {key(r["growth"], "")[0]: r for r in rows if r["battery"] == "No BESS"}
    todo = [(g, b) for g in growth for b in bats if key(g, b.name) not in have]
    if any(b.power_mw > 0 for g, b in todo) and not any(b.power_mw == 0 for b in bats):
        raise ValueError("bats must include No BESS")
    log(f"{len(bats) - 1} sizes x {len(growth)} growth levels; {len(todo)} runs to solve "
        f"({len(have)} cached in {cache}){f', {workers} workers' if workers > 1 and todo else ''}")
    pending = {}                                   # growth -> raw rows waiting for their No BESS base

    def accept(gs, name, summ):
        g6 = round(gs, 6)
        if name == "No BESS":
            base[g6] = add_savings(summ, summ)
            rows.append(base[g6])
            ready = pending.pop(g6, [])
        else:
            ready = [summ] if g6 in base else []
            if g6 not in base:
                pending.setdefault(g6, []).append(summ)
        for sm in ready:
            rows.append(add_savings(sm, base[g6]))
            r = rows[-1]
            log(f"  x{r['growth']:g} {r['battery']:>12}: energy {r['energy_savings_k$']:7.0f} k$, demand "
                f"{r['demand_savings_k$']:6.0f} k$, RA {r['ra_mw_avg']:5.1f} MW avg, {r['cycles']:.0f} cycles")
        have.add(key(gs, name))
        pd.DataFrame(rows).round(4).to_csv(cache, index=False)   # save as we go

    # No BESS first in the queue, so battery rows can be completed as soon as they arrive
    todo.sort(key=lambda gb: (gb[1].power_mw > 0, gb[0]))
    tasks = [(g, b.name, b.power_mw, b.hours) for g, b in todo]
    if workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(yr, prices, site)) as ex:
            for fut in as_completed([ex.submit(_annual_task, t) for t in tasks]):
                accept(*fut.result())
    else:
        _init_worker(yr, prices, site)
        for t in tasks:
            accept(*_annual_task(t))
    if pending:
        raise RuntimeError(f"no No BESS run for growth levels {list(pending)}")
    return pd.DataFrame(rows)


def solve_year(days, bat: Battery, site: Site, mode="cost", dt=0.25):
    """One LP over all days of the run with state of charge carried continuously from
    interval to interval and day to day. Cyclic: the SoC after the last interval equals
    the SoC before the first, so the battery can't use energy it never bought. Skipped
    days (outages, data gaps) are treated as idle (SoC unchanged across them).

    mode "cost": per month m, two shared variables
        M_m : max grid import in the month   -> B-20 max-demand charge D x M_m
        K_m : RA commitment: discharge >= K_m in every 4-9 PM interval of the month,
              0 <= K_m <= ra_commit_mw(bat), credited at the month's RA price R_m
        min  sum(LMP g dt) + 1e6 x unserved + sum_m (D M_m - R_m K_m)
      Unserved load is priced prohibitively so load is never shed to cut M or meet K.
    mode "peak": per day d, z_d >= grid in every 4-9 PM interval
        stage A: min 1e3 x unserved MWh + sum_d z_d
        stage B: lock unserved and sum_d z_d, min cost (energy + VOLL x unserved)

    Returns dict(soc0, soc1: start/end SoC fraction per day, cap, K: per day (cost mode)).
    """
    P, E = bat.power_mw, bat.energy_mwh
    eta = np.sqrt(bat.rte)
    n_d = np.array([len(L) for _, _, L, _ in days])
    N = int(n_d.sum())
    off = np.r_[0, np.cumsum(n_d)]
    L = np.concatenate([np.asarray(x[2], float) for x in days])
    lmp = np.concatenate([np.asarray(x[3], float) for x in days])
    hrs = np.concatenate([np.asarray(x[1].index.hour) for x in days])
    win = (hrs >= site.peak_start_hr) & (hrs < site.peak_end_hr)
    day_of = np.repeat(np.arange(len(days)), n_d)
    mkeys = sorted({(d.year, d.month) for d, *_ in days})
    mpos = {k: i for i, k in enumerate(mkeys)}
    mon_of_day = np.array([mpos[(d.year, d.month)] for d, *_ in days])
    mon_of = mon_of_day[day_of]
    nM = len(mkeys) if mode == "cost" else 0
    nZ = len(days) if mode == "peak" else 0
    nv = 5 * N + 2 * nM + nZ
    ic, id_, ie, ig, is_ = (np.arange(N) + k * N for k in range(5))
    iM = 5 * N + np.arange(nM); iK = 5 * N + nM + np.arange(nM); iZ = 5 * N + 2 * nM + np.arange(nZ)
    t = np.arange(N)

    lo = np.zeros(nv); hi = np.full(nv, np.inf)
    hi[ic] = np.where(win & site.no_charge_in_window, 0.0, P)
    hi[id_] = P
    lo[ie] = bat.soc_min * E; hi[ie] = bat.soc_max * E
    lo[ig] = -P if site.allow_export else 0.0; hi[ig] = site.import_limit_mw
    if nM:
        hi[iM] = site.import_limit_mw
        kmax = ra_commit_mw(bat, site) if site.ra_commit else 0.0
        hi[iK] = [kmax if site.ra_rate(m_) > 0 else 0.0 for (_, m_) in mkeys]

    # equalities: balance g - c + d + s = L ; soc e[t] - e[t-1] - eta dt c + dt/eta d = 0 (cyclic)
    prev = np.r_[N - 1, t[:-1]]
    er = np.concatenate([t, t, t, t, N + t, N + t, N + t, N + t])
    ec = np.concatenate([ig, ic, id_, is_, ie, ie[prev], ic, id_])
    ev = np.concatenate([np.ones(N), -np.ones(N), np.ones(N), np.ones(N),
                         np.ones(N), -np.ones(N), np.full(N, -eta * dt), np.full(N, dt / eta)])
    Aeq = sparse.csr_matrix((ev, (er, ec)), shape=(2 * N, nv))
    beq = np.r_[L, np.zeros(N)]

    # inequalities
    ur, uc, uv, ub = [], [], [], []
    k = 0
    def add(rows, cols, vals):
        ur.append(rows); uc.append(cols); uv.append(vals)
    if site.max_cycles_per_day is not None and P > 0:          # per-day cycle cap
        add(k + day_of, id_, np.full(N, dt)); ub.append(np.full(len(days), site.max_cycles_per_day * E)); k += len(days)
    w = np.where(win)[0]
    if nM:
        add(k + t, ig, np.ones(N)); add(k + t, iM[mon_of], -np.ones(N)); ub.append(np.zeros(N)); k += N
        rr = k + np.arange(len(w))
        # RA counts NET discharge: K_m <= d[t] - c[t] in every 4-9 PM interval (charging while
        # discharging would otherwise earn RA without lowering campus grid draw)
        add(rr, iK[mon_of[w]], np.ones(len(w))); add(rr, id_[w], -np.ones(len(w))); add(rr, ic[w], np.ones(len(w)))
        ub.append(np.zeros(len(w))); k += len(w)
    if nZ:
        rr = k + np.arange(len(w))
        add(rr, ig[w], np.ones(len(w))); add(rr, iZ[day_of[w]], -np.ones(len(w))); ub.append(np.zeros(len(w))); k += len(w)
    cat = np.concatenate
    Aub = sparse.csr_matrix((cat(uv), (cat(ur), cat(uc))), shape=(k, nv))
    bub = cat(ub)
    bounds = list(zip(lo, hi))

    cost = np.zeros(nv); cost[ig] = lmp * dt; cost[id_] = site.degradation * dt
    if mode == "cost":
        obj = cost.copy(); obj[is_] = 1e6 * dt
        obj[iM] = site.demand_charge_per_kw_month * 1000
        obj[iK] = [-site.ra_rate(m_) * 1000 for (_, m_) in mkeys]
        res = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        if res.status != 0:
            return None
        x = res.x
    else:
        objA = np.zeros(nv); objA[is_] = 1e3 * dt; objA[iZ] = 1.0
        res = linprog(objA, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        if res.status != 0:
            return None
        xa = res.x
        u = np.zeros(nv); u[is_] = dt
        zz = np.zeros(nv); zz[iZ] = 1.0
        A2 = sparse.vstack([Aub, sparse.csr_matrix(np.vstack([u, zz]))]).tocsr()
        b2 = np.r_[bub, xa[is_].sum() * dt + 1e-4, xa[iZ].sum() * (1 + 1e-7) + 1e-4]
        objB = cost.copy(); objB[is_] = site.voll * dt
        res = linprog(objB, A_ub=A2, b_ub=b2, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        x = res.x if res.status == 0 else xa

    e = x[ie]
    e_start = e[(off[:-1] - 1) % N]        # SoC before each day's first interval
    e_end = e[off[1:] - 1]
    out = dict(soc0=e_start / E, soc1=e_end / E)
    if nM:
        out["cap"] = x[iM][mon_of_day]
        out["K"] = x[iK][mon_of_day]
    return out


def tradeoff_curve(day_df, prices, bat: Battery, site: Site, n_points=12,
                   load_col="total_mw", load_scale=1.0, **soc_kw):
    """Epsilon-constraint sweep for one day: cap 4-9 PM draw, minimize cost."""
    L = day_df[load_col].values * load_scale
    pr = prices.loc[day_df.index, "lmp"].values
    hrs = day_df.index.hour
    lo = solve_day(L, pr, hrs, bat, site, mode="peak", **soc_kw)
    hi = solve_day(L, pr, hrs, bat, site, mode="cost", **soc_kw)
    if lo is None or hi is None:
        return pd.DataFrame()
    caps = np.linspace(lo["peak_window_mw"], hi["peak_window_mw"], n_points)
    rows = []
    for cap in caps:
        r = solve_day(L, pr, hrs, bat, site, mode="eps", eps_cap=cap + 1e-6, **soc_kw)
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
# NREL battery cost projections, 4-hour Li-ion, normalized to 2024 = 1.00 (real 2024$).
# Cole, Ramasamy & Turan 2025, "Cost Projections for Utility-Scale Battery Storage: 2025 Update",
# NREL/TP-6A40-93281, Table 2 (PDF pp. 23-24). Columns: low, mid, high.
NREL_2025_COST_NORM = {
    2024: (1.00, 1.00, 1.00), 2025: (0.88, 0.96, 1.05), 2026: (0.77, 0.92, 1.10), 2027: (0.73, 0.90, 1.09),
    2028: (0.69, 0.88, 1.08), 2029: (0.66, 0.86, 1.07), 2030: (0.62, 0.84, 1.06), 2031: (0.59, 0.81, 1.05),
    2032: (0.55, 0.79, 1.04), 2033: (0.51, 0.77, 1.03), 2034: (0.48, 0.75, 1.03), 2035: (0.44, 0.73, 1.02),
    2036: (0.43, 0.71, 1.01), 2037: (0.43, 0.70, 1.00), 2038: (0.42, 0.69, 1.00), 2039: (0.41, 0.68, 0.99),
    2040: (0.40, 0.66, 0.98), 2041: (0.39, 0.65, 0.98), 2042: (0.39, 0.64, 0.97), 2043: (0.38, 0.62, 0.97),
    2044: (0.37, 0.61, 0.96), 2045: (0.36, 0.60, 0.95), 2046: (0.35, 0.59, 0.95), 2047: (0.35, 0.57, 0.94),
    2048: (0.34, 0.56, 0.93), 2049: (0.33, 0.55, 0.93), 2050: (0.32, 0.53, 0.92), 2051: (0.32, 0.53, 0.92),
    2052: (0.31, 0.52, 0.91), 2053: (0.31, 0.52, 0.91), 2054: (0.31, 0.51, 0.91), 2055: (0.30, 0.50, 0.91),
    2056: (0.30, 0.50, 0.90), 2057: (0.29, 0.49, 0.90), 2058: (0.29, 0.48, 0.90), 2059: (0.29, 0.48, 0.89),
    2060: (0.28, 0.47, 0.89),
}


def cost_factor(year: int, path: str = "mid", base_year: int = 2027) -> float:
    """Real battery cost in `year` relative to `base_year` on the NREL 2025 path
    ('low' / 'mid' / 'high'; 'flat' = 1). Model capex ($217/kWh + $335/kW) is a 2027 cost."""
    if path == "flat":
        return 1.0
    j = {"low": 0, "mid": 1, "high": 2}[path]
    ys = sorted(NREL_2025_COST_NORM)
    y = min(max(year, ys[0]), ys[-1])
    return NREL_2025_COST_NORM[y][j] / NREL_2025_COST_NORM[base_year][j]


@dc.dataclass
class Econ:
    # Values follow the DER-VET Run 1 doc (NREL 2025 cost update, scaled to a 2027 start).
    capex_per_kwh: float = 217.0     # $/kWh energy component
    capex_per_kw: float = 335.0      # $/kW power component
    # Fixed O&M. NREL's 4 % of capex ($48/kW-yr) already includes augmentation ("will counteract
    # degradation", NREL/TP-6A40-93281 p.18), so it is only used when augmentation is NOT modelled
    # explicitly. With explicit augmentation (industry practice: O&M and augmentation are separate
    # lines) use PNNL's O&M, which excludes augmentation: 0.43 % of direct capital + power-equipment
    # refurbishment (30 % every 10 yr) = $4.59/kW-yr for 10 MW 4-h LFP (2021$; PNNL-33283 s.4.1.2.1).
    fixed_om_per_kw_yr: float = 4.59     # $/kW-yr, excl. augmentation (PNNL), used when augment=True
    om_all_in_per_kw_yr: float = 48.0    # $/kW-yr incl. augmentation (NREL), used when augment=False
    ra_per_kw_month: float = 5.0     # RA $/kW-month NET to Stanford, as demand response (PDR/DRAM or PG&E CBP/BIP);
                                     # haircut for DRP fees + baseline erosion. Range $4-6 (npv_report.py)
    ra_derate_4h: float = 1.0        # RA counts MW only if >= 4 h duration
    itc: float = 0.0                 # e.g. 0.30 with elective (direct) pay
    discount: float = 0.05           # nominal
    inflation: float = 0.025         # benefits and O&M escalate at this rate (constant in real terms)
    years: int = 15                  # = NREL Li-ion lifetime, so no replacement (PNNL LFP calendar life: 16 yr)
    degradation_per_yr: float = 0.0  # savings fade; 0 = none. Leave at 0 when augment=True
                                     # (augmentation holds capacity, so savings don't fade)
    voll_counts: bool = True         # include avoided unserved energy as a benefit (not in DER-VET Run 1)
    # ---- capacity fade + augmentation (PNNL-33283 method: hold usable MWh >= nameplate all life)
    # Fade is linear in energy throughput (PNNL s.4.1.4.2: available energy falls linearly with
    # cycles down to 60 % of rated). LFP loses 40 % of rated energy over 3,840 100%-DOD-equivalent
    # cycles at 80 % average DOD (PNNL Table 4.2, corrected column) -> 0.0104 % per full cycle,
    # i.e. ~3.5 %/yr at 330 cycles/yr. MWh lost per year = fade_per_efc x discharged MWh.
    # PNNL uses calendar life (16 yr LFP) as a limit, not a fade rate -> calendar fade 0 by default.
    augment: bool = True
    fade_per_efc: float = 0.40 / 3840
    fade_calendar_per_yr: float = 0.0
    aug_interval_yr: int = 5         # top up every N years (years N, 2N, ... before end of life)
    # Added modules are priced as the DC battery block only (PNNL prices augmentation at its DC SB
    # $/kWh): Li-ion battery cabinets (modules, racks, thermal mgmt, BMS) are $210 of NREL's $241/kWh
    # energy cost in the 2024 bottom-up model (NREL/TP-6A40-93281 Fig. 3 and p.4) -> 87 %.
    aug_dc_block_share: float = 210.0 / 241.0
    aug_cost_per_kwh: float = None   # $/kWh of added modules (2027 $); None = capex_per_kwh x aug_dc_block_share
    cost_path: str = "mid"           # real battery cost path for later purchases (top-ups, later
                                     # build-out tranches): NREL 2025 'low'/'mid'/'high', or 'flat'
    start_year: int = 2027           # first install year (model capex is a 2027 cost)
    aug_itc: bool = False            # False: ITC covers the initial install (incl. day-1 oversize)
                                     # but not later top-ups; True: top-ups get the ITC too


def om_rate(ec: Econ) -> float:
    """Fixed O&M $/kW-yr: excl. augmentation if augmentation is modelled, else NREL all-in."""
    return ec.fixed_om_per_kw_yr if ec.augment else ec.om_all_in_per_kw_yr


def aug_price(ec: Econ) -> float:
    return ec.capex_per_kwh * ec.aug_dc_block_share if ec.aug_cost_per_kwh is None else ec.aug_cost_per_kwh


def fade_rate(ec: Econ, cycles_per_yr: float) -> float:
    """MWh lost per year as a fraction of nameplate MWh (linear fade)."""
    return ec.fade_calendar_per_yr + ec.fade_per_efc * cycles_per_yr


def augmentation_plan(bat: Battery, ec: Econ, cycles_per_yr: float) -> dict:
    """Oversize-and-top-up plan that keeps usable energy >= nameplate for the whole life.

    Linear fade: the battery loses f x E MWh a year (f = fade_rate, E = nameplate MWh,
    cycles_per_yr = discharged MWh / E from the dispatch). Throughput is set by the dispatch,
    so the MWh lost does not depend on how much extra capacity is installed. At year 0 and at
    each top-up year k (N, 2N, ...) enough MWh is added to cover the fade until the next top-up
    (or end of life), so usable energy is back to exactly E just before each top-up:
        year 0 (oversize, part of capex): f E m0      year k (augmentation): f E m
    with m = years to the next top-up. The dispatch (run at nameplate) is achievable every year.
    """
    f = fade_rate(ec, cycles_per_yr)
    E = bat.energy_mwh
    N = max(int(ec.aug_interval_yr), 1)
    pts = list(range(0, ec.years, N))                 # 0, N, 2N, ... < years
    events = []
    for i, k in enumerate(pts):
        m_ = (pts[i + 1] if i + 1 < len(pts) else ec.years) - k
        events.append((k, f * E * m_))                # (year, MWh added)
    return dict(fade=f, oversize_mwh=events[0][1], topups=events[1:],
                topup_mwh_total=sum(e for _, e in events[1:]))


def npv(bat: Battery, annual_energy_savings: float, annual_avoided_unserved_mwh: float,
        site: Site, ec: Econ, annual_demand_savings: float = 0.0, annual_ra_value=None,
        cycles_per_yr: float = 365.0):
    if bat.power_mw == 0:
        return dict(capex=0, npv=0, annual_benefit=0)
    capex = bat.energy_mwh * 1000 * ec.capex_per_kwh + bat.power_mw * 1000 * ec.capex_per_kw
    pv_aug, oversize_cost, plan = 0.0, 0.0, None
    if ec.augment:
        plan = augmentation_plan(bat, ec, cycles_per_yr)
        oversize_cost = plan["oversize_mwh"] * 1000 * ec.capex_per_kwh   # built on day 1
        for k, mwh in plan["topups"]:   # paid at the end of year k, nominal $
            nominal = (mwh * 1000 * aug_price(ec) * cost_factor(ec.start_year + k, ec.cost_path, ec.start_year)
                       * (1 + ec.inflation) ** k)
            pv_aug += nominal / (1 + ec.discount) ** k
    capex += oversize_cost                  # day-1 oversize is part of the initial install
    capex_net = capex * (1 - ec.itc)
    if ec.aug_itc:
        pv_aug *= (1 - ec.itc)
    ra = (bat.power_mw * 1000 * ec.ra_per_kw_month * 12 * (ec.ra_derate_4h if bat.hours >= 4 else bat.hours / 4)
          if annual_ra_value is None else annual_ra_value)
    rel = annual_avoided_unserved_mwh * site.voll if ec.voll_counts else 0.0
    om = bat.power_mw * 1000 * om_rate(ec)
    yr = np.arange(1, ec.years + 1)
    fade = (1 - ec.degradation_per_yr) ** (yr - 1)
    esc = (1 + ec.inflation) ** (yr - 1)   # year-1 values in today's $, escalated
    cash = ((annual_energy_savings + annual_demand_savings + rel) * fade + ra - om) * esc
    pv = np.sum(cash / (1 + ec.discount) ** yr)
    out = dict(capex=capex, capex_net=capex_net, ra_value=ra, reliability_value=rel,
               om=om, annual_benefit=annual_energy_savings + annual_demand_savings + rel + ra - om,
               oversize_capex=oversize_cost, pv_augmentation=pv_aug,
               npv=pv - capex_net - pv_aug)
    if plan is not None:
        out.update(fade_per_yr=plan["fade"], oversize_mwh=plan["oversize_mwh"],
                   topup_mwh_total=plan["topup_mwh_total"], n_topups=len(plan["topups"]))
    return out


# ----------------------------------------------------------------------------
# Sizing LP: battery MW as a decision variable (duration fixed)
# ----------------------------------------------------------------------------
def pv_factor(ec: Econ) -> float:
    """PV of $1/yr in year-1 dollars, escalated at inflation, over the life (= what npv() applies)."""
    t = np.arange(1, ec.years + 1)
    return float(np.sum((1 + ec.inflation) ** (t - 1) / (1 + ec.discount) ** t))


def sizing_coefficients(hours: float, ec: Econ) -> dict:
    """Annualized costs of a battery of fixed duration, linear in MW and in MWh discharged,
    consistent with npv(): NPV = F x (annual savings) - capex_net - PV(augmentation) - F x O&M.
    Dividing by F (pv_factor) gives annual-equivalent $ that an LP can minimise with dispatch.

    Augmentation is linear because fade is linear in throughput (PNNL): MWh lost per year =
    fade_per_efc x MWh discharged + calendar x MWh rated; each MWh/yr of fade costs `phi` in
    PV (day-1 oversize + top-ups, see augmentation_plan)."""
    F = pv_factor(ec)
    phi = 0.0
    if ec.augment:
        N = max(int(ec.aug_interval_yr), 1)
        pts = list(range(0, ec.years, N))
        for j, k in enumerate(pts):
            m_ = (pts[j + 1] if j + 1 < len(pts) else ec.years) - k
            if k == 0:   # day-1 oversize: part of the install, full energy $/kWh, ITC applies
                price = ec.capex_per_kwh * 1000 * (1 - ec.itc)
            else:
                price = (aug_price(ec) * 1000 * cost_factor(ec.start_year + k, ec.cost_path, ec.start_year)
                         * ((1 + ec.inflation) / (1 + ec.discount)) ** k * ((1 - ec.itc) if ec.aug_itc else 1.0))
            phi += m_ * price
    capex_per_mw = (hours * ec.capex_per_kwh + ec.capex_per_kw) * 1000 * (1 - ec.itc)
    per_mw = capex_per_mw / F + om_rate(ec) * 1000 + (ec.fade_calendar_per_yr * hours * phi / F if ec.augment else 0.0)
    per_mwh_discharged = ec.fade_per_efc * phi / F if ec.augment else 0.0
    return dict(F=F, phi=phi, per_mw_yr=per_mw, per_mwh_discharged=per_mwh_discharged)


# scipy/HiGHS method for the sizing LPs ("highs" = auto, "highs-ipm" = interior point, "highs-ds" = dual simplex)
SIZING_LP_METHOD = "highs-ds"   # dual simplex: fastest on these LPs (73 s vs 130 s ipm, same optimum)


def _size_block(days, hours: float, site: Site, dt=0.25) -> dict:
    """One year of dispatch for the sizing LP, as matrices over this block's own variables
    [c, d, e, g, s (N each), M, K (per month)]; the shared battery size P is the extra column
    `pcol` of A_ub. Same physics, demand charge, RA (net discharge) and cyclic SoC as solve_year.
    Unserved load may only be shed above the import limit, so shedding can't cut the demand charge."""
    b1 = Battery("x", 1, hours)
    eta = np.sqrt(b1.rte); smin, smax = b1.soc_min, b1.soc_max
    n_d = np.array([len(x[2]) for x in days]); N = int(n_d.sum())
    L = np.concatenate([np.asarray(x[2], float) for x in days])
    lmp = np.concatenate([np.asarray(x[3], float) for x in days])
    hrs = np.concatenate([np.asarray(x[1].index.hour) for x in days])
    win = (hrs >= site.peak_start_hr) & (hrs < site.peak_end_hr)
    day_of = np.repeat(np.arange(len(days)), n_d)
    mkeys = sorted({(d.year, d.month) for d, *_ in days})
    mpos = {k: i for i, k in enumerate(mkeys)}
    mon_of = np.array([mpos[(d.year, d.month)] for d, *_ in days])[day_of]
    nM = len(mkeys)
    ic, id_, ie, ig, is_ = (np.arange(N) + k * N for k in range(5))
    iM = 5 * N + np.arange(nM); iK = iM + nM
    nv = 5 * N + 2 * nM
    t = np.arange(N)
    lim = site.import_limit_mw
    kfrac = 0.995 * min(1.0, (smax - smin) * hours * eta / (site.peak_end_hr - site.peak_start_hr))

    lo = np.zeros(nv); hi = np.full(nv, np.inf)
    hi[ic] = np.where(win & site.no_charge_in_window, 0.0, np.inf)
    hi[ig] = lim
    hi[is_] = np.maximum(L - lim, 0.0)
    hi[iM] = lim
    hi[iK] = [np.inf if (site.ra_commit and site.ra_rate(m_) > 0) else 0.0 for (_, m_) in mkeys]

    prev = np.r_[N - 1, t[:-1]]
    er = np.concatenate([t, t, t, t, N + t, N + t, N + t, N + t])
    ec_ = np.concatenate([ig, ic, id_, is_, ie, ie[prev], ic, id_])
    ev = np.concatenate([np.ones(N), -np.ones(N), np.ones(N), np.ones(N),
                         np.ones(N), -np.ones(N), np.full(N, -eta * dt), np.full(N, dt / eta)])
    Aeq = sparse.csr_matrix((ev, (er, ec_)), shape=(2 * N, nv))
    beq = np.r_[L, np.zeros(N)]

    R, C, V, PR, PV = [], [], [], [], []; k = 0
    def add(rows, cols, vals):
        R.append(np.asarray(rows)); C.append(np.asarray(cols)); V.append(np.asarray(vals, float))
    def padd(rows, vals):
        PR.append(np.asarray(rows)); PV.append(np.asarray(vals, float))
    for idx in (ic, id_):                                   # c, d <= P
        add(k + t, idx, np.ones(N)); padd(k + t, -np.ones(N)); k += N
    add(k + t, ie, np.ones(N)); padd(k + t, np.full(N, -smax * hours)); k += N   # e <= smax E
    add(k + t, ie, -np.ones(N)); padd(k + t, np.full(N, smin * hours)); k += N   # e >= smin E
    if site.max_cycles_per_day is not None:                 # sum_day d dt <= cycles E
        nd = len(days)
        add(k + day_of, id_, np.full(N, dt)); padd(k + np.arange(nd), np.full(nd, -site.max_cycles_per_day * hours)); k += nd
    add(k + t, ig, np.ones(N)); add(k + t, iM[mon_of], -np.ones(N)); k += N      # g <= M
    w = np.where(win)[0]; rr = k + np.arange(len(w))                             # K <= d - c
    add(rr, iK[mon_of[w]], np.ones(len(w))); add(rr, id_[w], -np.ones(len(w))); add(rr, ic[w], np.ones(len(w))); k += len(w)
    rr = k + np.arange(nM)                                                       # K <= kfrac P
    add(rr, iK, np.ones(nM)); padd(rr, np.full(nM, -kfrac)); k += nM
    Aub = sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(k, nv))
    pcol = np.zeros(k); pcol[np.concatenate(PR)] = np.concatenate(PV)

    obj = np.zeros(nv)
    obj[ig] = lmp * dt
    obj[is_] = site.voll * dt
    obj[iM] = site.demand_charge_per_kw_month * 1000
    obj[iK] = [-site.ra_rate(m_) * 1000 for (_, m_) in mkeys]
    g0 = np.minimum(L, lim); s0 = L - g0                   # no-battery reference cost
    M0 = np.array([g0[mon_of == j].max() for j in range(nM)])
    c0 = float(np.sum(lmp * g0) * dt + site.voll * s0.sum() * dt + site.demand_charge_per_kw_month * 1000 * M0.sum())
    return dict(Aeq=Aeq, beq=beq, Aub=Aub, pcol=pcol, lo=lo, hi=hi, obj=obj, nv=nv, N=N,
                id_=id_, iK=iK, is_=is_, c0=c0, dt=dt)


def size_lifetime(blocks, hours: float, site: Site, ec: Econ, p_max: float = 60.0) -> dict:
    """Battery size (MW, duration fixed) that maximises lifetime NPV when load changes over the
    life. `blocks` = list of (days, weight, aug_index): one representative year of dispatch per
    block, weight = that block's share of the PV factor F (weights sum to 1), aug_index = which
    augmentation purchase covers the fade during the block (0 = day-1 oversize, 1 = first top-up,
    ...). All blocks share one P. Objective (annual-equivalent $, = -NPV/F + const):
        sum_b weight_b x (energy + VOLL x unserved + demand charge - RA)_b
        + sum_b fade_per_efc x MWh discharged_b x years_b x price_b / F       (augmentation)
        + (capex_net / F + O&M + calendar-fade augmentation) x P
    For constant load this is the same as size_year."""
    F = pv_factor(ec)
    co = sizing_coefficients(hours, ec)
    N_ = max(int(ec.aug_interval_yr), 1)
    pts = list(range(0, ec.years, N_))
    yrs_in = [(pts[j + 1] if j + 1 < len(pts) else ec.years) - pts[j] for j in range(len(pts))]
    def price(j):   # $ per MWh of added capacity, PV at start
        if j == 0:
            return ec.capex_per_kwh * 1000 * (1 - ec.itc)
        k = pts[j]
        return (aug_price(ec) * 1000 * cost_factor(ec.start_year + k, ec.cost_path, ec.start_year)
                * ((1 + ec.inflation) / (1 + ec.discount)) ** k * ((1 - ec.itc) if ec.aug_itc else 1.0))
    bl = [(_size_block(days, hours, site), wgt, j) for days, wgt, j in blocks]
    offs = np.cumsum([0] + [b["nv"] for b, *_ in bl]); iP = int(offs[-1]); nv = iP + 1
    obj = np.zeros(nv); lo = np.zeros(nv); hi = np.zeros(nv)
    Aeqs, beqs, Aubs, c0 = [], [], [], 0.0
    for (b, wgt, j), o in zip(bl, offs[:-1]):
        sl = slice(o, o + b["nv"])
        obj[sl] = wgt * b["obj"]
        if ec.augment:   # wear: fade during this block, priced at the purchase that replaces it
            obj[o + b["id_"]] += ec.fade_per_efc * yrs_in[j] * price(j) / F * b["dt"]
        obj[o + b["id_"]] += wgt * site.degradation * b["dt"]
        lo[sl], hi[sl] = b["lo"], b["hi"]
        Aeqs.append(sparse.hstack([sparse.csr_matrix((b["Aeq"].shape[0], o)), b["Aeq"],
                                   sparse.csr_matrix((b["Aeq"].shape[0], nv - o - b["nv"]))]))
        beqs.append(b["beq"])
        Aubs.append(sparse.hstack([sparse.csr_matrix((b["Aub"].shape[0], o)), b["Aub"],
                                   sparse.csr_matrix((b["Aub"].shape[0], iP - o - b["nv"])),
                                   sparse.csr_matrix(b["pcol"].reshape(-1, 1))]))
        c0 += wgt * b["c0"]
    per_mw = co["per_mw_yr"]           # capex/F + O&M + calendar-fade augmentation, per MW
    obj[iP] = per_mw; hi[iP] = p_max
    Aeq = sparse.vstack(Aeqs).tocsr(); Aub = sparse.vstack(Aubs).tocsr()
    res = linprog(obj, A_ub=Aub, b_ub=np.zeros(Aub.shape[0]), A_eq=Aeq, b_eq=np.concatenate(beqs),
                  bounds=list(zip(lo, hi)), method=SIZING_LP_METHOD)
    if res.status != 0:
        raise RuntimeError(f"sizing LP failed: {res.message}")
    x = res.x; P = float(x[iP])
    disc = [float(x[o + b["id_"]].sum() * b["dt"]) for (b, *_), o in zip(bl, offs[:-1])]
    return dict(power_mw=P, hours=hours, energy_mwh=P * hours, npv_lp=F * (c0 - res.fun) / 1e6,
                cycles=[d_ / max(P * hours, 1e-9) for d_ in disc],
                unserved_mwh=[float(x[o + b["is_"]].sum() * b["dt"]) for (b, *_), o in zip(bl, offs[:-1])])


def size_year(days, hours: float, site: Site, ec: Econ, p_max: float = 60.0) -> dict:
    """Sizing LP for constant load: one dispatch year standing for every year of the life."""
    # constant load: every augmentation interval has the same throughput, so one block with
    # wear priced over all intervals (sizing_coefficients' phi) is exact and 3x smaller
    F = pv_factor(ec)
    co = sizing_coefficients(hours, ec)
    b = _size_block(days, hours, site)
    nv = b["nv"] + 1; iP = b["nv"]
    obj = np.r_[b["obj"], co["per_mw_yr"]]
    obj[b["id_"]] += (co["per_mwh_discharged"] + site.degradation) * b["dt"]
    lo = np.r_[b["lo"], 0.0]; hi = np.r_[b["hi"], p_max]
    Aub = sparse.hstack([b["Aub"], sparse.csr_matrix(b["pcol"].reshape(-1, 1))]).tocsr()
    Aeq = sparse.hstack([b["Aeq"], sparse.csr_matrix((b["Aeq"].shape[0], 1))]).tocsr()
    res = linprog(obj, A_ub=Aub, b_ub=np.zeros(Aub.shape[0]), A_eq=Aeq, b_eq=b["beq"],
                  bounds=list(zip(lo, hi)), method=SIZING_LP_METHOD)
    if res.status != 0:
        raise RuntimeError(f"sizing LP failed: {res.message}")
    x = res.x; P = float(x[iP])
    return dict(power_mw=P, hours=hours, energy_mwh=P * hours, npv_lp=F * (b["c0"] - res.fun) / 1e6,
                cycles=float(x[b["id_"]].sum() * b["dt"] / max(P * hours, 1e-9)),
                ra_mw_avg=float(x[b["iK"]].mean()), unserved_mwh=float(x[b["is_"]].sum() * b["dt"]),
                per_mw_yr=co["per_mw_yr"], wear_per_mwh=co["per_mwh_discharged"])


def npv_from_row(row, site: Site, ec: Econ) -> float:
    """NPV ($M) of one annual_summary row (cost-mode dispatch), RA valued at the site's prices."""
    b = battery_from_name(row["battery"])
    ra_val = (row["ra_mw_months_q3"] * site.ra_q3_per_kw_month + row["ra_mw_months_other"] * site.ra_other_per_kw_month) * 1000
    v = npv(b, row["energy_savings_k$"] * 1000, row["avoided_unserved_mwh"], site, ec,
            annual_demand_savings=row["demand_savings_k$"] * 1000, annual_ra_value=ra_val,
            cycles_per_yr=row["cycles"])
    return v["npv"] / 1e6


# ----------------------------------------------------------------------------
# Lifetime with load growth (one battery installed in start_year, no additions)
# ----------------------------------------------------------------------------
def growth_path(rate: float, ec: Econ, data_year: int = 2025, compound: bool = True) -> np.ndarray:
    """Load multiplier for each operating year start_year .. start_year+years-1, relative to the
    measured data year. compound: (1+r)^(y - data_year) (how EIA states average annual growth);
    else linear 1 + r (y - data_year)."""
    yrs = np.arange(ec.start_year, ec.start_year + ec.years) - data_year
    return (1 + rate) ** yrs if compound else 1 + rate * yrs


def lifetime_npv(rows: pd.DataFrame, bat: Battery, g_path, site: Site, ec: Econ, by_year=False) -> dict:
    """Full-model lifetime NPV ($M) of one battery when load follows g_path (one multiplier per
    operating year). rows: annual summary rows of this battery (cost-mode dispatch, savings vs No
    BESS) at several growth levels covering g_path; each year's results are interpolated linearly
    between levels. Augmentation follows the year-by-year throughput: the fade during each
    top-up interval is bought at the start of that interval (day-1 oversize for the first).
    by_year=True adds "by_year": nominal $ per operating year (escalated, undiscounted), for cash-flow
    charts. Capex is in a row for the year before start; a top-up is in the row of the year it is
    installed (paid at that year's start, as in the NPV)."""
    rows = rows.sort_values("growth")
    lv = rows.growth.values.astype(float)
    g = np.asarray(g_path, float)
    if g.min() < lv.min() - 1e-9 or g.max() > lv.max() + 1e-9:
        raise ValueError(f"growth path {g.min():.3f}-{g.max():.3f} outside dispatch levels {lv.min()}-{lv.max()}")
    f = lambda c: np.interp(g, lv, rows[c].values.astype(float))
    energy, demand = f("energy_savings_k$") * 1e3, f("demand_savings_k$") * 1e3
    ra = (f("ra_mw_months_q3") * site.ra_q3_per_kw_month + f("ra_mw_months_other") * site.ra_other_per_kw_month) * 1e3
    rel = f("avoided_unserved_mwh") * site.voll if ec.voll_counts else 0 * energy
    cyc = f("cycles")
    E, P = bat.energy_mwh, bat.power_mw
    t = np.arange(1, ec.years + 1)
    disc = (1 + ec.inflation) ** (t - 1) / (1 + ec.discount) ** t
    om = P * 1000 * om_rate(ec)
    pv = dict(energy=np.sum(energy * disc), demand=np.sum(demand * disc), ra=np.sum(ra * disc),
              reliability=np.sum(rel * disc), om=-om * disc.sum())
    capex = E * 1000 * ec.capex_per_kwh + P * 1000 * ec.capex_per_kw
    aug_pv, oversize = 0.0, 0.0
    aug_nom = np.zeros(ec.years)                          # nominal top-up spend, by operating year
    if ec.augment:
        fade = (ec.fade_per_efc * cyc + ec.fade_calendar_per_yr) * E          # MWh lost each year
        N = max(int(ec.aug_interval_yr), 1)
        pts = list(range(0, ec.years, N))
        for j, k in enumerate(pts):
            k1 = pts[j + 1] if j + 1 < len(pts) else ec.years
            mwh = fade[k:k1].sum()
            if k == 0:
                oversize = mwh * 1000 * ec.capex_per_kwh
            else:
                real = (mwh * 1000 * aug_price(ec) * cost_factor(ec.start_year + k, ec.cost_path, ec.start_year)
                        * ((1 - ec.itc) if ec.aug_itc else 1.0))
                aug_pv += real * ((1 + ec.inflation) / (1 + ec.discount)) ** k
                aug_nom[k] = real * (1 + ec.inflation) ** k       # paid at the start of operating year k+1
    capex_net = (capex + oversize) * (1 - ec.itc)
    pv.update(capex=-capex_net, augmentation=-aug_pv)
    out = dict(npv=sum(pv.values()) / 1e6, **{f"pv_{k}": v / 1e6 for k, v in pv.items()},
               g_start=float(g[0]), g_end=float(g[-1]), cycles_avg=float(cyc.mean()))
    if by_year:
        esc = (1 + ec.inflation) ** (t - 1)
        yrs = pd.DataFrame(dict(year=ec.start_year + t - 1, load_x=g, energy=energy * esc, demand=demand * esc,
                                ra=ra * esc, reliability=rel * esc, om=-om * esc, augmentation=-aug_nom,
                                capex=0.0))
        cap = pd.DataFrame([dict(year=ec.start_year - 1, load_x=np.nan, energy=0, demand=0, ra=0, reliability=0,
                                 om=0, augmentation=0, capex=-capex_net)])
        yrs = pd.concat([cap, yrs], ignore_index=True)
        yrs["net"] = yrs[["energy", "demand", "ra", "reliability", "om", "augmentation", "capex"]].sum(axis=1)
        out["by_year"] = yrs
    return out
