# BESS for CEF: dispatch model (replaces DER-CAM / HOMER / DER-VET)

A small linear program in Python (scipy/HiGHS, no license, no installer) that runs
your Stanford 15-minute load data through each battery size and produces the outputs
on your Approach slide.

## Quick start

```bash
pip install pandas numpy scipy matplotlib openpyxl
# 1. put Stanford's file in data/ (CSV or XLSX, as received; the SCADA tag row is handled)
# 2. put an LMP file in data/ (see "Prices" below)
python run_scenarios.py --load data/stanford_load.xlsx --prices data/lmp_2022.csv \
       --year 2022 --heatwave 2022-09-06 --typical auto --growth 1.0,1.1,1.2,1.3 --out results
```

Commands behind the committed results (load file = `"261111 Electric Load Data Request.xlsx"`, not in git):

| Folder | `--prices` | `--year` | `--heatwave` (stress day) | other |
|---|---|---|---|---|
| `results_2022/` | `data/lmp_2022_dlap.csv` | 2022 | 2022-09-06 | |
| `results_2023/` | `data/lmp_2023_dlap.csv` | 2023 | 2023-08-15 | |
| `results_2024/` | `data/lmp_2024_dlap.csv` | 2024 | 2024-09-30 | |
| `results_2025/` (base case) | `data/lmp_2025_dlap.csv` | 2025 | 2025-09-23 | |
| `results_2025_noRA/` | `data/lmp_2025_dlap.csv` | 2025 | 2025-09-23 | `--ra 0,0` (no RA commitment) |

NPV charts/tables can be rebuilt from existing results without re-running the LP: `python npv_report.py results_2025`.

To test without real data: `python make_placeholder_data.py data/placeholder_load.csv data/placeholder_prices.csv`
(synthetic numbers, only shaped to match peak ≈ 52 MW and a Sept 6 2022 heat wave).

## Stanford's market status: what we assume and why

These decisions shape every dollar figure in the model. They were made by the project team during the analysis
(Nov 2026); the "to confirm" column lists what still needs checking with Stanford Energy Operations.

| Topic | What the model assumes | Why | To confirm |
|---|---|---|---|
| How Stanford buys energy | **Direct Access (DA).** Stanford buys its electricity at wholesale from its own suppliers (including its off-site solar), not bundled from PG&E. Energy is therefore priced at the **CAISO day-ahead LMP at `DLAP_PGAE-APND`**. | Under DA the generation half of the bill follows wholesale prices, so the battery's energy value is wholesale price spreads (cheap midday, expensive evening), not PG&E retail time-of-use rates. Source: [SESI](https://sesi.stanford.edu/energy-systems/electric-distribution). | Actual DA contract terms. A fixed-price PPA would mute the LMP spreads the model credits. |
| Which price node | The PG&E default load aggregation point (DLAP), not Stanford's own pricing nodes. | Team decision: the DLAP is what a PG&E-area wholesale load is charged and is enough for a class project. | Stanford's actual settlement location. |
| How power is delivered | **PG&E Schedule B-20, transmission voltage**, as an unbundled DA customer. Stanford still pays PG&E delivery charges. | DA unbundles only generation. PG&E still owns the transmission feeding Stanford's substation, so delivery charges stay on the B-20 tariff. Source: [CPUC: Direct Access costs](https://www.cpuc.ca.gov/consumer-support/consumer-programs-and-services/electrical-energy-and-energy-efficiency/community-choice-aggregation-and-direct-access-/direct-access/learn-more-about-costs-and-rates). | |
| Retail tariff energy rates | **Not used.** No B-20 $/kWh generation or TOU energy rates. | Stanford doesn't buy bundled generation, so those rates don't apply. An earlier version used wholesale prices only, and DA confirmed that was the right basis. | |
| Demand charges | Only the **B-20 delivery max-demand charge, $17.19/kW-month**: the highest 15-min import at any time in the month, all year ($11.03 transmission + $0.03 reliability + $6.13 distribution). **Peak (4–9 PM) and part-peak delivery demand charges are $0.** | These are the delivery charges a DA transmission-voltage customer pays (rates supplied by the team from [PG&E B-20](https://www.pge.com/tariffs/assets/pdf/tariffbook/ELEC_SCHEDS_B-20.pdf), Sheets 61081/61082-E, eff. 2026-03-01). The charge is set by one 15-min interval per month, so it's optimized inside the LP, not added afterwards. Otherwise overnight charging would raise the peak. | Rates against the current tariff sheets. Whether any Stanford accounts take service at primary voltage, where higher distribution demand charges apply. |
| Charges the battery can't change | Non-bypassable charges (public purpose, wildfire fund, etc.) and DA cost-responsibility surcharges (DA-CRS / PCIA) are left out. | They're billed on energy or as fixed charges that the battery doesn't avoid, so they cancel in a with-vs-without comparison. | |
| Generation-side capacity costs | Any capacity or RA pass-throughs from the DA supplier are not part of the B-20 charge. They're represented only through the avoided-RA value below. | They're billed separately under the DA supplier contract. | How the DA contract passes RA costs to Stanford. |
| Exports | **$0, not allowed.** The battery can only offset campus load. | Stanford has no CAISO generator agreement (or scheduling coordinator) for the battery, and as a transmission-level customer it can't get retail net-metering credits. Selling power back is outside the scope. One stress test shows what exports would add. | |
| Resource adequacy (RA) | **Avoided RA procurement** at **$38/kW-month Jul–Sep and $14 other months** (~$20 average), credited only for the MW the battery holds through **every 4–9 PM interval of every day** of the month. The year-long LP chooses that MW for each month (up to 0.66× nameplate for 4-h batteries, 1.0× for 8 h) against the demand charge. | Under DA, Stanford's load-serving entity carries its own RA obligation, which is set by load in the evening window. A battery that reliably lowers that load reduces RA Stanford has to buy, with no third party taking a share. RA depends on evening load, so a 4-h battery can't hold full output for the 5-h window, and evening RA competes with midday peak shaving. That's why RA is tied to the dispatch, not paid on nameplate. | The RA price (the $38/$14 is an unsourced estimate; CPUC system RA averaged ~$14 in 2023 and ~$26 in 2024: [CPUC](https://docs.cpuc.ca.gov/PublishedDocs/Published/G000/M571/K242/571242473.PDF)). Whether Stanford, or its DA supplier, actually holds the RA obligation, and whether the battery would be counted in the load forecast that sets it. |
| RA alternatives considered | **Demand response** (enrol through a DR provider as a Proxy Demand Resource, or PG&E CBP/BIP) at ~$4–6/kW-month net; shown as the "$5 flat" sensitivity. **Selling RA as a generator**: rejected. | Demand response pays less: provider fees, a baseline that shrinks when load is optimized daily, and no double-counting with load already reduced for bill savings. Selling as a generator needs CAISO must-offer obligations, telemetry and availability penalties. Avoided own procurement is the better fit for a DA customer. | |
| Standby charges (Schedule SB) | Not modelled. | They apply only to load backed by on-site generation. The CEF uses electric heat recovery rather than cogeneration, so we assume none applies. | That no Stanford account is on Schedule SB. |
| Value of lost load | $15,000/MWh. | Team choice (raised from $10,000) for the cost of load that can't be served when import exceeds the 54 MVA limit under load growth. It drives results at ×1.2–1.3 growth, so it is shown as a separate benefit. | A Stanford-specific outage cost, if one exists. |

## Prices

Price basis: CAISO day-ahead hourly LMP at the PG&E default load aggregation point `DLAP_PGAE-APND`
(what a PG&E-area wholesale load is charged). Stanford's own nodes are not used.

Ready in `data/`: `lmp_2025_dlap.csv` (base case), `lmp_2024_dlap.csv`, `lmp_2026_dlap.csv` (Jan–Oct),
`lmp_2023_dlap.csv` (Sep–Dec only). OASIS keeps only about the last 3 years (currently from Sep 2023),
so 2022 (heat wave) and Jan–Aug 2023 must come from another source (e.g. GridStatus).

**2022 now loaded** (`lmp_2022_dlap.csv`, from GridStatus exports in `data/gridstatus/`).

**Data to-do (GridStatus account limit reached):**
- [ ] Month-end days missing from the earlier GridStatus exports: all 12 for 2022 (Jan 31 … Dec 31), plus Jan 31, Feb 28 and Mar 31 of 2023.
  The export treats the end date as exclusive, so set it to the 1st of the next month. These days are skipped in the runs, so 2022 annual savings read about 3% low and 2023 about 1% low.
- [x] Apr–Aug 2023. `data/lmp_2023_dlap.csv` now covers the full year (362/365 days): Jan–Aug from `data/gridstatus/2023-*.csv` and Sep–Dec from OASIS. Results are in `results_2023/` (stress day 2023-08-15).

To pull more: `python prep_caiso_lmp.py --urls --year 2025` prints the 12 monthly OASIS links (31-day cap per query);
`python prep_caiso_lmp.py downloads/*.zip --out data/lmp_2025_dlap.csv` converts them (GMT → Pacific time, total LMP only).
## Emissions (CO₂)

Marginal operating emissions rate (MOER) from the **SGIP GHG signal**, the CPUC's Self-Generation Incentive
Program signal produced by WattTime, region **CAISO PG&E** (`SGIP_CAISO_PGE`), MOER **version 2.0**. The raw files are
5-min, UTC, kg CO₂/kWh, one per month (`SGIP_CAISO_PGE_YYYY-MM_ALL_MOER_VERSIONS.csv`).

**The emissions data is not in git** (WattTime/SGIP data under the account's terms; `data/moer_*.csv` is gitignored).
To get it:

1. Create a free account for the SGIP GHG signal: [sgipsignal.com](https://sgipsignal.com)
   (API documentation: [sgipsignal.com/api-documentation](https://sgipsignal.com/api-documentation)). The signal is run
   by WattTime; see also [WattTime API docs](https://docs.watttime.org) for account registration and login.
2. Download the historical MOER for region **`SGIP_CAISO_PGE`**, monthly files
   `SGIP_CAISO_PGE_YYYY-MM_ALL_MOER_VERSIONS.csv`, for 2022-01 through the latest month (the team's copy covers
   2017-01 to 2026-10). Put them in one folder, e.g. `~/Downloads/SGIP_CAISO_PGE/`.
3. Convert each year (writes `data/moer_<year>_pge.csv`):
   ```bash
   for y in 2022 2023 2024 2025 2026; do
     python prep_sgip_moer.py ~/Downloads/SGIP_CAISO_PGE --year $y --out data/moer_${y}_pge.csv
   done
   ```
   Each run prints the interval count and missing values; 2022–2025 should show 0 missing.
4. Run `run_scenarios.py` as usual; it uses `data/moer_<year>_pge.csv` if present. Without these files the model still
   runs, and the emissions outputs are left blank.

`python prep_sgip_moer.py ~/Downloads/SGIP_CAISO_PGE --year 2025 --out data/moer_2025_pge.csv` converts them to
15-min means in Pacific local time, in kg/MWh. `run_scenarios.py` picks up `data/moer_<year>_pge.csv` automatically
(`--co2 <file>` or `--co2 none` to override). Coverage is complete for 2022–2025 and Jan–Oct 2026. Rates range from
0 kg/MWh (curtailed solar on the margin) to 664 kg/MWh (gas peakers); the 2022–2025 annual means are 366–403 kg/MWh.

Why marginal, not average: a battery changes *when* Stanford draws power, so the emissions effect is the difference
between the marginal unit's emissions when it charges and when it discharges, net of the 15 % round-trip loss. Average
grid intensity can give the wrong sign. The SGIP signal is also the measure California uses to judge whether storage
reduces GHG.

How it's counted: emissions = grid import × MOER for each 15 min. For avoided CO₂ vs No BESS, unserved load is counted
at the marginal rate as if it were served, so shedding load never looks like a reduction. `annual_summary.csv`
also gives the average MOER when the battery charges and when it discharges (`moer_charging`, `moer_discharging`).
The dispatch does not optimize for emissions (no carbon price); emissions are a result, reported for both the
cost-minimizing and the peak-minimizing dispatch.

## What the model does

For each battery, choose charge/discharge every 15 min over the **whole year in one LP** (`solve_year`).
**State of charge carries over continuously** from interval to interval and day to day; there is no daily reset or
required daily charge level. The year is cyclic (SoC after Dec 31 = SoC before Jan 1), so the battery can't use energy it
never bought. Days skipped for outages or data gaps are treated as idle. Each day is then re-solved with its midnight
SoC (and month's demand cap and RA commitment) fixed from the year-long solution, which gives the daily results and
the single-day charts.

Why carry over: a daily reset (we used start = end = 50 %) is not physical and distorts the economics. It forces
recharging every night, limits multi-day heat-wave support, and moved results a lot. In 2025 test months, a 20 % vs
80 % reset changed monthly savings by up to ~$180k. Carry-over removes that arbitrary choice.

| | |
|---|---|
| Power balance | grid + unserved = CEF + campus load + charge − discharge |
| Import limit | grid ≤ 54 MVA × power factor (default pf = 1.0 → 54 MW, as in the DER-VET doc; `--pf`) |
| Battery | 0 ≤ charge, discharge ≤ P; 5–95 % SoC, carried over continuously (cyclic over the year); 85 % round-trip; ≤ 1 cycle/day; no degradation cost |
| Grid-relief rule | no charging 4–9 PM (switch: `Site.no_charge_in_window`) |
| Unserved energy | allowed but priced at VOLL $15,000/MWh, so it shows up as load shed instead of "infeasible" |

**B-20 delivery demand charge (Direct Access, transmission voltage):** $17.19/kW-month on the maximum
15-min import in each month, summer and winter ($11.03 transmission + $0.03 reliability services + $6.13 distribution;
peak and part-peak delivery demand charges are $0; PG&E Sheets 61081/61082-E, eff. 2026-03-01). In annual cost runs,
the year-long LP has, for each month, an import cap M (demand charge) and an RA commitment K
(discharge ≥ K in every 4–9 PM interval of every day), and minimizes energy cost + Σ months ($17.19/kW × M − RA price × K).
Shedding load is never used to lower M or meet K. In Jul–Sep, RA can be worth charging harder midday for, which can
raise the monthly peak (negative demand-charge savings).

Objectives: `cost` (min LMP × import + demand charge − RA), `peak` (annual runs: min the sum of daily max 4–9 PM draws without
shedding more load, then cost; single days: min that day's max 4–9 PM draw),
`eps` (cap 4–9 PM draw at X, min cost → the cost-vs-peak tradeoff curve on your Model slide).

**Load growth** (`--growth`) scales the measured load to represent StanfordNext / new compute.

## Notes on the Stanford data (from Energy Ops, Nov 2026)

**Power factor** is 0.97 ± 0.02 for both CEF and campus, so the 54 MVA limit is 51.3 / 52.4 / 53.5 MW
at pf 0.95 / 0.97 / 0.99. This matters because the measured peak is close to the limit:

| pf | limit (MW) | 15-min intervals over limit, 2022–2026, no growth |
|---|---|---|
| 0.95 | 51.3 | 16 (2022-04-07, 2022-06-10) |
| 0.97 | 52.4 | 4 (2022-04-07) |
| 0.99 | 53.5 | 0 |

The 53.1 MW peak on 2022-04-07 was actually served, so on that day the real pf was probably near 0.99,
or the 54 MVA limit is not a hard cutoff. The default now follows the DER-VET doc (pf ≈ 1, 54 MW);
run `--pf 0.97` and `--pf 0.95` as sensitivity checks. At pf 0.97 with no load growth, 2022-04-07 is over the limit for 1 h (0.33 MWh unserved with no battery; the 10 MW battery covers it).

**Outage days are excluded** (`KNOWN_OUTAGES` in `bess_model.py`) from annual runs and typical-day
selection, because the measured load on those days reflects the outage, not demand:

| Date | Event |
|---|---|
| 2022-06-21 to 06-23 | Wildfire damaged the PG&E Jefferson feed; limited power on the Cooley Landing backup feed |
| 2023-03-21 | Full outage, ~3.5 h, weather event |
| 2026-02-17 | Full outage, ~2 h, lightning strike |

These outages could support a resilience case for the battery (riding through a 2–3.5 h feed loss for critical load).
The model does not value that yet.

**Other confirmed events (kept in the data):**
- 2022-04-07, 53.1 MW: a hot (~88 °F) spring day. Building HVAC and the CEF were not scheduled for that much cooling,
  so chillers ran midday instead of pre-cooling overnight. This is the highest-load day in the data, and it is not
  a heat-wave day, so it is worth running as a second stress day (`--heatwave 2022-04-07`).
- 2025-10-06, CEF 22.5 MW: high but normal, possibly full-load plant testing. The CEF can draw over 25 MW.

## Outputs (in `--out`)

| File | Slide it answers |
|---|---|
| `annual_summary.csv` | per battery × growth: energy, demand-charge and total savings (total = energy + demand charge + unserved at VOLL), monthly peak demand, RA MW committed, unserved MWh, days with shed, cycles. **Peak reduction: use the `peakobj_*` columns** (annual runs with the battery dispatched to minimize the 4–9 PM peak). The `costrun_*` columns are the 4–9 PM draw in the cost-minimizing runs, which don't target the peak |
| `peak_reduction.png` | highest and average-day 4–9 PM grid draw per battery, from the peak-objective runs |
| `emissions.png` | avoided CO₂ (t/yr, marginal) vs No BESS per battery × growth, for the cost- and the peak-minimizing dispatch. Columns in `annual_summary.csv`: `emissions_kt`, `emissions_served_kt`, `avoided_emissions_t`, `peakobj_avoided_emissions_t`, `moer_charging`, `moer_discharging` |
| `daily_results.csv` | every day, every scenario |
| `dispatch_{heatwave,typical}_{cost,peak}_g*.png` | hourly dispatch charts |
| `tradeoff_heatwave.png/.csv` | cost vs 4–9 PM peak MW for each battery size |
| `stress_tests.csv` | one-chiller-out (proxy), battery full at start of the heat-wave day, export allowed vs not (export is not allowed in the base case). `total_cost_k` includes unserved load at VOLL |
| `npv.png/.csv` | 15-yr NPV stacked by benefit stream (energy, B-20 demand charge, avoided RA, avoided unserved load, O&M, capex), 0 % and 30 % ITC |
| `npv_ra_sensitivity.csv` | NPV at load ×1.0 for RA = $0 / $5 / $14 / $38–14 seasonal / $25. All columns use the dispatch tuned for $38/$14; for a true no-RA case use `results_2025_noRA/` |

Dispatch charts use a tie-break (`smooth_dispatch`): among schedules with the same cost (within $1), peak and
unserved load, the one with the smoothest battery profile is drawn. Prices are hourly, so without it the solver may
put an hour's discharge into a single 15-min interval (a visual spike). It changes no result.

Dispatch and tradeoff charts label any case whose energy cost is lower only because load is shed, and show its total with
unserved load at VOLL.

## Inputs, values and sources

Every number the model uses, where it lives, and where it came from. "Team doc" = the group's DER-VET Run 1
parameter document (internal). "User" = a value chosen or supplied by the project team in this work.

### Data inputs

| Input | Value / coverage | Where | Source |
|---|---|---|---|
| Campus + CEF load | 15-min average kW (labelled kWh), 2022–2026; CEF and campus columns summed | `261111 Electric Load Data Request.xlsx` (gitignored) | Stanford Energy Operations data request (internal, not for redistribution) |
| Marginal CO₂ emissions | SGIP GHG signal MOER v2.0, CAISO PG&E region, 5-min → 15-min, kg/MWh, 2022 – Oct 2026 | `data/moer_20{22..26}_pge.csv` (from `prep_sgip_moer.py`) | [CPUC SGIP GHG signal decision](https://docs.cpuc.ca.gov/PublishedDocs/Published/G000/M310/K260/310260347.PDF); data produced by WattTime, downloaded via a free SGIP signal account |
| Wholesale energy price | CAISO day-ahead hourly LMP, `DLAP_PGAE-APND`, total LMP, GMT → Pacific | `data/lmp_20{22..26}_dlap.csv` | Sep 2023 – 2026: [CAISO OASIS](https://oasis.caiso.com) (`prep_caiso_lmp.py --urls`); 2022 – Aug 2023: [GridStatus](https://www.gridstatus.io) exports in `data/gridstatus/` |
| Known outage days (excluded) | 2022-06-21 to 23, 2023-03-21, 2026-02-17 | `KNOWN_OUTAGES` | Stanford Energy Operations |
| Power factor | 0.97 ± 0.02 measured; model default 1.0 | `Site.power_factor`, `--pf` | Energy Operations (measured); team doc (default) |
| Stress (heat-wave) days | 2022-09-06, 2023-08-15, 2024-09-30, 2025-09-23 | `--heatwave` | User |
| Typical day | summer weekday with median peak | `--typical auto` | Model rule |
| Load growth | ×1.0, 1.1, 1.2, 1.3 on measured load | `--growth` | User (StanfordNext / new compute) |
| Battery sizes | 10 MW × 4 h, 20 MW × 4 h, 20 MW × 8 h, 50 MW × 4 h | `DEFAULT_BATTERIES` | User |

### Site and tariff

| Parameter | Value | Where | Source |
|---|---|---|---|
| Customer setup | Direct Access for energy (priced at DLAP LMP); PG&E Schedule B-20 Transmission for delivery | | User; [SESI electric distribution](https://sesi.stanford.edu/energy-systems/electric-distribution), [CPUC Direct Access costs](https://www.cpuc.ca.gov/consumer-support/consumer-programs-and-services/electrical-energy-and-energy-efficiency/community-choice-aggregation-and-direct-access-/direct-access/learn-more-about-costs-and-rates) |
| Import limit | 54 MVA × pf → 54 MW | `Site.import_limit_mva` | Team doc |
| B-20 max-demand charge | $17.19/kW-month on the highest 15-min import each month, all months ($11.03 transmission + $0.03 reliability services + $6.13 distribution) | `Site.demand_charge_per_kw_month` | User, from [PG&E Schedule B-20](https://www.pge.com/tariffs/assets/pdf/tariffbook/ELEC_SCHEDS_B-20.pdf), Sheets 61081/61082-E, eff. 2026-03-01 (not independently checked) |
| B-20 peak / part-peak delivery demand | $0/kW (Direct Access, transmission voltage) | not modelled (zero) | User, same tariff |
| Non-bypassable charges, DA-CRS/PCIA | not changed by the battery | not modelled | |
| Exports | $0, not allowed (`allow_export = False`); only one stress test allows it | `Site.allow_export` | User: no CAISO generator agreement |
| Peak window | 4–9 PM, no charging inside it | `Site.peak_start_hr`, `no_charge_in_window` | Team doc / grid-relief rule |
| Value of lost load (VOLL) | $15,000/MWh | `Site.voll` | User assumption (raised from $10,000 on 2026-11-28); no external source |
| Avoided RA price (dispatch + NPV base) | $38/kW-month Jul–Sep, $14/kW-month other months (~$20 average) | `Site.ra_q3_per_kw_month`, `ra_other_per_kw_month`, `--ra` | User-supplied estimate (unsourced). Context: CPUC reports system RA ~$14.37 (2023) → ~$26.26 (2024)/kW-month, [CPUC decision R.23-10-011, June 2025](https://docs.cpuc.ca.gov/PublishedDocs/Published/G000/M571/K242/571242473.PDF); weighted average $7.67/kW-month cited in [NRG comments to FERC, 2025](https://www.nrg.com/assets/documents/energy-policy/ad25-7-comments-of-travis-kavulla-nrg-ferc-technical-conference-resource-adequacy-051625.pdf) |
| RA sensitivities | $0, $5 flat (demand-response net), $14 flat, $25 flat | `npv_report.RA_SCHEMES` | User |
| RA credited MW | MW held through every 4–9 PM interval of every day in the month, chosen by the year-long LP; at most usable energy × √RTE / 5 h (0.66 × nameplate for 4 h, 1.0 × for 8 h) | `ra_commit_mw`, `solve_year` | Model rule (RA obligation set by 4–9 PM load) |

### Battery

| Parameter | Value | Where | Source |
|---|---|---|---|
| Round-trip efficiency | 85 % (AC-AC) | `Battery.rte` | Team doc, from NREL ([Cole, Ramasamy & Turan 2025, NREL/TP-6A40-93281](https://docs.nrel.gov/docs/fy25osti/93281.pdf)) |
| State of charge | 5–95 %; carried over continuously, cyclic over the year (no daily reset) | `Battery.soc_min/max`, `solve_year` | Team doc (limits); team decision 2026-11-28 (carry-over) |
| Cycling | ≤ 1 cycle/day, no degradation cost, no savings fade | `Site.max_cycles_per_day`, `degradation` | Team doc (DER-VET Run 1) |
| Capex | $217/kWh + $335/kW (≈ $1,200/kW or ≈ $300/kWh for 4 h) | `Econ.capex_per_kwh`, `capex_per_kw` | Team doc: NREL 2025 update ([NREL/TP-6A40-93281](https://docs.nrel.gov/docs/fy25osti/93281.pdf)) scaled to a 2027 start. Not checked against the report; utility-scale, so a campus install may cost more. See also [NREL ATB 2025, utility-scale battery storage](https://atb.nlr.gov/electricity/2025/utility-scale_battery_storage) |
| Fixed O&M | $48/kW-yr | `Econ.fixed_om_per_kw_yr` | Team doc: NREL, ~4 % of 4-h system $/kW capex; covers degradation at ~1 cycle/day |
| Lifetime | 15 yr, no replacement | `Econ.years` | Team doc: NREL Li-ion lifetime |

### Finance

| Parameter | Value | Where | Source |
|---|---|---|---|
| Discount rate | 5 % nominal | `Econ.discount` | Team doc |
| Inflation | 2.5 %/yr on all benefits and O&M | `Econ.inflation` | Team doc |
| ITC | 0 % and 30 % | `npv_report` | IRA §48E clean electricity ITC (storage eligible); tax-exempt entities can claim it via elective (direct) pay: [IRS elective pay FAQ](https://www.irs.gov/credits-deductions/elective-pay-and-transferability-frequently-asked-questions-elective-pay), [Treasury ITC elective pay explainer](https://home.treasury.gov/system/files/8861/ITC%20Elective%20Pay%20Explainer%20vF%201224_0.pdf), [DOE fact sheet for schools and universities](https://app.energy.gov/op-elective-pay-tool/files/fact-sheets/How%20to%20Access%20Clean%20Energy%20Tax%20Credits%20Using%20Elective%20Pay%20-%20Schools%20and%20Universities.pdf). Check current eligibility dates, phase-outs and domestic-content rules after the 2025 tax law changes |
| Benefits counted | energy savings (LMP) + B-20 demand savings + avoided RA + avoided unserved load × VOLL − fixed O&M | `bess_model.npv` | |

## Limitations to state in the report

1. **Thermal plant is not modeled explicitly.** The measured CEF load already contains the chillers'
   real response to tank levels, so the battery is optimized on top of it (same as DER-VET).
   That means the model can't co-optimize chillers and tanks with the battery.
2. **One chiller out is a proxy:** one-third of the chiller share of 10 AM–3 PM CEF energy is moved into 4–9 PM.
   Ask CEF what actually happens (backup chillers? curtailment?) and adjust.
3. Perfect foresight of prices and load over the whole year (the LP sees every day in advance). Real operation would
   need forecasts, so the savings are an upper bound. SoC is carried over continuously, so multi-day heat waves are
   handled; single-day charts show the day with the midnight SoC the year-long run left it at. The stress test
   "full at start, end free" shows a pre-charged battery for comparison.
4. DST-change days (92/100 intervals) are handled; days with gaps > 1 h and known outage days are skipped.
5. **Load is net of on-site solar.** Campus PV is behind the meter and not in the data, so true demand is higher
   midday. Grid import is what the 54 MVA limit applies to, so that's fine for dispatch, but `--growth` also
   scales the hidden solar offset. If new load is added without new PV, scaling net load understates midday demand slightly.
6. **RA is simplified.** Credit = MW held 4–9 PM every day of the month at a flat monthly price. Under the CPUC
   slice-of-day rules, extra midday charging also adds to the RA obligation in those hours (not modelled), so RA value
   is somewhat overstated. RA prices are an unsourced estimate; ideally use the DA supplier's actual RA cost.
7. **2022 and 2023 miss some days** (month-end days without price data, 2023-04-24/25 load gaps), which slightly
   understates annual energy savings and can miss a monthly peak.
8. **Battery costs are utility-scale** (NREL) and were taken from the team doc without checking against the report;
   a campus installation is likely to cost more.

## Why the packaged tools likely struggled

DER-VET, HOMER and DER-CAM all expect a retail tariff or a single price series aligned to an 8760
hourly load, and they don't easily take a hard 54 MVA import cap with load shedding allowed.
A wholesale (direct-access) customer with a 15-minute load that already includes thermal-storage
dispatch doesn't fit their defaults, so a small custom LP is the more transparent choice for a class project anyway.
