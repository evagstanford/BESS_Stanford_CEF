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

To test without real data: `python make_placeholder_data.py data/placeholder_load.csv data/placeholder_prices.csv`
(synthetic numbers, only shaped to match peak ≈ 52 MW and a Sept 6 2022 heat wave).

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
An optional `co2` column (kg/MWh) enables the emissions output.

## What the model does

Every day, for each battery, choose charge/discharge every 15 min:

| | |
|---|---|
| Power balance | grid + unserved = CEF + campus load + charge − discharge |
| Import limit | grid ≤ 54 MVA × power factor (default pf = 1.0 → 54 MW, as in the DER-VET doc; `--pf`) |
| Battery | 0 ≤ charge, discharge ≤ P; 5–95 % SoC; 85 % round-trip; start = end = 50 % SoC; ≤ 1 cycle/day; no degradation cost |
| Grid-relief rule | no charging 4–9 PM (switch: `Site.no_charge_in_window`) |
| Unserved energy | allowed but priced at VOLL $10,000/MWh, so it shows up as load shed instead of "infeasible" |

Objectives: `cost` (min LMP × import), `peak` (min max 4–9 PM draw, without shedding more load),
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
| `annual_summary.csv` | annual energy savings, max/mean 4–9 PM draw, unserved MWh, days with shed, cycles, avoided emissions per battery × growth |
| `daily_results.csv` | every day, every scenario |
| `dispatch_{heatwave,typical}_{cost,peak}_g*.png` | hourly dispatch charts |
| `tradeoff_heatwave.png/.csv` | cost vs 4–9 PM peak MW for each battery size |
| `stress_tests.csv` | one-chiller-out (proxy), export allowed vs not |
| `npv.png/.csv` | 15-yr NPV with 0 % and 30 % ITC, with capex / RA / reliability / O&M split out |

## Assumptions to replace (all in `bess_model.py`)

| Parameter | Default | Note |
|---|---|---|
| Capex | $217/kWh + $335/kW | NREL 2025 update scaled to a 2027 start (DER-VET doc); utility-scale, campus install may cost more |
| Fixed O&M | $48/kW-yr | NREL: 4 % of 4-h system capex; also covers degradation at ~1 cycle/day |
| Round-trip efficiency | 85 % | NREL 4-h Li-ion; sensitivity 80 % / 90 % |
| Cycling | ≤ 1 cycle/day, no degradation cost, no savings fade | matches DER-VET Run 1 |
| RA value | $10/kW-month, 4h+ gets full credit | not in the DER-VET doc (retail case); ask Jan Pepper / check CPUC RA market reports |
| VOLL | $10,000/MWh | drives NPV under high growth. Report NPV with reliability value separated out (`reliability_value` column) |
| ITC | 0 % and 30 % | tax-exempt entities use elective (direct) pay; confirm current storage-credit rules |
| Discount / inflation / horizon | 5 % nominal / 2.5 % / 15 yr | benefits and O&M escalate with inflation; 15 yr = NREL lifetime, no replacement |

## Limitations to state in the report

1. **Thermal plant is not modeled explicitly.** The measured CEF load already contains the chillers'
   real response to tank levels, so the battery is optimized on top of it (same as DER-VET).
   That means the model can't co-optimize chillers and tanks with the battery.
2. **One chiller out is a proxy:** one-third of the chiller share of 10 AM–3 PM CEF energy is moved into 4–9 PM.
   Ask CEF what actually happens (backup chillers? curtailment?) and adjust.
3. Perfect foresight of prices and load within each day; days are independent.
4. DST-change days (92/100 intervals) are handled; days with gaps > 1 h and known outage days are skipped.
5. **Load is net of on-site solar.** Campus PV is behind the meter and not in the data, so true demand is higher
   midday. Grid import is what the 54 MVA limit applies to, so that's fine for dispatch, but `--growth` also
   scales the hidden solar offset. If new load is added without new PV, scaling net load understates midday demand slightly.

## Why the packaged tools likely struggled

DER-VET, HOMER and DER-CAM all expect a retail tariff or a single price series aligned to an 8760
hourly load, and they don't easily take a hard 54 MVA import cap with load shedding allowed.
A wholesale (direct-access) customer with a 15-minute load that already includes thermal-storage
dispatch doesn't fit their defaults, so a small custom LP is the more transparent choice for a class project anyway.
