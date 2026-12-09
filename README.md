# Battery Energy Storage Solutions for Stanford’s Heatwave Preparedness

A small linear program in Python (scipy/HiGHS, no license, no installer) that runs
Stanford's 15-minute load data through each battery size and produces the dispatch,
peak, cost, NPV, reliability and emissions results described below.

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
NPVs include capacity fade and augmentation (PNNL method; see *Battery* under *Inputs, values and sources*). The
`results_20*/npv*.csv` files were rebuilt with this method on 2026-11-30, so they match the sizing runs below
(e.g. `results_2025/npv.csv` equals `results_sweep_2025/sweep_npv.csv` for the same sizes).

**Battery size sweep** (annual min-cost dispatch for every MW × duration, then NPV; no charts or stress tests):

```bash
python size_sweep.py --load "../261111 Electric Load Data Request.xlsx" --prices data/lmp_2025_dlap.csv \
       --year 2025 --mw 5,10,15,20,25,30,40,50 --hours 2,4,8 --growth 1.0,1.1,1.2,1.3 --out results_sweep_2025
```

Each size is one year-long LP (~10–30 s). Finished runs are cached in `sweep_annual.csv`, so adding sizes later
only solves the new ones.

**Best size per duration** (sizing LP + full-model check of nearby purchasable sizes; see *Finding the best size*):

```bash
python optimize_size.py --load "../261111 Electric Load Data Request.xlsx" --prices data/lmp_2025_dlap.csv \
       --year 2025 --hours 2,4,8 --growth 1.0,1.1,1.2,1.3 --step 1 --out results_optsize_2025
```

**Best battery over its lifetime with EIA load growth** (one install in 2027, 2027–2041, plus tornado diagram):

```bash
python lifetime.py --load "../261111 Electric Load Data Request.xlsx" --prices data/lmp_2025_dlap.csv \
       --year 2025 --out results_lifetime_2025
```

**Phased build-out from 2027** (initial battery + up to 2 later additions, load ramping ×1.0 → ×1.3 by 2041):

```bash
python buildout.py --load "../261111 Electric Load Data Request.xlsx" --prices data/lmp_2025_dlap.csv \
       --year 2025 --hours 4,8 --out results_buildout_2025
```

It reuses the sweep's dispatch cache (`--cache results_sweep_2025/sweep_annual.csv`) and adds any missing size × growth
runs. See *Phased build-out* below.

The sizing charts (`sweep_npv.png`, `lifetime_npv.png`, `tornado.png`, `buildout_timeline.png`, `buildout_fleet.png`) are drawn
by `charts.py`. `python charts.py` redraws all five from the saved CSVs in a few seconds, without re-running any LP.

To test without real data: `python make_placeholder_data.py data/placeholder_load.csv data/placeholder_prices.csv`
(synthetic numbers, only shaped to match peak ≈ 52 MW and a Sept 6 2022 heat wave).

## Conclusions

**Base case:** the average of the 2023, 2024 and 2025 weather years. Each year uses its own 15-min load shape and its
own DLAP prices, scaled by the same growth path from the 2025 data year (`weather_avg.py`, `bill_co2.py`). 2022 combines
the September heat wave with gas-crisis prices at about 2× 2025, so it is a separate **heat-wave stress case**: 2022
load with 2023–25 prices (`heatwave_stress.py`). All NPVs: 15 yr, 5 % nominal discount, base RA ($38/kW-mo Jul–Sep,
$14 other months), load +1.25 %/yr (EIA midpoint), no ITC, unless stated.

### How the analysis fits together

All stages use the same year-long dispatch LP, tariff, RA rule, VOLL and 54 MW limit, and the same NPV method.

| Stage | Folders | Question | Method |
|---|---|---|---|
| 1. Screening and operations | `results_2022` … `results_2025`, `results_2025_noRA` | What does a battery do on Stanford's load, and how does its value vary by year and with RA? | Four batteries (10×4, 20×4 MW × h presets and the finalists 15×8, 34×4) at fixed load ×1.0–1.3, each price/load year 2022–2025 on its own. Dispatch charts, peak reduction, stress tests, CO₂, NPV |
| 2. Sizing and lifetime | `results_sweep_2025`, `results_optsize_2025`, `results_lifetime_2025`, `results_finalists_2025`, `results_buildout_2025` | How big, how does it age as load grows, should it be phased? | Size grid and sizing LP; one 2027 install over 2027–2041 with EIA load growth, averaged over 2023–25 weather (`weather_avg.py`); tornado; build-out search (2025 weather) |
| 3. Bill, stress and reliability | `results_bill_2025`, `results_bill_2025_noRA` | What happens to the bill, in a heat-wave year, to reliability, and without RA? | Yearly bill with and without each finalist; 2022 heat-wave stress case; LOLE/LOLH/EUE with a 5.4 % battery forced-outage rate; no-RA re-dispatch |

Charts labelled "2025 weather" (`monthly_peak.png`, the Stage 1 folders, `sweep_npv.png`, the build-out) show one year;
the lifetime, tornado, savings-by-year and timeline charts use the 2023–25 average.

### Findings

**1. The two finalists are close; 4 h leads on NPV and 8 h on robustness.** Lifetime NPV, base case:

| Battery | 2023 | 2024 | 2025 | **Base (avg)** | Heat-wave stress | No RA credit |
|---|---|---|---|---|---|---|
| 15 MW × 8 h | $21.5M | $23.1M | $18.8M | **$21.1M** | $39.0M | −$8.9M |
| 34 MW × 4 h | $24.1M | $24.8M | $18.4M | **$22.4M** | $39.7M | −$18.9M |

- The NPV curves are flat at the top. The best 8 h size is 17–18 MW ($21.2M) and 15 MW is within $0.1M; the best 4 h
  size is 37–40 MW ($20.4–29.4M across the growth rates), $1.7M / $1.2M / $0.5M above the best 8 h size at
  0.9 / 1.25 / 1.6 %/yr growth.
  2-hour batteries are well behind (31–34 MW, $10–20M).
- 34 × 4 h leads in 2023 and 2024; 15 × 8 h leads only in 2025. The gap is small next to the uncertainty in RA price
  (the tornado's RA bar alone spans $26M).
- **Recommendation: about 15–18 MW × 8 h**, accepting about $1.3M less base-case NPV for:
  - **half the downside if RA isn't credited:** −$8.9M against −$18.9M;
  - **$11M less capex:** $34.5M against $45.7M;
  - **demand-charge savings:** about $600–700k/yr, while 34 × 4 h saves little or nothing, because holding RA through
    every 4–9 PM window leaves it no energy to shave the monthly peak (`results_finalists_2025/monthly_peak.png`).
- If the team weights expected NPV over downside, 34–40 MW × 4 h is the alternative. It is also more reliable in the
  most extreme case tested (heat-wave weather at 1.6 %/yr: LOLE 1.3 against 4.8 days/yr in 2041).

**2. What 15 MW × 8 h is worth** (`savings_by_year.png`, `timeline_15x8.png`). Capex $34.5M in 2027; savings $4.6M/yr
in 2027 rising to $8.6M/yr in 2041; top-ups of about $3.0M in 2032 and 2037; pays back in 2034; lifetime NPV $21.1M,
or $31.5M with the 30 % ITC. Over 15 years it cuts the bill by $27.8M and avoids $6.2M of load shedding at VOLL
(`results_bill_2025/stress_summary.csv`).

**3. Avoided RA is most of the value, and the size depends on it.**
- In 2027, avoided RA is $3.6M of the $4.6M saved; demand charges add $0.6M and energy arbitrage $0.5M.
- Without RA credit (re-dispatched, `results_bill_2025_noRA/ra_compare.csv`) both finalists lose money; the best
  no-RA size is **5 MW × 4 h, +$7.2M** (+$14.3M in the heat-wave case).
- On CPUC system-average RA prices the 15 × 8 h NPV is $8.1M ($14 flat, 2023) to $34.2M ($26 flat, 2024).
- The battery case is therefore mainly a case about whether Stanford's avoided RA procurement is real (see
  *RA and Slice-of-Day* below).

**4. Weather matters; prices from 2022 would overstate the case.** A single weather year moves the 15 × 8 h NPV from
$18.8M (2025) to $23.1M (2024). Heat-wave weather (2022 load at 2023–25 prices) raises it to $39.0M, mostly from
avoided shedding. Stage 1's full 2022 year (heat wave plus gas-crisis prices) gives far higher values and is not used
for the recommendation.

**5. Load growth makes the battery a reliability asset, but it doesn't reach the planning standard alone.**
`lole.py`, 54 MW import limit, base case, 2041 at 1.25 %/yr, battery forced-outage rate 5.4 % (CPUC SERVM; 2.1–10.8 %
range):

| | No battery | 15 MW × 8 h or 34 MW × 4 h |
|---|---|---|
| LOLE (days/yr with any shed) | 10.7 | 0.58 (0.22–1.15) |
| EUE (MWh/yr) | 79 | 4.3 |
| First year above 0.1 day/yr | 2032 | 2036 |

- With the battery, the remaining LOLE comes from days when the battery is unavailable (LOLE = f × no-battery days),
  so both finalists score the same in the base case. In heat-wave weather: 16 days/yr without, 0.86 with.
- Neither battery keeps the campus at the 1-day-in-10-years standard past the mid-2030s at 1.25 %/yr. Reliability
  beyond that needs a larger or second battery (see 6) or more import capacity.

**6. Build in phases** (`results_buildout_2025`, 2025 weather).
- The build-out search prefers starting smaller and adding later. The best 8 h plan is 15 MW in 2027 plus 25 MW in
  2041: $6.7M/yr equivalent annual value, against $2.7M/yr for 15 MW built once. Compare plans on EAV, not NPV,
  because the horizons differ (2055 against 2041).
- The 2041 "addition" is really a larger replacement: the 2027 battery retires after 2041. Additions in the 2030s
  barely matter.
- About $70M of the plan's $101.7M NPV is avoided shedding at VOLL from 2041 to 2055 at ×1.3 load, so the second
  battery's value depends on that load path and on VOLL.
- **Recommendation:** install ~15–18 MW × 8 h, reserve site space and interconnection for expansion, and decide the
  second tranche once StanfordNext and compute load are known.

**7. Peak and stress days** (Stage 1, 2025 weather, ×1.0).
- With peak-targeted dispatch, the highest 4–9 PM draw falls from 45.9 MW to 30.9 MW with 15 MW × 8 h and 19.5 MW
  with 34 MW × 4 h.
- On the 2022-09-06 heat-wave day, 15 × 8 h lowers the 4–9 PM peak from 49.6 to 34.7 MW at actual load, and at ×1.3
  load cuts shedding from 95 MWh to 5 MWh (`heatwave_compare_15x8.png`).

**8. Emissions are a small side effect, and their sign depends on the dispatch** (Stage 1, 2025, ×1.0).
- Cost-minimizing dispatch with RA avoids 0.4–1.2 kt CO₂/yr; 15 MW × 8 h avoids the least (0.4 kt).
- Without RA, 15 × 8 h and 34 × 4 h *increase* emissions by ~0.4–0.5 kt/yr: price arbitrage plus the 15 % round-trip
  loss doesn't follow marginal emissions. Peak-targeted dispatch avoids 1.7–4.8 kt/yr.
- CO₂ supports the case but does not drive it.

### Reliability metrics

- **LOLE, LOLH, EUE and LOLP** (`lole.py`, see *Reliability* under the finalist tools): days and hours per year with
  any load shed at the 54 MW import limit, expected unserved energy, and the chance of at least one shed day. The
  planning standard is LOLE 0.1 day/yr.
- Battery availability uses a forced-outage rate of 5.4 % (CPUC SERVM battery EFOR, RA 2024 study year), range
  2.1–10.8 %.
- Limits: days are treated as independent, feeder outages are not modelled, and the load and weather come from four
  historical years rather than a probabilistic set, so LOLP is indicative.
- **ELCC is not used.** CPUC counts storage under slice-of-day, not ELCC. The campus-level equivalent is load-carrying
  capability: the growth each battery absorbs before LOLE passes 0.1 day/yr (about 2032 without a battery, 2036 with
  either finalist, at 1.25 %/yr).

### RA and Slice-of-Day

Under the CPUC slice-of-day (SOD) RA framework, used for compliance from 2025:
- a load-serving entity must show capacity in each hour of each month's worst-day load profile, not only at a single peak;
- storage counts only in the hours it can discharge, and its charging must be covered by surplus capacity in other hours.

The model's RA rule is a simplified version of this:
- credit only for MW held through every 4–9 PM interval of every day;
- capped by usable energy over 5 h, which is why a 4-h battery earns 0.66× its nameplate.

It likely overstates RA value in three ways:
- **Midday charging is ignored.** Charging adds to Stanford's obligation in those hours. The effect is small because
  midday hours have surplus solar.
- **The battery may not count in the forecast.** A behind-the-meter battery lowers the obligation only if the load
  forecast that sets it reflects the battery.
- **The RA price is unsourced.** The $38/$14 is an estimate. On CPUC system averages, the 15 × 8 h NPV is $8.1M
  ($14 flat, 2023) to $34.2M ($26 flat, 2024).

Next step: confirm with Stanford and its DA supplier who holds the RA obligation and how a campus battery would be
counted. If it isn't counted, use the no-RA results (`results_bill_2025_noRA`).

### What would change the recommendation

- In the one-at-a-time tornado (`tornado.png`, 2023–25 average), 15 MW × 8 h stays positive in every case: lowest
  $8.1M (RA $14 flat), $12.3M (NREL high capex), $13.6M (7 % discount).
- It does **not** stay positive if avoided RA is not credited (−$8.9M). Then a small battery, about 5 MW × 4 h, is the
  better choice.
- A stronger preference for expected NPV over downside favours 34–40 MW × 4 h (about +$1.3M in the base case).
- Results assume perfect foresight and utility-scale costs (see *Limitations*), so they are upper bounds.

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
| Grid-relief rule | no charging 4–9 PM (switch: `Site.no_charge_in_window`). Policy choice only: with RA counted on net discharge, turning it off gives identical 2025 results (charging in the window never pays) |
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
`eps` (cap 4–9 PM draw at X, min cost → the cost-vs-peak tradeoff curve, `tradeoff_heatwave.png`).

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

| File | Contents |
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

`size_sweep.py` writes, in its `--out` folder:

| File | Contents |
|---|---|
| `sweep_annual.csv` | annual summary per size × growth (same columns as `annual_summary.csv`; also the run cache) |
| `sweep_npv.csv` | NPV per size × growth × RA price × ITC, with `pv_augmentation`, `oversize_capex`, `fade_per_yr`, `cycles_yr` |
| `sweep_aug_sensitivity.csv` | NPV per size under other fade rates, top-up intervals, top-up pricing, cost paths, "NREL all-in O&M, no explicit augmentation" (the previous method) and "$48 O&M + augmentation" (double count, upper bound on costs) |
| `sweep_npv.png` | NPV vs battery MW, one line per duration, 0 % and 30 % ITC, best size marked |

Dispatch charts use a tie-break (`smooth_dispatch`): among schedules with the same cost (within $1), peak and
unserved load, the one with the smoothest battery profile is drawn. Prices are hourly, so without it the solver may
put an hour's discharge into a single 15-min interval (a visual spike). It changes no result.

Dispatch and tradeoff charts label any case whose energy cost is lower only because load is shed, and show its total with
unserved load at VOLL.

## Finding the best size (`optimize_size.py`)

Durations are limited to what can be bought (2, 4 or 8 h), so the search runs once per duration:

1. **Sizing LP** (`size_year`): the year-long dispatch LP with the battery's MW as a variable (MWh = duration × MW).
   Its objective adds annualized costs to the operating cost, all linear and consistent with `npv()`:
   capex × (1 − ITC) ÷ F, O&M, and augmentation, which is linear in MWh discharged because fade is linear in
   throughput (`sizing_coefficients`; F = present value of $1/yr escalated over 15 yr). Unserved load is valued at
   VOLL but may only be shed above the import limit, so shedding can't cut the demand charge. One solve
   (~70 s) gives the NPV-maximizing MW, e.g. 33.2 MW × 4 h.
2. **Neighbour check:** the full model (year-long dispatch + `npv()`) at the purchasable sizes either side
   (`--step`, default 1 MW: 33 and 34 MW). If the best is at the edge, it keeps stepping outward until NPV falls.

The LP's NPV estimate is a little higher than the full model's because its dispatch also weighs battery wear
(augmentation cost per MWh discharged) and capacity together; the full-model NPV is the one reported.

## Lifetime with load growth (`lifetime.py`)

**Weather average** (`weather_avg.py`): repeats the lifetime curves, the 1-MW best-size check, the finalists' savings by
year and the tornado for each weather year 2023, 2024 and 2025 (own load shape and prices, same growth path from 2025)
and averages them, matching `bill_co2.py`'s base case. Outputs `lifetime_curves_2023_25.csv`, `lifetime_best_2023_25.csv`,
`tornado_2023_25.csv` and `results_finalists_2025/savings_by_year_2023_25.csv`; `python charts.py` then draws
`lifetime_npv.png`, `tornado.png`, `savings_by_year.png` and `timeline_15x8.png` from them. The 2023 and 2024 runs are
cached in `results_lifetime_2025/cache_<year>.csv` (first run ~25 min on 8 cores). The tables below are the 2025-weather
results from `lifetime.py`.

One battery installed in 2027, run 2027–2041, no later additions.

| | |
|---|---|
| Load growth | EIA Annual Energy Outlook range for US electricity consumption, 0.9 %/yr and 1.6 %/yr, plus the midpoint 1.25 %/yr ([EIA AEO](https://www.eia.gov/outlooks/aeo/)). Compounds from the 2025 data year: load × (1 + r)^(year − 2025), i.e. ×1.02–1.03 in 2027 and ×1.15 / 1.22 / 1.29 in 2041 (`--linear` for 1 + r × years). Stanford's own trend: +1.0 %/yr average load 2022–25, about +0.4 %/yr since 2017, flat 4–9 PM load |
| Lifetime NPV | each year's savings from the cached full-year dispatch at that year's load, interpolated between dispatched levels ×1.0/1.1/1.2/1.25/1.3; augmentation follows each year's throughput (`lifetime_npv`) |
| Best size | lifetime sizing LP (`size_lifetime`): the 15 years as three 5-year blocks (the augmentation intervals), each dispatched at its PV-weighted average load and weighted by its share of the PV factor, one shared MW; then full-model checks at the 1-MW sizes either side |
| Tornado | NPV of the best battery at 1.25 %/yr when one input moves: load growth 0.9 / 1.6 %; RA $14 / $26 flat (CPUC system averages 2023 / 2024); capex and cost path NREL low / high; O&M method PNNL vs NREL all-in; fade 4,800 cycles vs +1 %/yr calendar; discount 3 / 7 %; VOLL $10k / $20k; ITC 0 / 30 %; price and load year 2022–2025 |

**Runtime.** The nine lifetime sizing LPs (~10 min and ~0.8 GB each, single-threaded) run in parallel processes,
and uncached full-model runs are solved in parallel too (`--lp-workers`, `--workers`; defaults: CPU cores − 1, capped
by RAM). Only the main process writes the dispatch cache. Parallel and sequential runs give identical numbers.

**Finalist charts** (`finalists.py`, output `results_finalists_2025/`): for 15 MW × 8h and 34 MW × 4h,
`demand_vs_battery.png` (MW and worst-day MWh above the 54 MW limit each year vs the battery's MW and usable MWh),
`dispatch_year.png` (a year of charge/discharge at 2041 load), `monthly_peak.png` (each month's peak grid import, which
sets the B-20 demand charge, at 2027 and 2041 load, with each battery's annual demand-charge savings; data in
`monthly_peak.csv`), `heatday.png` (2022-09-06 at actual and 2041 load, with that day's savings) and `savings_by_year.png`
(nominal savings by stream, top-ups, payback). Lifetime values come from the cache; the dispatch series are 12 year-long
runs (~1 min in parallel).

`heatwave_compare.py` draws `results_finalists_2025/heatwave_compare_15x8.png` (and `.csv`): the 2022-09-06 heat wave,
no battery vs 15 MW × 8h, at actual load and at ×1.3 (4 year-long 2022 runs, ~20 s). `--battery` and `--growth` change the comparison.

**Bill comparison and CO₂** (`bill_co2.py`, output `results_bill_2025/`): the whole electricity bill per year
2027–2041 with and without each finalist (energy + B-20 demand charge + battery cost − avoided RA credit; capex as a
level 5 %, 15-yr loan payment; top-ups in their year), with 15-yr totals undiscounted and in present value
(`bill_by_year.csv`, `bill_totals.csv`, `bill_by_year.png`). Every growth case in `--rates` (default 0 % plus the
EIA 0.9 / 1.25 / 1.6 %/yr) is computed; `bill_growth.png` splits each case's 15-yr saving by component, and
`voll.png` shows the no-battery outage cost at VOLL per year and the total value (bill saving + avoided outage cost;
its PV equals the lifetime NPV). Avoided unserved load at VOLL is kept out of the bill (`outage_cost_voll_*`
columns). The PV of the bill difference is checked against `lifetime_npv` without VOLL.

*Weather years.* Each year in `--weather-years` (default 2023–2025, the base case) is a separate weather sample: that year's
load shape with that year's LMPs, scaled by the same growth path from the 2025 baseline (annual load is within 3 %
across these years, so they differ mainly in weather and prices). The main case is the average; charts show the
min–max range, and `weather_years.png` shows each year. The CSVs carry a `weather_year` column (`avg` = average).
2025 uses `results_sweep_2025/sweep_annual.csv`; other years are cached in `weather_<year>.csv`, seeded from
`results_lifetime_2025/cache_<year>.csv`, with missing runs solved (needs `--load`, ~2 min).
`--weather-years 2025` gives the single-year result. The spread is wide: shedding at ×1.25 load ranges from 6 MWh
(2023) to 443 MWh (2022), and 2022 also had ~2× the 2025 average LMP.

*Heat-wave stress case* (`heatwave_stress.py`, same `--load` and `--out`). 2022 is left out of the base case
because it combines two separate shocks: the September 2022 heat wave and gas-crisis LMPs at about 2× 2025.
Equal-weighting it would treat both as happening one year in four. The stress case keeps the weather and drops
the price shock. It runs the 2022 load shape with each of the 2023, 2024 and 2025 LMP years, matched by calendar
date and time, and averages the three. Because the prices are the base-case prices, the gap between base and
stress is the weather. Caveat: the price spikes that came with the 2022 heat wave are dropped too.
Outputs:
- `stress_value.png`: base vs heat-wave 15-yr value per finalist (bill saving + avoided outage).
- `shed_vs_load.png`: MWh shed per year vs load level, base vs heat wave.
- `heatwave_dispatch.png`: the heat-wave days at 2041 load, with each finalist's dispatch and state of charge.
- `stress_summary.csv/.png`: headline table.
- `stress_totals.csv`: every growth case.
- Caches: `heat_2022load_<P>prices.csv`.

*Reliability* (`lole.py`, same `--load` and `--out`). Metrics at the 54 MW import limit for 2027–2041, with no
battery and each finalist, for the base and heat-wave cases:
- LOLE: days/yr with any load shed; planning standard 0.1 day/yr, i.e. 1 day in 10 years.
- LOLH: hours/yr with any load shed.
- EUE: expected unserved energy, MWh/yr.
- LOLP: per day (LOLE/365) and per year (chance of at least one shed day).

How shed is calculated:
- No battery: shed = max(0, load × growth − 54 MW) on the model's days. This is checked against the No BESS runs
  and matches exactly.
- With a battery, the dispatch alone sheds nothing except 15 MW × 8h at ×1.3 load in heat-wave weather. Those runs
  are re-solved to count hours.
- Battery availability uses a forced outage rate f: LOLE = B + f(N − B). Here N is no-battery shed days and B is
  days the battery itself sheds; LOLH and EUE work the same way.
- f = 5.4% is the CPUC SERVM battery-storage EFOR for the RA 2024 study year ([CPUC Workshop 9 outage-rate slides,
  Jan 2022](https://www.cpuc.ca.gov/-/media/cpuc-website/divisions/energy-division/documents/resource-adequacy-homepage/workshop-9-ed_outage-rate-slides-1-17-2022.pdf),
  p. 4, from NERC GADS).
- The band is 2.1% (failure to start only: 1 − 97.9% startup probability, same table) to 10.8% (2× base; an
  assumption, not sourced).

Caveats:
- Days are treated as independent, so the annual LOLP is optimistic for multi-day outages.
- The model spreads shed load as a constant low level (`smooth_shed`), which raises LOLH relative to EUE.
- Feeder outages are not modelled.

Outputs: `lole.png` (LOLE by year at `--rate`), `lole_summary.csv/.png` (2041, every growth case), `lole_by_year.csv`,
`lole_battery_shed.csv` (cache).

*CO₂* = Σ charge × MOER − Σ discharge × MOER per 15 min (`co2_by_year.csv`, `co2_totals.csv`, `co2_by_year.png`),
for every weather year with a `data/moer_<year>_pge.csv`, averaged. It needs `--load` and solves 15 year-long runs per
year with MOER loaded (cached in `co2_annual_<year>.csv`). Without MOER files only the bill is written.
`--moer-decline 0.03` scales MOER down 3 %/yr after 2025, for a cleaner-grid scenario.

The EIA rate is national (all sectors), applied to Stanford's whole load shape. A large single project such as a
data center would add a flat step instead and is not modelled.

## Phased build-out (`buildout.py`)

Searches every schedule of an initial battery in 2027 plus up to two later additions (5 MW steps, any year
2028–2041, fleet ≤ 50 MW, one duration per schedule) and ranks them by NPV.

| | |
|---|---|
| Tranches | each addition is a separate block, kept at nameplate by oversize + 5-yr top-ups, retired after 15 yr (no replacement) |
| Fleet dispatch | same-duration blocks in parallel = one battery of the summed MW, so each year uses the cached year-long dispatch for that fleet size |
| Load path | ×1.0 in 2027, linear to ×1.3 in 2041, flat after. Dispatch is run at ×1.0/1.1/1.15/1.2/1.25/1.3 and interpolated between levels |
| Prices / load shape | one year (`--year`, base 2025) repeated every year, escalated 2.5 %/yr |
| Costs | capex and fixed O&M of a block installed in year k × NREL mid cost factor(k); capex paid at the start of year k |
| Horizon | until the last block retires, so schedules with later additions run longer. `eav` (equivalent annual value = NPV × capital recovery factor over the horizon) compares schedules of different length |
| Variants | 30 % ITC, NREL low / high / flat cost path, NREL all-in O&M without explicit augmentation |

`buildout_fleet.png` shows installed MW by year for the best phased and best build-once schedule per duration, with the
load path. `buildout_timeline.png` shows the best schedule per duration as a timeline (one bar per battery, fleet MW by period),
with its NPV, equivalent annual value, the benefit and cost breakdown, and the best build-once alternative.

Caveats: interpolating between growth levels smooths the sharp rise in unserved load near ×1.3; one price year stands
in for 2027–2055; ITC availability for blocks placed in service in later years is not checked.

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
| Battery sizes | 10 MW × 4 h, 20 MW × 4 h, 15 MW × 8 h, 34 MW × 4 h (`--batteries` to change) | `DEFAULT_BATTERIES` | User (presets); finalists from `lifetime.py` |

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
| RA credited MW | **Net** MW (discharge − charge) held through every 4–9 PM interval of every day in the month, chosen by the year-long LP (counting gross discharge would let the LP charge and discharge at once to earn RA without lowering campus draw); at most usable energy × √RTE / 5 h (0.66 × nameplate for 4 h, 1.0 × for 8 h) | `ra_commit_mw`, `solve_year` | Model rule (RA obligation set by 4–9 PM load) |

### Battery

| Parameter | Value | Where | Source |
|---|---|---|---|
| Round-trip efficiency | 85 % (AC-AC) | `Battery.rte` | Team doc, from NREL ([Cole, Ramasamy & Turan 2025, NREL/TP-6A40-93281](https://docs.nrel.gov/docs/fy25osti/93281.pdf)) |
| State of charge | 5–95 %; carried over continuously, cyclic over the year (no daily reset) | `Battery.soc_min/max`, `solve_year` | Team doc (limits); team decision 2026-11-28 (carry-over) |
| Cycling | ≤ 1 cycle/day, no per-MWh degradation cost in the dispatch | `Site.max_cycles_per_day`, `degradation` | Team doc (DER-VET Run 1) |
| Capacity fade | Linear in energy throughput: 40 % of rated MWh lost per 3,840 full-cycle equivalents (0.0104 %/cycle; cycles/yr from each battery's dispatch) → ~3.5 %/yr at 330 cycles/yr, ~1.2 %/yr at 120. No separate calendar fade | `Econ.fade_per_efc`, `fade_calendar_per_yr` | [PNNL-33283 (2022)](https://www.pnnl.gov/sites/default/files/media/file/ESGC%20Cost%20Performance%20Report%202022%20PNNL-33283.pdf) §4.1.4.2 and Table 4.2 (LFP, 80 % average DOD, corrected 100 %-DOD-equivalent cycles to 60 % of rated energy; fade linear down to 60 %). PNNL treats calendar life (16 yr for LFP, §4.1.4.1) as a limit, not a fade rate. Sensitivity: 4,800 cycles (60 % DOD column); +1 %/yr calendar fade |
| Augmentation | PNNL method: keep usable MWh ≥ nameplate for the whole life. Oversize on day 1 by the fade expected before the first top-up; top up every 5 yr (years 5, 10) with the MWh lost in the next interval. Top-ups are priced as the DC battery block only: 87 % of the energy $/kWh ($189/kWh in 2027), on the NREL cost path for that year, escalated 2.5 %/yr. ITC on the day-1 oversize, not on top-ups | `Econ.augment`, `aug_interval_yr`, `aug_dc_block_share`, `aug_cost_per_kwh`, `cost_path`, `aug_itc` | [PNNL-33283 (2022)](https://www.pnnl.gov/sites/default/files/media/file/ESGC%20Cost%20Performance%20Report%202022%20PNNL-33283.pdf) §6.1.5 (augmentation priced at DC storage-block $/kWh, uniform degradation across racks). 87 % = Li-ion battery cabinets $210 of $241/kWh energy cost in NREL's 2024 bottom-up model ([NREL/TP-6A40-93281](https://docs.nlr.gov/docs/fy25osti/93281.pdf), Fig. 3 and p. 4). 5-yr interval is a model rule. Sensitivity: 3 / 7 yr; full energy $/kWh; flat real cost |
| Battery cost path (later purchases) | NREL 2025 mid case, real, relative to 2027: 0.93 in 2030, 0.81 in 2035, 0.72 in 2041 (low / high paths as sensitivities) | `NREL_2025_COST_NORM`, `cost_factor`, `Econ.cost_path` | [Cole, Ramasamy & Turan 2025, NREL/TP-6A40-93281](https://docs.nlr.gov/docs/fy25osti/93281.pdf), Table 2 (PDF pp. 23–24), normalized 4-h cost, mid column |
| Capex | $217/kWh + $335/kW (≈ $1,200/kW or ≈ $300/kWh for 4 h) | `Econ.capex_per_kwh`, `capex_per_kw` | Team doc: NREL 2025 update ([NREL/TP-6A40-93281](https://docs.nrel.gov/docs/fy25osti/93281.pdf)) scaled to a 2027 start. Not checked against the report; utility-scale, so a campus install may cost more. See also [NREL ATB 2025, utility-scale battery storage](https://atb.nlr.gov/electricity/2025/utility-scale_battery_storage) |
| Fixed O&M | **$4.59/kW-yr** (excludes augmentation) when augmentation is modelled; **$48/kW-yr** all-in when it is not | `Econ.fixed_om_per_kw_yr`, `om_all_in_per_kw_yr`, `om_rate` | $4.59: [PNNL-33283 (2022)](https://www.pnnl.gov/sites/default/files/media/file/ESGC%20Cost%20Performance%20Report%202022%20PNNL-33283.pdf) §4.1.2.1, LFP 10 MW 4 h, 2021$: 0.43 % of direct capital (inspections, filters, software) + power-equipment refurbishment (30 % every 10 yr). $48: team doc / NREL, 4 % of capex, which includes augmentation ("will counteract degradation such that the system will be able to perform at rated capacity throughout its lifetime", [NREL/TP-6A40-93281](https://docs.nlr.gov/docs/fy25osti/93281.pdf) p. 18). PNNL's figure is low-end (2021$, likely excludes insurance and asset management); the "$48 AND augmentation" sensitivity is the upper bound |
| Lifetime | 15 yr, no replacement | `Econ.years` | Team doc: NREL Li-ion lifetime |

### Finance

| Parameter | Value | Where | Source |
|---|---|---|---|
| Discount rate | 5 % nominal | `Econ.discount` | Team doc |
| Inflation | 2.5 %/yr on all benefits and O&M | `Econ.inflation` | Team doc |
| ITC | 0 % and 30 % | `npv_report` | IRA §48E clean electricity ITC (storage eligible); tax-exempt entities can claim it via elective (direct) pay: [IRS elective pay FAQ](https://www.irs.gov/credits-deductions/elective-pay-and-transferability-frequently-asked-questions-elective-pay), [Treasury ITC elective pay explainer](https://home.treasury.gov/system/files/8861/ITC%20Elective%20Pay%20Explainer%20vF%201224_0.pdf), [DOE fact sheet for schools and universities](https://app.energy.gov/op-elective-pay-tool/files/fact-sheets/How%20to%20Access%20Clean%20Energy%20Tax%20Credits%20Using%20Elective%20Pay%20-%20Schools%20and%20Universities.pdf). Check current eligibility dates, phase-outs and domestic-content rules after the 2025 tax law changes |
| Benefits counted | energy savings (LMP) + B-20 demand savings + avoided RA + avoided unserved load × VOLL − fixed O&M − augmentation top-ups; capex includes the day-1 oversize | `bess_model.npv` | |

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
9. **Degradation is handled in the economics, not the dispatch.** Augmentation keeps usable MWh at nameplate, so the
   year-1 dispatch is used for all 15 years. Fade and augmentation follow PNNL's LCOS method (linear throughput fade,
   uniform across racks, DC-block top-ups). Not modelled: round-trip efficiency loss with age, inverter headroom for
   added modules, per-event mobilization costs (which would favor fewer, larger top-ups), and calendar fade by
   default. PNNL's $4.59/kW-yr O&M is low-end; results with NREL's all-in $48 are given as a sensitivity.

## Why the packaged tools likely struggled

DER-VET, HOMER and DER-CAM all expect a retail tariff or a single price series aligned to an 8760
hourly load, and they don't easily take a hard 54 MVA import cap with load shedding allowed.
A wholesale (direct-access) customer with a 15-minute load that already includes thermal-storage
dispatch doesn't fit their defaults, so a small custom LP is the more transparent choice for a class project anyway.
