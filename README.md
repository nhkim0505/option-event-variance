# Replication code: Placebo-Adjusted Estimation of Single-Event Variance from Option Term Structures

Code for "Placebo-Adjusted Estimation of Single-Event Variance from Option Term Structures: Evidence from KOSPI 200 and
S&P 500 Options." The scripts build the panels of at-the-money total variance from raw option prices and produce
every table, figure, and statistic in the paper.

## Contents

| Folder | Contents |
|---|---|
| `data_collection/` | Download and combine the KRX files, interest rates, and earnings filing dates; build the event calendar |
| `kospi/` | KOSPI 200 analysis (`common.py` holds the paths and shared definitions, `block_bootstrap.py` the month-block bootstrap) |
| `spx/` | Comparison with S&P 500 weekly options |
| `data/` | Event calendar, earnings filing dates, and a description of all inputs (`data/README.md`) |
| `published_results/` | Tables and logs produced by this code for the paper, for comparison |
| `CITATION.cff` | How to cite the paper and the code |
| `run_all.py` | Runs the scripts in order and writes one log per script to `results/logs/` |

Prices and API keys are **not** included. KRX data and the S&P 500 option quotes cannot be redistributed; `data/README.md` explains how to
obtain them and which files the scripts expect.

## How to run

Python 3.11 or later:

```
pip install -r requirements.txt

# 1. data (needs free API keys, see data/README.md)
python data_collection/download_krx.py --start 20100104 --end 20261218
python data_collection/combine_krx.py
python data_collection/download_rates.py
python data_collection/download_dart.py             # optional: data/earnings_dart.csv is included
python data_collection/build_event_calendar.py      # optional: data/event_calendar.csv is included

# 2. KOSPI 200 analysis
python run_all.py

# 3. S&P 500 comparison (needs the inputs in data/spx)
python run_all.py --spx
```

The download from KRX takes one to two days because of the daily call limit. The KOSPI 200 analysis takes about 20 to 60
minutes on one core and 4 GB of memory; `block_inference.py` is the slowest script. Results are written to `results/`.

## Where the results come from

Sections, tables, and figures whose numbers begin with S are in the Supplementary Materials of the paper.

| Item in the paper | Script | Output in `results/` |
|---|---|---|
| Panels of total variance (Sections 4.2 and S11) | `kospi/build_panel.py`, `spx/spx_events.py`, `spx/spx_panel.py` | `data/derived/panel_atm.csv.gz`, `data/derived/spx_events.csv`, `data/derived/spx_panel.csv.gz` |
| Table 1 | `kospi/estimator_properties.py` | `table1.csv` |
| Table 2; panel statistics in Section 4.2 | `kospi/table2_and_panel.py` | `table2.csv`, log |
| Tables 3 and 4 (simulation, Section 5), Table S7 | `kospi/estimator_properties.py` | `table3.csv`; `table4.csv` (Table 4: samples of 80 events; Table S7: 30 and 80 events) |
| Table 5 | `kospi/table5_eve_variance.py` | `table5.csv` (`mean`, `p_mean`: mean excess and its block-bootstrap p-value; `p`: rank test) |
| Table 6 | `kospi/table6_excess_and_premium.py`, `kospi/group_means.py` | `table6.csv`, `table6_groups.csv` |
| Table 7 | `kospi/table7_premium_measures.py` | `table7.csv` |
| Table 8 | `kospi/table8_and_iv_change.py`, `kospi/estimator_properties.py`, `kospi/grid_auc_differences.py` | `table8.csv`, `grid_factors.csv` (factors and interquartile range), `grid_auc_differences.csv` |
| Table 9 and Section 6.7 | `spx/table9_tableS5.py`, `spx/spx_market_comparison.py`, `spx/fomc_index_variance.py` | `spx_pairs.csv`, `spx_market_difference.csv`, `spx_market_difference_loyo.csv`, `spx_premium.csv`, `spx_direct_and_slopes.csv`, `spx_alldays.csv`, `fomc_index_variance.csv` |
| Table 10 | summary of Tables 5 to 9, S1, S3, and S5 and Sections S4, S5, S6, and S10 | |
| Figures 1 to 4 and S1 | `kospi/figures.py` | `figures/` |
| Shape of the term structure on placebo eves (Section 3.2) | `kospi/estimator_properties.py` | log |
| Overnight and intraday variance (Section 6.2) | `kospi/overnight_and_intraday.py` | log |
| Slopes without winsorizing (Section 6.2) | `kospi/tableS2_tableS4_windows.py` | log, part [6] |
| U.S. releases versus Bank of Korea decisions (Section 6.3) | `kospi/us_vs_bok.py` | `us_vs_bok.csv`, `bok_decisions.csv` |
| Block intervals and power of the premium (Section 6.4) | `kospi/table7_premium_measures.py`, `kospi/group_means.py` | `table7.csv`, log |
| Change in implied volatility (Sections 6.5 and S9) | `kospi/table8_and_iv_change.py`, `kospi/instruments.py` | `iv_change_summary.csv` (columns `slope_ctrl`, `slope_ctrl_se`), `instruments.csv` |
| Table S1 | `kospi/tableS1_windows.py` | `tableS1.csv` |
| Section S2 | `kospi/timing_and_lad.py`, `kospi/tableS2_tableS4_windows.py`, `kospi/instruments.py` | `timing*.csv`, `instruments.csv` |
| Table S2, Panel A | `kospi/group_means.py` | `tableS2_means.csv` |
| Table S2, Panel B | `kospi/tableS2_tableS4_windows.py` | `tableS2_slopes.csv` |
| Table S3 | `kospi/tableS3_fitting.py`, `kospi/tableS3_inputs.py`; median regression: `kospi/timing_and_lad.py` | `tableS3_part1.csv`, `tableS3_part2.csv`, `lad.csv` |
| Section S4 | `kospi/build_panel_modelfree.py`, `kospi/alternative_measures.py` | `measures.csv` |
| Section S5 (dependence, multiple testing) | `kospi/block_inference.py` | `block_inference.csv`, `holm.csv` |
| Section S5 (leave one year out) | `kospi/leave_one_year_out.py`, `kospi/group_means.py` | `leave_one_year_out.csv`, `leave_one_year_out_types.csv` |
| Section S6 | `kospi/all_trading_days.py`, `kospi/events_on_the_eve.py`, `kospi/group_means.py` | `all_trading_days.csv`, logs |
| Table S4 (Section S7) | `kospi/tableS2_tableS4_windows.py` | `tableS4.csv` |
| Section S8 | `kospi/volatility_controls.py` | `volatility_controls.csv` |
| Section S10 | `kospi/straddles.py`, `kospi/straddles_in_variance_units.py`, `kospi/straddles_earnings.py`, `kospi/leave_one_year_out.py` | `straddle_summary.csv`, logs (block-bootstrap interval: `logs/straddles_in_variance_units.txt`) |
| Table S5 and Section S11 | `spx/table9_tableS5.py`, `spx/spx_checks.py`, `spx/spx_placebo_slope.py`, `spx/spx_simulation.py` | `spx_*.csv`, logs |
| Table S6 and Section S12 | `kospi/rate_shocks.py`, `kospi/tableS6_rate_news.py`, `kospi/us_vs_bok.py` | `tableS6.csv`, `bok_decisions.csv`, log |

## Method in brief

On the eve of an event, `w(N) = a*N + e` is fitted by ordinary least squares to the total variance `w` of all expiries
within 30 trading days, where `N` is the number of trading days to expiry. The intercept is not restricted in sign, because
the difference between event days and placebo days is biased when negative estimates are set to zero (Proposition 3). The
event variance is `k = e/a`, in units of one normal trading day. Events are compared with placebo eves matched on segment, weekday, and calendar gap. Realized excess
variance is `RV/a - 1`, with `RV` the squared overnight gap plus the Garman-Klass estimator.

Event codes: `NFP` U.S. employment report, `CPI` U.S. consumer price index, `FOMC` FOMC decision, `BOK` Bank of Korea decision,
`SSG` Samsung Electronics earnings guidance, `SSF` Samsung Electronics final results, `HYX` SK hynix earnings, `PL` placebo eve.
Segments: `A` monthly expiries only (2010-01-04 to 2019-09-20), `B` with Thursday weeklies (from 2019-09-23), `C` with Monday
weeklies (from 2023-07-31).

Names used in the code: `a`, `e`, `k` as above; `y` realized excess variance; `kx`, `yx` implied and realized excess net of the
placebo mean; `_pl` placebo mean of the cell; `wd` weekday of the eve; `gap` calendar days from the eve to the reaction day;
`n_exp` number of expiries in the fit; `mw` Mann-Whitney test.

## Notes on replication

- All random draws use fixed seeds. The files in `published_results/` were produced with Python 3.13, NumPy 2.5, pandas 3.0,
  SciPy 1.18, and statsmodels 0.15. Bootstrap intervals may differ in the last digit with other versions.
- A day is left out when the fitted slope `a` is not positive, because `k = e/a` is then undefined.
- The bracketed intervals for single event types in Table 6 are printed in `logs/tableS2_tableS4_windows.txt`, part [4].
- In Table S5, the FOMC premium of the main specification is 0.35 (`spx_premium.csv`, 0.353). `spx_robust.csv` gives 0.352,
  because its winsorizing limits are computed without the Korean events used in the falsification test.
- The differences between the two markets by segment (Section 6.7) are the means of `x_kw_k - x_kw_s` over the FOMC rows of
  `spx_pair_events.csv`, grouped by the first letter of `cell_k`.
- The lower limit of -1.09 in the sixth row of Table 10 is `implied_diff` in `spx_market_difference.csv` for the S&P 500
  maturities as in KOSPI 200 without winsorizing.
- p-values below 0.001 are printed as "<0.001" in the paper.
- Files with one row per event (for example `eve_events.csv` and `spx_pair_events.csv`) are written to `results/` but not included here because they are
  derived from licensed prices.
- `spx/spx_simulation.py` and `kospi/all_trading_days.py` contain the simulations reported in Sections S11 and S6;
  the simulation of Section 5 is in `kospi/estimator_properties.py`.
- The strings in Korean in the code (for example `코스피 200`) are values of fields in the KRX and Bank of Korea files.
- KRX closes the option market at 15:45 and the index at 15:30. Prices are closing prices, or next-day base prices for series
  that did not trade.
