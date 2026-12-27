"""Run the analysis in order and write one log per script to results/logs.

Usage
  python run_all.py            KOSPI 200 analysis (Tables 1 to 8, S1 to S4, S6, and S7; Figures 1 to 4 and S1)
  python run_all.py --spx      S&P 500 comparison (Tables 9 and S5), after the KOSPI 200 analysis
  python run_all.py --from table8_and_iv_change      start at a given script
  python run_all.py --only estimator_properties figures      run only these scripts
The input files described in data/README.md must be in place. Table 10 summarizes the other tables.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KOSPI = [
    "build_panel",
    "build_panel_modelfree",
    "table2_and_panel",
    "table5_eve_variance",
    "estimator_properties",
    "tableS1_windows",
    "volatility_controls",
    "table6_excess_and_premium",
    "table8_and_iv_change",
    "instruments",
    "timing_and_lad",
    "tableS2_tableS4_windows",
    "group_means",
    "overnight_and_intraday",
    "us_vs_bok",
    "rate_shocks",
    "tableS6_rate_news",
    "grid_auc_differences",
    "tableS3_fitting",
    "tableS3_inputs",
    "alternative_measures",
    "block_inference",
    "straddles",
    "straddles_in_variance_units",
    "straddles_earnings",
    "leave_one_year_out",
    "all_trading_days",
    "table7_premium_measures",
    "events_on_the_eve",
    "figures",
]
SPX = [
    "spx_panel",
    "spx_events",
    "table9_tableS5",
    "spx_checks",
    "spx_placebo_slope",
    "spx_market_comparison",
    "spx_simulation",
    "fomc_index_variance",
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--spx", action="store_true", help="run the S&P 500 comparison")
parser.add_argument("--data", help="folder with the S&P 500 inputs (default: data/spx)")
parser.add_argument("--from", dest="start", help="first script to run")
parser.add_argument("--only", nargs="+", help="run only these scripts")
args = parser.parse_args()
folder, scripts = ("spx", SPX) if args.spx else ("kospi", KOSPI)
if args.start:
    scripts = scripts[scripts.index(args.start) :]
if args.only:
    scripts = [s for s in scripts if s in args.only]
options = ["--data", str(Path(args.data).resolve())] if args.spx and args.data else []
logs = ROOT / "results" / "logs"
logs.mkdir(parents=True, exist_ok=True)
for name in scripts:
    start = time.time()
    done = subprocess.run(
        [sys.executable, str(ROOT / folder / f"{name}.py"), *options], capture_output=True, text=True, encoding="utf-8"
    )
    (logs / f"{name}.txt").write_text(done.stdout, encoding="utf-8")
    print(f"{name:32s} {'ok' if done.returncode == 0 else 'FAILED'}  {time.time() - start:.0f} s", flush=True)
    if done.returncode:
        sys.exit(done.stderr[-3000:])
