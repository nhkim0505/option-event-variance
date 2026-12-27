"""Simulation of the S&P 500 estimators (Section S11): the estimator of the main analysis against the one with step terms,
and the effect of winsorizing on realized excess variance.

Prices are simulated on the actual trading days, release dates, and expiry pattern with event variances of 0.5 (employment
reports), 0.7 (CPI releases), and 1.0 (FOMC decisions). No market data are used.
Input : calendar.csv in the folder --data, data/derived/spx_events.csv
Output: results/spx_simulation.csv
Usage : python spx_simulation.py --data FOLDER [--samples 24]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import table9_tableS5 as x

IMPLIED = {"NFP": 0.5, "CPI": 0.7, "FOMC": 1.0}
REALIZED = {"NFP": 0.5, "CPI": 0.7, "FOMC": 0.6}
parser = argparse.ArgumentParser()
parser.add_argument("--data", default=str(x.DATA / "spx"))
parser.add_argument("--samples", type=int, default=24)
args = parser.parse_args()
calendar = pd.to_datetime(pd.read_csv(Path(args.data) / "calendar.csv").date)
days = [d for d in calendar if d >= pd.Timestamp("2017-01-03")]
holidays = ("2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15")
later = [d for d in pd.bdate_range(days[-1] + pd.Timedelta(days=1), periods=60) if str(d.date()) not in holidays]
all_days = days + later
position = {d: k for k, d in enumerate(all_days)}
events = pd.read_csv(x.P("spx_events.csv"), parse_dates=["spx_reaction"])
implied, realized = np.zeros(len(all_days)), np.zeros(len(all_days))
for r in events.itertuples():
    if r.event_type in IMPLIED:
        implied[position[r.spx_reaction]] += IMPLIED[r.event_type]
        realized[position[r.spx_reaction]] += REALIZED[r.event_type]


def simulate(seed, folder):
    """Write a simulated panel and simulated daily prices to a folder."""
    rng = np.random.default_rng(seed)
    log_rate = np.zeros(len(all_days))
    for i in range(1, len(all_days)):
        log_rate[i] = 0.97 * log_rate[i - 1] + rng.normal(0, 0.12)
    a = 8e-5 * np.exp(log_rate)
    rows = []
    for i, d in enumerate(days):
        for n in range(1, 46):
            if i + n >= len(all_days):
                break
            e = all_days[i + n]
            if e.weekday() in (0, 2, 4) or (d >= pd.Timestamp("2022-05-11") and n <= 25):
                w = (a[i] * n + a[i] * implied[i + 1 : i + n + 1].sum()) * np.exp(rng.normal(0, 0.01))
                rows.append((d, e, n, (e - d).days / 365, 3000, w, 0.03))
    pd.DataFrame(rows, columns="date expiry N tau F w r".split()).to_csv(folder / "panel.csv.gz", index=False)
    close, prices = 300.0, []
    for i, d in enumerate(days):
        v = (a[i - 1] if i else a[0]) * (1 + realized[i])
        overnight = 0.35 if realized[i] == 0 else 0.5
        o = close * np.exp(rng.normal(0, np.sqrt(overnight * v)))
        path = np.log(o) + np.r_[0, np.cumsum(rng.normal(0, np.sqrt((1 - overnight) * v / 390), 390))]
        close = np.exp(path[-1])
        prices.append((d, o, np.exp(path.max()), np.exp(path.min()), close, 0.0))
    pd.DataFrame(prices, columns="date Open High Low Close Dividends".split()).to_csv(
        folder / "spy_price.csv", index=False
    )
    pd.DataFrame(dict(date=calendar)).to_csv(folder / "calendar.csv", index=False)


results = []
with tempfile.TemporaryDirectory() as t:
    folder = Path(t)
    for seed in range(100, 100 + args.samples):
        simulate(seed, folder)
        market, ev = x.load_spx(folder, folder / "panel.csv.gz")
        ev = ev[ev.event_type.isin(x.US + ["US_ELECTION"])]
        for name, options in (("step terms", {}), ("main-text estimator", dict(step=False))):
            E, L = market.build(ev, **options)
            E = E[~E.overlap & E.event_type.isin(x.US)].copy()
            E["realized_not_winsorized"] = E.y - E.cell.map(L.groupby("cell").y.mean())
            E = E.rename(columns=dict(x_kw="implied", x_yw="realized_winsorized"))
            columns = ["implied", "realized_winsorized", "realized_not_winsorized"]
            g = E.groupby("event_type")[columns].mean()
            g.loc["all"] = E[columns].mean()
            results.append(g.reset_index().assign(estimator=name, seed=seed))
table = pd.concat(results).groupby(["estimator", "event_type"])[columns].agg(["mean", "std"])
table.columns = ["_".join(c) for c in table.columns]
table.to_csv("spx_simulation.csv")
print("true implied event variance:", IMPLIED, " true realized:", REALIZED)
print(table.round(3).to_string())
