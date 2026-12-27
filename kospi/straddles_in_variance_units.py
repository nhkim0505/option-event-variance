"""Straddle returns in normal-day variance units (Section S10).

The one-day P&L of a delta-hedged short straddle is approximately (priced - realized variance)/(2w), so
u = 2*w*return/a measures the return in normal-day units.
Input: straddle_trades.csv, straddle_trades_placebo.csv
"""

import numpy as np
import pandas as pd
from common import P

E = pd.read_csv(P("straddle_trades.csv"), parse_dates=["reaction_day"])
Pl = pd.read_csv(P("straddle_trades_placebo.csv"), parse_dates=["reaction_day"])
E = E[E.segment.isin(["B", "C"]) & (E.scheduled == 1) & (E.overlap == 0)].copy()
Pl = Pl[Pl.segment.isin(["B", "C"])].copy()
KEYS = ["segment", "wd", "gap"]
K2 = KEYS + ["N"]
for d in (E, Pl):
    d["u"] = 2 * d.w_atm * d.ret / d.a
lo, hi = pd.concat([E.u, Pl.u]).quantile([0.01, 0.99])
E["u"] = E.u.clip(lo, hi)
Pl["u"] = Pl.u.clip(lo, hi)
b1 = Pl.groupby(K2).u.mean().rename("p1")
b2 = Pl.groupby(KEYS).u.mean().rename("p2")
E = E.join(b1, on=K2).join(b2, on=KEYS)
E["du"] = E.u - E.p1.fillna(E.p2)
E = E.dropna(subset=["du"])
rng = np.random.default_rng(7)
x = E.du.values
b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
print(
    "n %d  event minus placebo (normal-day units) %.3f [%.3f, %.3f]"
    % (len(x), x.mean(), *np.quantile(b, [0.025, 0.975]))
)
