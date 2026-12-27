"""Straddle returns in normal-day variance units and block-bootstrap interval of the returns (Section S10).

The one-day P&L of a delta-hedged short straddle is approximately (priced - realized variance)/(2w), so
u = 2*w*return/a measures the return in normal-day units. The second part resamples calendar months, with all straddles of a
month drawn together, and recomputes the placebo means in every draw.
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

# ---------------- return in percent of the premium: block bootstrap over calendar months ----------------
lo, hi = pd.concat([E.ret, Pl.ret]).quantile([0.01, 0.99])
z, zp = E.ret.clip(lo, hi).values, Pl.ret.clip(lo, hi).values
code = lambda d, keys: d[keys].astype(str).agg("_".join, axis=1)
months = sorted(set(E.reaction_day.dt.strftime("%Y%m")) | set(Pl.reaction_day.dt.strftime("%Y%m")))
month_e, month_p = (pd.Categorical(d.reaction_day.dt.strftime("%Y%m"), months).codes for d in (E, Pl))
cells = []
for keys in (K2, KEYS):
    names = sorted(set(code(E, keys)) | set(code(Pl, keys)))
    cells.append((pd.Categorical(code(E, keys), names).codes, pd.Categorical(code(Pl, keys), names).codes, len(names)))


def difference(we, wp):
    """Weighted mean return over events minus the placebo mean of the cell (without N if no placebo eve has the same N)."""
    base = []
    for ce, cp, n in cells:
        with np.errstate(invalid="ignore", divide="ignore"):
            base.append((np.bincount(cp, wp * zp, n) / np.bincount(cp, wp, n))[ce])
    v = z - np.where(np.isnan(base[0]), base[1], base[0])
    ok = ~np.isnan(v)
    return np.average(v[ok], weights=we[ok])


rng = np.random.default_rng(7)
draws = [
    difference(c[month_e], c[month_p])
    for c in (np.bincount(rng.integers(0, len(months), len(months)), minlength=len(months)).astype(float) for _ in range(5000))
]
print(
    "n %d  event minus placebo (share of the premium) %.4f, block bootstrap over calendar months [%.4f, %.4f]"
    % (len(z), difference(np.ones(len(z)), np.ones(len(zp))), *np.quantile(draws, [0.025, 0.975]))
)
