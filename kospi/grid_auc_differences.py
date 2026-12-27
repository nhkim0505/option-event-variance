"""Differences in the AUC between expiry grids, and the AUC in segment A (Section 6.6).

The AUC is the probability that an event has a higher k than a matched placebo eve. Events that can be measured on
every grid are compared; confidence intervals resample calendar months (1,000 draws).
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv
Output: grid_auc_differences.csv
"""

import numpy as np
import pandas as pd
from common import EVENT_TYPES, fit_line, load_eves, load_panel
from scipy.stats import rankdata

rng = np.random.default_rng(7)
curves = dict(tuple(load_panel().groupby("date")))
events, placebo = load_eves()
events = events[(events.scheduled == 1) & (events.overlap == 0) & events.event_type.isin(EVENT_TYPES)]
D = pd.concat([events.assign(event=1), placebo.assign(event=0)], ignore_index=True)
D["cell"] = D.segment + D.wd.astype(str) + "_" + D.gap.astype(str)
D["month"] = D.reaction_day.dt.strftime("%Y%m")
GRIDS = {
    "all": (["M", "WT", "WM"], 30),
    "without Thursday": (["M", "WM"], 30),
    "without Monday": (["M", "WT"], 30),
    "monthly only": (["M"], 45),
}


def event_variance(day, products, n_max):
    c = curves[day]
    c = c[c["prod"].isin(products) & (c.N <= n_max)]
    if c.N.nunique() < 2:
        return np.nan
    a, e = fit_line(c.N, c.w)
    return e / a if a > 0 else np.nan


def auc(d, column):
    m = d.event.values == 1
    r = rankdata(d[column])
    return (r[m].sum() - m.sum() * (m.sum() + 1) / 2) / (m.sum() * (~m).sum())


def matched(d):
    return d[d.cell.isin(d[d.event == 1].cell)]


def month_bootstrap(d, statistic, B=1000):
    groups = [g for _, g in d.groupby("month")]
    return np.array(
        [statistic(pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(B)]
    )


C = D[D.segment == "C"].copy()
for name, (products, n_max) in GRIDS.items():
    C[name] = [event_variance(day, products, n_max) for day in C.eve_day]
C = matched(C).dropna(subset=list(GRIDS))
estimate = np.array([auc(C, g) for g in GRIDS])
draws = month_bootstrap(C, lambda d: [auc(d, g) for g in GRIDS])
print("segment C: %d events, %d placebo eves" % (C.event.sum(), (1 - C.event).sum()))
rows = []
for j, name in enumerate(GRIDS):
    difference = draws[:, j] - draws[:, 3]
    lo, hi = np.quantile(difference, [0.025, 0.975])
    rows.append(dict(grid=name, auc=estimate[j], minus_monthly=estimate[j] - estimate[3], lo=lo, hi=hi))
pd.DataFrame(rows).to_csv("grid_auc_differences.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

for name, d in (("segment A", D[D.segment == "A"]), ("segments B and C", D[D.segment != "A"])):
    d = matched(d)
    lo, hi = np.quantile(month_bootstrap(d, lambda q: auc(q, "k")), [0.025, 0.975])
    print("%s: AUC %.3f [%.2f, %.2f]" % (name, auc(d, "k"), lo, hi))
