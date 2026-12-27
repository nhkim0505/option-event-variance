"""Overnight and intraday parts of realized excess variance on the reaction day (Section 6.2; segments B+C)."""

import numpy as np
import pandas as pd
from common import intraday_variance, load_eves, load_index, overnight_variance

i = load_index()
g2 = overnight_variance(i)
gk = intraday_variance(i)
e, p = load_eves()
T = ["FOMC", "CPI", "NFP", "BOK", "SSG", "SSF", "HYX"]
e = e[(e.scheduled == 1) & (e.overlap == 0) & e.event_type.isin(T) & e.segment.isin(["B", "C"])].copy()
p = p[p.segment.isin(["B", "C"])].copy()
for d in (e, p):
    d["on"] = d.reaction_day.map(g2) / d.a
    d["day"] = d.reaction_day.map(gk) / d.a
    d["tot"] = d.on + d.day
    d["sh"] = d.on / d.tot
for c in ("on", "day", "tot"):
    lo, hi = pd.concat([e[c], p[c]]).quantile([0.01, 0.99])
    e[c] = e[c].clip(lo, hi)
    p[c] = p[c].clip(lo, hi)
K = ["segment", "wd", "gap"]
x = e.join(p.groupby(K)[["on", "day", "tot"]].mean(), on=K, rsuffix="_pl").dropna(subset=["tot_pl"])
r = np.random.default_rng(30)
f = lambda v: (lambda b: "%.2f [%.2f, %.2f]" % (v.mean(), *np.quantile(b, [0.025, 0.975])))(
    v[r.integers(0, len(v), (10000, len(v)))].mean(1)
)
print("median overnight share on placebo days %.3f" % p.sh.median())
for t in T + ["US"]:
    d = x[x.event_type.isin(T[:3])] if t == "US" else x[x.event_type == t]
    print(
        t,
        len(d),
        "overnight",
        f((d.on - d.on_pl).values),
        "intraday",
        f((d.day - d.day_pl).values),
        "total",
        f((d.tot - d.tot_pl).values),
        "median overnight share %.3f" % d.sh.median(),
    )
