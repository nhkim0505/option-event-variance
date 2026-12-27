"""Events whose eve is the reaction day of another event (Section S6).

(1) Rank tests and mean excess without these events
(2) Mean excess after removing the effect of the eve's realized variance on k, estimated on placebo eves
Group means, slopes, and the premium without these events are in group_means.py.
Input: eve_events.csv, eve_placebo.csv, event_calendar.csv, k200_index.csv.gz
"""

import numpy as np
import pandas as pd
from common import P, load_eves, load_index, realized_variance
from scipy import stats

i = load_index()
rv = realized_variance(i)
ec = pd.read_csv(P("event_calendar.csv"), dtype=str)
ec = ec[ec.reaction_day.notna() & (ec.scheduled == "1")]
evd = set(pd.to_datetime(ec.reaction_day))
nm = ec.assign(d=pd.to_datetime(ec.reaction_day)).groupby("d").event_type.agg("+".join)
e, p = load_eves()
T = ["NFP", "SSG", "SSF", "CPI", "FOMC", "HYX", "BOK"]
K = ["segment", "wd", "gap"]
r = np.random.default_rng(31)
e = e[(e.scheduled == 1) & (e.overlap == 0) & e.event_type.isin(T) & e.segment.isin(["B", "C"])].copy()
p = p[p.segment.isin(["B", "C"])].copy()
e["adj"] = e.eve_day.isin(evd)
print("Placebo eves that are event days:", p.eve_day.isin(evd).sum())
for d in (e, p):
    d["y"] = d.reaction_day.map(rv) / d.a - 1
    d["y0"] = d.eve_day.map(rv) / d.a - 1
    d["kr"] = d.k
for c in ("k", "y", "y0"):
    lo, hi = pd.concat([e[c], p[c]]).quantile([0.01, 0.99])
    e[c] = e[c].clip(lo, hi)
    p[c] = p[c].clip(lo, hi)
m = p.groupby(K)[["k", "y", "y0"]].transform("mean")
g = np.polyfit(p.y0 - m.y0, p.k - m.k, 1)[0]
print("Effect on k of one normal day of realized variance on the eve (placebo eves): %.3f" % g)
x = e.join(p.groupby(K)[["k", "y", "y0"]].mean(), on=K, rsuffix="_pl").dropna(subset=["k_pl"])
x["kx"] = x.k - x.k_pl
x["yx"] = x.y - x.y_pl
x["kadj"] = x.kx - g * (x.y0 - x.y0_pl)
f = lambda v: (
    "%.2f [%.2f, %.2f]" % (v.mean(), *np.quantile(v[r.integers(0, len(v), (10000, len(v)))].mean(1), [0.025, 0.975]))
    if len(v) > 2
    else "%d events" % len(v)
)


def mw(d):
    q = p.merge(d[K].drop_duplicates(), on=K)
    return stats.mannwhitneyu(d.kr, q.kr, alternative="greater").pvalue


print(
    "type | all: n, median, p, mean excess | no event on the eve: n, median, p, mean excess | event on the eve: n, median, mean excess | adjusted mean excess"
)
for t in T:
    d = e[e.event_type == t]
    a = d[~d.adj]
    b = d[d.adj]
    xx = x[x.event_type == t]
    print(
        f"{t:10s} | {len(d)}, {d.kr.median():.2f}, {mw(d):.4f}, {f(xx.kx.values)} | {len(a)}, {a.kr.median():.2f}, {mw(a):.4f}, {f(xx[~xx.adj].kx.values)} | {len(b)}, {b.kr.median():.2f}, {f(xx[xx.adj].kx.values)} | {f(xx.kadj.values)}"
    )
    if len(b):
        print("      event on the eve:", nm.reindex(b.eve_day).value_counts().to_dict())
