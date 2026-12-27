"""Priced and other event types: implied and realized excess variance (Table 6, last rows; Table S2, Panel A; Sections 6.2,
6.4, S2, S5, and S6).

The four priced types are employment reports, CPI releases, FOMC decisions, and Samsung guidance.
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz, event_calendar.csv
Output: group_means.csv, table6_groups.csv, tableS2_means.csv
"""

import numpy as np
import pandas as pd
from block_bootstrap import (
    ci,
    draws,
    event_days,
    is_placebo,
    load_sample,
    net_of_placebo,
    prepare,
    slope,
    slope_across_types,
)
from common import EVENT_TYPES, NOT_PRICED, PRICED

D = load_sample()


def mean(v, w):
    return np.average(v[w > 0], weights=w[w > 0]) if (w > 0).any() else np.nan


# ---------------- group means and slopes, month-block bootstrap with 5,000 draws ----------------
rng = np.random.default_rng(33)
STATISTICS = (
    "implied, priced",
    "realized, priced",
    "premium, priced",
    "implied, other",
    "realized, other",
    "premium, other",
    "premium, all",
    "realized, priced - other",
    "slope across types, with placebo days",
    "slope across types, seven types",
    "slope across types, five types",
    "slope across types, four priced types",
    "slope within four priced types",
)
rows, results = [], {}
for label, x, y, keep in (
    ("reaction day", "k", "y", None),
    ("day before the event", "k_lag", "y_before", None),
    ("day after the event", "k", "y_after", None),
    ("reaction day, no event on the eve", "k", "y", lambda d: ~d.eve_day.isin(event_days)),
):
    d = prepare(D, [x, y], keep=keep)
    pl, t = is_placebo(d), d.type_id.values
    priced, other = d.type.isin(PRICED).values * 1.0, d.type.isin(NOT_PRICED).values * 1.0
    five = d.type.isin(PRICED + ["HYX"]).values * 1.0
    R = []
    for w in draws(d, rng):
        X, Y = net_of_placebo(d[x].values, w, d), net_of_placebo(d[y].values, w, d)
        w = np.where(np.isfinite(X) & np.isfinite(Y), w, 0)
        X, Y = np.nan_to_num(X), np.nan_to_num(Y)
        R.append(
            (
                mean(X, w * priced),
                mean(Y, w * priced),
                mean(X - Y, w * priced),
                mean(X, w * other),
                mean(Y, w * other),
                mean(X - Y, w * other),
                mean(X - Y, w * (1 - pl)),
                mean(Y, w * priced) - mean(Y, w * other),
                slope_across_types(X, Y, w, t),
                slope_across_types(X, Y, w * (1 - pl), t),
                slope_across_types(X, Y, w * five, t),
                slope_across_types(X, Y, w * priced, t),
                slope(X, Y, w * priced),
            )
        )
    R = np.array(R)
    results[label] = R
    print("\n== %s: %d priced, %d other, %d placebo" % (label, priced.sum(), other.sum(), pl.sum()))
    for j, name in enumerate(STATISTICS):
        se = np.nanstd(R[1:, j])
        rows.append(dict(window=label, statistic=name, estimate=R[0, j], ci=ci(R[1:, j]), se=se))
        print("  %-42s %.2f %s  s.e. %.3f" % (name, R[0, j], ci(R[1:, j]), se))
pd.DataFrame(rows).to_csv("group_means.csv", index=False)

# Smallest premium that a two-sided 5% test detects with a probability of 80% (2.8 standard errors, Section 6.4)
R = results["reaction day"]
d = prepare(D, ["k", "y"])
implied = net_of_placebo(d.k.values, np.ones(len(d)), d)
for name, j, m in (("all events", 6, d.type != "PL"), ("four priced types", 2, d.type.isin(PRICED))):
    effect, average = 2.8 * np.std(R[1:, j]), implied[m.values].mean()
    print(
        "detectable premium, %s: %.2f = %.0f%% of the implied excess %.2f"
        % (name, effect, 100 * effect / average, average)
    )

# Priced types without one year (Section S5)
realized = net_of_placebo(d.y.values, np.ones(len(d)), d)
year, priced = d.reaction_day.dt.year.values, d.type.isin(PRICED).values
print("priced types without one year (implied, realized):")
for q in np.unique(year):
    m = priced & (year != q)
    print("  %d: %.2f, %.2f" % (q, implied[m].mean(), realized[m].mean()))

# ---------------- Table 6, rows for groups: 10,000 draws of the events ----------------
rng = np.random.default_rng(3303)
rows = []
for name, types in (("Four priced types", PRICED), ("Other three types", NOT_PRICED), ("All events", EVENT_TYPES)):
    m = d.type.isin(types).values
    x, y = implied[m], realized[m]
    b = np.array([(x[j].mean(), y[j].mean(), (x[j] - y[j]).mean()) for j in rng.integers(0, len(x), (10000, len(x)))])
    rows.append(
        dict(
            group=name,
            n=len(x),
            implied="%.2f %s" % (x.mean(), ci(b[:, 0])),
            realized="%.2f %s" % (y.mean(), ci(b[:, 1])),
            premium="%.2f %s" % ((x - y).mean(), ci(b[:, 2])),
            p_realized=(b[:, 1] <= 0).mean(),
        )
    )
pd.DataFrame(rows).to_csv("table6_groups.csv", index=False)
print("\nTable 6, groups\n" + pd.DataFrame(rows).to_string(index=False))

# ---------------- Table S2, Panel A: the same months are drawn for the three days ----------------
rng = np.random.default_rng(331)
months = sorted(D.month.unique())
windows = (("k_lag", "y_before"), ("k", "y"), ("k", "y_after"))
samples = [prepare(D, list(q)) for q in windows]
G = []
for b in range(5001):
    counts = (
        np.ones(len(months))
        if b == 0
        else np.bincount(rng.integers(0, len(months), len(months)), minlength=len(months))
    )
    weight = pd.Series(counts.astype(float), index=months)
    values = []
    for d, (_, y) in zip(samples, windows):
        w = weight[d.month].values
        Y = net_of_placebo(d[y].values, w, d)
        w = np.where(np.isfinite(Y), w, 0)
        values += [np.average(np.nan_to_num(Y), weights=w * d.type.isin(q).values) for q in (PRICED, NOT_PRICED)]
    G.append(values)
G = np.array(G)
rows = []
for j, name in ((0, "Four priced types"), (1, "Other three types")):
    before, day, after = G[:, j], G[:, 2 + j], G[:, 4 + j]
    text = ["%.2f %s" % (v[0], ci(v[1:])) for v in (before, day, after, day - before, day - after)]
    rows.append(
        dict(
            zip(
                ("group", "day_before", "reaction_day", "day_after", "day_minus_before", "day_minus_after"),
                [name] + text,
            )
        )
    )
pd.DataFrame(rows).to_csv("tableS2_means.csv", index=False)
print("\nTable S2, Panel A\n" + pd.DataFrame(rows).to_string(index=False))
