"""Realized variance around the event (Table S2, Panel B), regressions of Section S2, and the event variance after the
event (Table S4).

Confidence intervals come from the month-block bootstrap in block_bootstrap.py. The sections share one random-number
generator, so the order of the sections matters for exact replication.
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz, event_calendar.csv
Output: tableS2_slopes.csv, tableS4.csv
"""

import numpy as np
import pandas as pd
from block_bootstrap import (
    ci,
    curves,
    days,
    draws,
    fit,
    is_placebo,
    load_sample,
    net_of_placebo,
    prepare,
    rv,
    slope,
    slope_across_types,
)
from common import EVENT_TYPES, PRICED

rng = np.random.default_rng(20261222)
D = load_sample()


def excess(d, x, y, w):
    """x and y net of the placebo means; weights are set to zero where a cell has no placebo eve in the draw."""
    X, Y = net_of_placebo(d[x].values, w, d), net_of_placebo(d[y].values, w, d)
    w = np.where(np.isfinite(X) & np.isfinite(Y), w, 0)
    return np.nan_to_num(X), np.nan_to_num(Y), w


# ---------------- slopes of realized on implied excess variance by day (Table S2, Panel B) ----------------
print("[1] Slope of realized on implied excess variance")
WINDOWS = (
    ("day before the event", "k_lag", "y_before"),
    ("reaction day", "k", "y"),
    ("day after the event", "k", "y_after"),
    ("reaction day, k estimated one day earlier", "k_lag", "y"),
)
rows = []
for label, x, y in WINDOWS:
    d = prepare(D, [x, y])
    pl = is_placebo(d)
    R = []
    for w in draws(d, rng):
        X, Y, w = excess(d, x, y, w)
        R.append((slope(X, Y, w * (1 - pl)), slope(X, Y, w * pl), slope_across_types(X, Y, w, d.type_id.values)))
    R = np.array(R)
    row = dict(window=label, n_event=int((1 - pl).sum()), n_placebo=int(pl.sum()))
    for j, name in enumerate(("events", "placebo", "across_types")):
        row[name], row[name + "_ci"] = round(R[0, j], 3), ci(R[1:, j])
    row["events_minus_placebo"] = round(R[0, 0] - R[0, 1], 3)
    row["events_minus_placebo_ci"] = ci(R[1:, 0] - R[1:, 1])
    rows.append(row)
pd.DataFrame(rows).to_csv("tableS2_slopes.csv", index=False)
print(pd.DataFrame(rows).T.to_string(header=False))

# Differences between days in the slope across types, drawing the same months for the three windows
samples = {q: prepare(D, list(q)) for q in (("k_lag", "y_before"), ("k", "y"), ("k", "y_after"))}
months = sorted(D.month.unique())
G = []
for b in range(3001):
    counts = (
        np.ones(len(months))
        if b == 0
        else np.bincount(rng.integers(0, len(months), len(months)), minlength=len(months))
    )
    weight = pd.Series(counts.astype(float), index=months)
    G.append(
        [
            slope_across_types(*excess(d, x, y, weight[d.month].values), d.type_id.values)
            for (x, y), d in samples.items()
        ]
    )
G = np.array(G)
print("    slope across types: reaction day - day before %.2f %s" % (G[0, 1] - G[0, 0], ci(G[1:, 1] - G[1:, 0])))
print("    slope across types: reaction day - day after  %.2f %s" % (G[0, 1] - G[0, 2], ci(G[1:, 1] - G[1:, 2])))

# ---------------- slope across types without one type or one year; first stage and jackknife (Section S2) ----------------
print("[2] Slope across event types")
d = prepare(D, ["k", "y"])
one = np.ones(len(d))
X, Y, _ = excess(d, "k", "y", one)
t = d.type_id.values
year = d.reaction_day.dt.year.values
print(
    "    without one type:", {q: round(float(slope_across_types(X, Y, one * (d.type != q), t)), 2) for q in EVENT_TYPES}
)
print(
    "    without one year:",
    {int(q): round(float(slope_across_types(X, Y, one * (year != q), t)), 2) for q in np.unique(year)},
)
z = pd.DataFrame(dict(type=d.type, x=X, y=Y))
g = z.groupby("type").x.agg(["size", "mean"])
within = z.x - z.groupby("type").x.transform("mean")
F = ((g["size"] * (g["mean"] - z.x.mean()) ** 2).sum() / 7) / ((within**2).sum() / (len(z) - 8))
total, size = z.groupby("type").x.transform("sum"), z.groupby("type").x.transform("size")
leave_out = (total - z.x) / (size - 1)
leave_out = leave_out - leave_out.mean()
print(
    "    first-stage F %.1f, jackknife instrumental-variable estimate %.2f" % (F, (leave_out @ z.y) / (leave_out @ z.x))
)

# ---------------- alternative regressions (Section S2) ----------------
print("[3] Alternative regressions")


def regression(label, d, y, xs, within_cells, names):
    """Weighted regression with cell effects or an intercept, 2,000 draws."""
    cell = d.cell_id.values
    n = cell.max() + 1

    def demean(v, w):
        total = np.bincount(cell, w, n)
        return v - np.divide(np.bincount(cell, w * v, n), total, out=np.zeros(n), where=total > 0)[cell]

    R = []
    for w in draws(d, rng, 2000):
        Z = [demean(d[x].values, w) if within_cells else d[x].values for x in xs]
        if not within_cells:
            Z.append(np.ones(len(d)))
        v = demean(d[y].values, w) if within_cells else d[y].values
        m = w > 0
        s = np.sqrt(w[m])
        R.append(np.linalg.lstsq(np.column_stack(Z)[m] * s[:, None], v[m] * s, rcond=None)[0][: len(xs)])
    R = np.array(R)
    print("    " + label + ":", ", ".join("%s %.2f %s" % (names[j], R[0, j], ci(R[1:, j])) for j in range(len(xs))))
    return R


# Scale of the variables in the specification of Johannes et al. (2026): median variance rate over the previous 22 days
rate = pd.Series({day: fit(c[c.N <= 30])[0] for day, c in curves.items()}).reindex(days)
D["scale"] = D.eve_day.map(rate.shift(1).rolling(22, min_periods=10).median())
D["rv_s"], D["a_s"], D["e_s"] = D.rv / D.scale, D.a / D.scale, D.e / D.scale
d = prepare(D, ["rv_s", "a_s", "e_s"])
d["e_event"], d["e_placebo"] = d.e_s * (d.type != "PL"), d.e_s * (d.type == "PL")
regression("Johannes et al., zero on placebo days", d, "rv_s", ["a_s", "e_event"], True, ["a", "e (events)"])
R = regression(
    "with the placebo intercept", d, "rv_s", ["a_s", "e_event", "e_placebo"], True, ["a", "e (events)", "e (placebo)"]
)
print("        difference %.2f %s" % (R[0, 1] - R[0, 2], ci(R[1:, 1] - R[1:, 2])))
D["log_a"], D["log_rv22"] = np.log(D.a), np.log(D.eve_day.map(rv.rolling(22).mean()))
d = prepare(D, ["k", "y", "log_a", "log_rv22"])
d = d[d.type != "PL"].reset_index(drop=True)
d["month_id"] = pd.factorize(d.month)[0]
regression("Dubinsky et al., k only", d, "y", ["k"], False, ["k"])
regression("Dubinsky et al., with volatility", d, "y", ["k", "log_a", "log_rv22"], False, ["k", "log a", "log RV22"])

d = prepare(D, ["k", "y", "k_lag"])
pl = is_placebo(d)
R = []
for w in draws(d, rng, 3000):
    X, Y, Z = (net_of_placebo(d[q].values, w, d) for q in ("k", "y", "k_lag"))
    w = np.where(np.isfinite(X), w, 0)
    X, Y, Z = map(np.nan_to_num, (X, Y, Z))
    estimate = []
    for u in (w * (1 - pl), w * pl):
        z = Z - np.average(Z, weights=u)
        estimate.append((u * z * Y).sum() / (u * z * X).sum())
    R.append(estimate)
R = np.array(R)
print(
    "    k instrumented by its previous-day value: events %.2f %s (n=%d), placebo %.2f %s (n=%d)"
    % (R[0, 0], ci(R[1:, 0]), (1 - pl).sum(), R[0, 1], ci(R[1:, 1]), pl.sum())
)

# ---------------- cross-check of Table 6 and block intervals of the premium (Section 6.4) ----------------
print("[4] Means by event type, resampling events only (cross-check of Table 6)")
d = prepare(D, ["k", "y"])
one = np.ones(len(d))
d["kx"], d["yx"] = net_of_placebo(d.k.values, one, d), net_of_placebo(d.y.values, one, d)
e = d[d.type != "PL"]
for q in ["FOMC", "NFP", "CPI", "SSG", "HYX", "SSF", "BOK", "ALL"]:
    s = e if q == "ALL" else e[e.type == q]
    J = rng.integers(0, len(s), (10000, len(s)))
    text = ["%.2f %s" % (v.mean(), ci(v[J].mean(1))) for v in (s.kx.values, s.yx.values, (s.kx - s.yx).values)]
    print("    %-5s n=%3d implied %s realized %s premium %s" % (q, len(s), *text))


def premium(winsorize, drop=0):
    """Premium with block intervals, optionally without the placebo eves with the largest k."""
    source = D.drop(D[D.type == "PL"].nlargest(drop, "k").index) if drop else D
    d = prepare(source, ["k", "y"], winsorize)
    pl = is_placebo(d)
    R = []
    for w in draws(d, rng, 3000):
        z = net_of_placebo(d.k.values, w, d) - net_of_placebo(d.y.values, w, d)
        m = np.isfinite(z) & (pl == 0)
        R.append(np.average(z[m], weights=w[m]))
    return "%.2f %s" % (R[0], ci(R[1:]))


print("    premium, block bootstrap: winsorized", premium(True))
print("    premium, block bootstrap: not winsorized", premium(False))
print("    premium, block bootstrap: not winsorized, without the two largest placebo eves", premium(False, 2))

# ---------------- event variance after the event (Table S4) ----------------
print("[5] Event variance on the eve and after the event, same expiries")


def eve_and_after(r):
    """k on the eve and at the close of the reaction day from the expiries that survive the reaction day."""
    a, b = curves.get(r.eve_day), curves.get(r.reaction_day)
    if a is None or b is None:
        return np.nan, np.nan
    a = a[(a.N <= 31) & (a.expiry > r.reaction_day) & a.expiry.isin(b.expiry)]
    b = b[b.expiry.isin(a.expiry)]
    (a0, e0), (a1, e1) = fit(a), fit(b)
    return e0 / a0, e1 / a1


D[["k_eve", "k_after"]] = [eve_and_after(r) for r in D.itertuples()]
d = prepare(D, ["k_eve", "k_after", "y"])
pl = is_placebo(d)
TYPES = ["NFP", "SSG", "CPI", "FOMC", "HYX", "SSF", "BOK"]
members = [(d.type == q).values for q in TYPES] + [d.type.isin(PRICED).values]
NAMES = TYPES + ["Four priced types"]
R, S = [], []
for w in draws(d, rng, 3000):
    before, after, y = (net_of_placebo(d[q].values, w, d) for q in ("k_eve", "k_after", "y"))
    w = np.where(np.isfinite(before), w, 0)
    before, after, y = map(np.nan_to_num, (before, after, y))
    effect = slope(y, after, w * pl)  # effect of realized variance on k at the close, from placebo days
    S.append((slope(before, after, w * pl), effect))
    R.append(
        [
            [
                np.average(v[m], weights=w[m]) if w[m].sum() else np.nan
                for v in (before, after, after - effect * y, before - after, y)
            ]
            for m in members
        ]
    )
R, S = np.array(R), np.array(S)
out = [
    dict(
        event_type=q,
        n=int(members[j].sum()),
        eve=round(R[0, j, 0], 2),
        eve_ci=ci(R[1:, j, 0]),
        after=round(R[0, j, 1], 2),
        after_ci=ci(R[1:, j, 1]),
        after_net=round(R[0, j, 2], 2),
        after_net_ci=ci(R[1:, j, 2]),
        change=round(R[0, j, 3], 2),
        change_ci=ci(R[1:, j, 3]),
        realized=round(R[0, j, 4], 2),
        change_minus_realized=round(R[0, j, 3] - R[0, j, 4], 2),
        change_minus_realized_ci=ci(R[1:, j, 3] - R[1:, j, 4]),
    )
    for j, q in enumerate(NAMES)
]
pd.DataFrame(out).to_csv("tableS4.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))
print(
    "    placebo days: persistence of k %.2f %s, effect of realized variance on k %.2f %s (n=%d)"
    % (S[0, 0], ci(S[1:, 0]), S[0, 1], ci(S[1:, 1]), pl.sum())
)

# ---------------- reaction-day slopes without winsorizing (Section 6.2) ----------------
print("[6] Reaction-day slopes without winsorizing")
for label, keep in (("all days", None), ("without 5 August 2024", lambda d: d.reaction_day != "2024-08-05")):
    d = prepare(D, ["k", "y"], winsorize=False, keep=keep)
    pl = is_placebo(d)
    R = []
    for w in draws(d, rng):
        X, Y, w = excess(d, "k", "y", w)
        R.append((slope(X, Y, w * (1 - pl)), slope(X, Y, w * pl)))
    R = np.array(R)
    values = (R[0, 0], ci(R[1:, 0]), R[0, 1], ci(R[1:, 1]), R[0, 0] - R[0, 1], ci(R[1:, 0] - R[1:, 1]))
    print("    %-22s events %.2f %s, placebo %.2f %s, difference %.2f %s" % ((label,) + values))
