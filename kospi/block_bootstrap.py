"""Sample and tools for the month-block bootstrap (Section 3.7, Table S2, Table S4, Sections S2 and S6).

A draw resamples calendar months. Each observation is weighted by the number of times its month is drawn, and the
placebo means are recomputed with these weights. Winsorizing bounds are those of the original sample.
"""

import numpy as np
import pandas as pd
from common import EVENT_TYPES, P, fit_line, load_eves, load_index, load_panel, realized_variance

panel = load_panel()
curves = dict(tuple(panel.groupby("date")))
index = load_index()
rv = realized_variance(index)
days = list(index.index)
next_day = dict(zip(days[:-1], days[1:]))
previous_day = dict(zip(days[1:], days[:-1]))
calendar = pd.read_csv(P("event_calendar.csv"), dtype=str)
event_days = set(pd.to_datetime(calendar.reaction_day.dropna()))


def fit(curve):
    """Normal-day variance rate a and event variance e of w = a*N + e, by least squares."""
    if curve is None or curve.N.nunique() < 2:
        return np.nan, np.nan
    a, e = fit_line(curve.N, curve.w)
    return (a, e) if a > 0 else (np.nan, np.nan)


def load_sample():
    """Events without overlap and placebo eves in segments B and C.

    k, y            event variance on the eve and realized excess variance on the reaction day
    k_lag           event variance estimated two trading days before the reaction day from maturities that expire on
                    or after the reaction day
    y_before        realized excess variance of the eve, in units of the variance rate estimated with k_lag
    y_after         realized excess variance of the day after the reaction day
    Days before and after are missing if they are reaction days of another event.
    """
    events, placebo = load_eves()
    events = events[(events.scheduled == 1) & (events.overlap == 0) & events.event_type.isin(EVENT_TYPES)]
    events = events[events.segment != "A"].assign(type=lambda d: d.event_type)
    placebo = placebo[placebo.segment != "A"].assign(type="PL")
    D = pd.concat([events, placebo], ignore_index=True)
    D["rv"] = D.reaction_day.map(rv)
    D["y"] = D.rv / D.a - 1
    D["month"] = D.reaction_day.dt.strftime("%Y%m")
    D["cell"] = D.segment + D.wd.astype(str) + "_" + D.gap.astype(str)
    lagged = []
    for eve, reaction in zip(D.eve_day, D.reaction_day):
        c = curves.get(previous_day.get(eve))
        lagged.append(fit(c[(c.expiry >= reaction) & (c.N <= 31)]) if c is not None else (np.nan, np.nan))
    D["a_lag"] = [a for a, e in lagged]
    D["k_lag"] = [e / a for a, e in lagged]
    D["y_before"] = [rv[d] / a - 1 if d not in event_days else np.nan for d, a in zip(D.eve_day, D.a_lag)]
    D["y_after"] = [
        rv[next_day[d]] / a - 1 if d in next_day and next_day[d] not in event_days else np.nan
        for d, a in zip(D.reaction_day, D.a)
    ]
    return D


def prepare(D, columns, winsorize=True, keep=None):
    """Drop missing values, winsorize, and keep the cells that contain placebo eves."""
    d = D.dropna(subset=columns).copy()
    if winsorize:
        for c in columns:
            d[c] = d[c].clip(*d[c].quantile([0.01, 0.99]))
    d = d[d.cell.isin(d[d.type == "PL"].cell)].reset_index(drop=True)
    if keep is not None:
        d = d[(d.type == "PL") | keep(d)].reset_index(drop=True)
    d["cell_id"] = pd.factorize(d.cell)[0]
    d["type_id"] = pd.factorize(d.type)[0]
    d["month_id"] = pd.factorize(d.month)[0]
    return d


def draws(d, rng, B=5000):
    """Weights of the original sample, followed by the weights of B bootstrap samples."""
    m = d.month_id.max() + 1
    yield np.ones(len(d))
    for _ in range(B):
        yield np.bincount(rng.integers(0, m, m), minlength=m)[d.month_id.values].astype(float)


def is_placebo(d):
    return (d.type == "PL").values.astype(float)


def net_of_placebo(values, w, d):
    """Subtract the weighted placebo mean of the cell; missing if no placebo eve of the cell is drawn."""
    n = d.cell_id.max() + 1
    pl = is_placebo(d)
    total = np.bincount(d.cell_id, w * pl, n)
    with np.errstate(all="ignore"):
        return values - (np.bincount(d.cell_id, w * pl * values, n) / total)[d.cell_id.values]


def slope(x, y, w):
    """Weighted least-squares slope."""
    m = w > 0
    x, y, w = x[m], y[m], w[m]
    X = x - np.average(x, weights=w)
    return (w * X * y).sum() / (w * X * x).sum()


def slope_across_types(x, y, w, t):
    """Two-stage least-squares slope with indicators for the event types as instruments."""
    m = w > 0
    x, y, w, t = x[m], y[m], w[m], t[m]
    n = t.max() + 1
    with np.errstate(all="ignore"):
        X = (np.bincount(t, w * x, n) / np.bincount(t, w, n))[t]
    X = X - np.average(X, weights=w)
    return (w * X * y).sum() / (w * X * x).sum()


def ci(b):
    """95% interval as text."""
    return "[%.2f, %.2f]" % tuple(np.nanquantile(b, [0.025, 0.975]))
