"""The event variance premium under three measures, with and without winsorizing (Table 7, Section 6.4).

1) The fitted intercept
2) The fitted intercept after the estimated variance of later events is removed (Section S6)
3) The direct measure of Equation (8): the total variance of the option that expires on the reaction day
Confidence intervals are from a bootstrap over calendar months that recomputes the placebo means.
Input : eve_events.csv, eve_placebo.csv, all_trading_days.csv, panel_atm.csv.gz, k200_index.csv.gz, event_calendar.csv
Output: table7.csv
"""

import numpy as np
import pandas as pd
from common import EVENT_TYPES, PRICED, P, fit_line, load_eves, load_index, load_panel, realized_variance

KEYS = ["segment", "wd", "gap"]
B = 5000
index = load_index()
rv = realized_variance(index)
days = list(index.index)
position = {d: j for j, d in enumerate(days)}
panel = load_panel()
curves = {d: g.sort_values("N") for d, g in panel[panel.N <= 30].groupby("date")}
events, placebo = load_eves()
events = events[(events.scheduled == 1) & (events.overlap == 0) & events.event_type.isin(EVENT_TYPES)]
D = pd.concat([events, placebo.assign(event_type="PL")], ignore_index=True)
D = D[D.segment != "A"].reset_index(drop=True)
D["rv"] = D.reaction_day.map(rv)
D["month"] = pd.factorize(D.reaction_day.dt.strftime("%Y%m"))[0]
D["cell"] = D[KEYS].astype(str).agg("|".join, axis=1)

# variance of later events by trading day (estimates of Section S6; negative estimates are set to zero)
theta = pd.read_csv(P("all_trading_days.csv")).set_index("event_type").theta.clip(lower=0)
calendar = pd.read_csv(P("event_calendar.csv"), parse_dates=["reaction_day"])
later = np.zeros(len(days) + 60)
for r in calendar[calendar.scheduled == 1].itertuples():
    if r.reaction_day in position:
        later[position[r.reaction_day]] += theta.get(r.event_type, 0)
later = np.r_[0, np.cumsum(later)]


def estimate(eve, net=False):
    g = curves[eve]
    n, w = g.N.values.astype(float), g.w.values
    if net:  # each later event counts as additional normal days
        j = position[eve]
        n = n + later[np.minimum(j + 1 + g.N.values, len(later) - 1)] - later[j + 2]
    return fit_line(n, w)


def excess(k, y, winsorize):
    """Point estimates and bootstrap draws of implied and realized excess variance for all events and the priced types."""
    d = D.assign(k=k, y=y).dropna(subset=["k", "y"])
    if winsorize:
        for c in "ky":
            d[c] = d[c].clip(*d[c].quantile([0.01, 0.99]))
    d = d[d.cell.isin(d[d.event_type == "PL"].cell)]
    cell, month = pd.factorize(d.cell)[0], d.month.values
    pl, V = (d.event_type == "PL").values, d[["k", "y"]].values
    M, C = D.month.max() + 1, cell.max() + 1
    W = np.random.default_rng(5).multinomial(M, np.ones(M) / M, B).astype(float)
    W = np.vstack([np.ones(M), W])

    def table(mask, values):
        t = np.zeros((M, C))
        np.add.at(t, (month[mask], cell[mask]), values[mask])
        return W @ t

    one = np.ones(len(d))
    n_pl = table(pl, one)
    out = {}
    groups = [("all events", ~pl), ("four priced types", d.event_type.isin(PRICED).values)]
    for label, mask in groups + [(t, (d.event_type == t).values) for t in EVENT_TYPES]:
        if mask.sum() < 5:
            continue
        n = table(mask, one)
        res = []
        for v in V.T:
            with np.errstate(all="ignore"):
                base = table(pl, v) / n_pl
            base = np.where(n_pl > 0, base, base[0])
            with np.errstate(all="ignore"):
                res.append((table(mask, v).sum(1) - (n * base).sum(1)) / n.sum(1))
        out[label] = (int(mask.sum()), *res)
    return out


def rows(name, k, y):
    for winsorize in (True, False):
        for label, (n, k_, y_) in excess(k, y, winsorize).items():
            p = k_ - y_
            q = lambda v: "[%.2f, %.2f]" % tuple(np.nanquantile(v[1:], [0.025, 0.975]))
            yield dict(
                measure=name, winsorized=winsorize, sample=label, n=n, implied=k_[0], implied_ci=q(k_), realized=y_[0],
                realized_ci=q(y_), premium=p[0], premium_ci=q(p), premium_se=np.nanstd(p[1:]),
            )  # fmt: skip


out = []
for name, net in (("unrestricted intercept", False), ("unrestricted intercept, net of later events", True)):
    a, e = np.array([estimate(d, net) for d in D.eve_day]).T
    a = np.where(a > 0, a, np.nan)
    out += rows(name, e / a, D.rv / a - 1)
    if name == "unrestricted intercept":
        neg = e < 0
        for lab, m in (("placebo eves", D.event_type == "PL"), ("event eves", D.event_type != "PL")):
            print("Share of negative intercepts, %s: %.2f" % (lab, neg[m].mean()))

one_day, rate = [], []
for d in D.eve_day:
    g = curves[d]
    ok = g.N.iloc[0] == 1 and len(g) > 1 and g.w.iloc[-1] > g.w.iloc[0]
    one_day.append(g.w.iloc[0] if ok else np.nan)
    rate.append((g.w.iloc[-1] - g.w.iloc[0]) / (g.N.iloc[-1] - 1) if ok else np.nan)
one_day, rate = np.array(one_day), np.array(rate)
out += rows("option expiring on the reaction day", one_day / rate - 1, D.rv / rate - 1)
out = pd.DataFrame(out)
out.to_csv("table7.csv", index=False)
pd.set_option("display.width", 220)
print(out.round(3).to_string(index=False))
