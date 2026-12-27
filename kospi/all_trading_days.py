"""Event variance from all trading days, and eve estimates net of later events (Section S6).

On date t, the total variance of an expiry N trading days ahead is
    w(N) = a_t * (N + c + weekday effects + sum over types of theta_type * number of events before the expiry).
The date-specific rates a_t and the common parameters are estimated by iterated least squares; every observation is
divided by its maturity in both steps. theta is in units of one normal day.
Input : panel_atm.csv.gz, event_calendar.csv, k200_index.csv.gz, eve_events.csv, eve_placebo.csv
Output: all_trading_days.csv
Usage : python all_trading_days.py [draws per seed, default 1250] [simulated samples, default 300]
"""

import sys

import numpy as np
import pandas as pd
from common import P, fit_line, load_eves, load_index, load_panel, realized_variance

TYPES = ["NFP", "FOMC", "CPI", "SSG", "BOK", "HYX", "SSF"]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1250
SIMULATIONS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
index = load_index()
days = index.index
position = {d: k for k, d in enumerate(days)}
weekday = np.array([d.weekday() for d in days])
calendar = pd.read_csv(P("event_calendar.csv"), dtype=str)
calendar = calendar[calendar.reaction_day.notna()]
scheduled = calendar[calendar.scheduled == "1"]
reaction = {
    t: np.sort([position[pd.Timestamp(x)] for x in scheduled[scheduled.event_type == t].reaction_day.unique()])
    for t in TYPES
}

panel = load_panel()
q = panel[(panel.N <= 30) & (panel.date >= "2019-09-20")].copy()
q = q[q.groupby("date").N.transform("nunique") > 1]
q["j"] = q.date.map(position)
N, w, date_id, month = q.N.values.astype(float), q.w.values, pd.factorize(q.j)[0], q.date.dt.strftime("%Y%m").values


def count(positions):
    """Number of the given days after the observation date and up to the expiry."""
    return np.searchsorted(positions, q.j + q.N, "right") - np.searchsorted(positions, q.j, "right")


Z = np.column_stack(
    [count(reaction[t]) for t in TYPES] + [count(np.flatnonzero(weekday == k)) for k in range(1, 5)] + [np.ones(len(q))]
).astype(float)


def estimate(N, w, g, Z, by_maturity=True, iterations=200, tol=1e-6, start=None):
    """Common parameters. With by_maturity=False, the rates a_t are fitted without dividing by maturity."""
    h = 1 / N
    X = Z * h[:, None]
    v = h * h if by_maturity else np.ones(len(N))
    b = np.zeros(Z.shape[1]) if start is None else start.copy()
    n = g.max() + 1
    for _ in range(iterations):
        M = N + Z @ b
        a = np.bincount(g, w * M * v, n) / np.bincount(g, M * M * v, n)
        new = np.linalg.solve(X.T @ X, X.T @ ((w / a[g] - N) * h))
        if np.abs(new - b).max() < tol:
            return new
        b = 0.5 * b + 0.5 * new
    return b


theta = estimate(N, w, date_id, Z)
print("observations %d, dates %d (%s to %s)" % (len(q), date_id.max() + 1, q.date.min().date(), q.date.max().date()))

# ---------------- month-block bootstrap and random event dates ----------------
months = sorted(set(month))
rows_of = {m: np.flatnonzero(month == m) for m in months}
all_event_days = {position[pd.Timestamp(x)] for x in calendar.reaction_day.unique()}
first = q.j.min()
pool = {
    k: np.array([j for j in range(first, len(days)) if j not in all_event_days and weekday[j] == k]) for k in range(5)
}
boot, random_dates = [], {t: [] for t in TYPES}
for seed in (1, 2, 3, 4):
    rng = np.random.default_rng(seed)
    for _ in range(B):
        picks = [rows_of[m] for m in rng.choice(months, len(months))]
        r = np.concatenate(picks)
        g = pd.factorize(pd.Series(date_id[r] + 100000 * np.repeat(np.arange(len(picks)), [len(x) for x in picks])))[0]
        boot.append(estimate(N[r], w[r], g, Z[r], iterations=60, tol=1e-4, start=theta)[:7])
    for _ in range(B // 5):  # dates of one type replaced by days without events on the same weekdays
        for t in TYPES:
            c = np.bincount(weekday[reaction[t][reaction[t] >= first]], minlength=5)
            s = np.sort(
                np.concatenate([rng.choice(pool[k], min(c[k], len(pool[k])), replace=False) for k in range(5) if c[k]])
            )
            random_dates[t].append(estimate(N, w, date_id, np.column_stack([Z, count(s)]), iterations=60, tol=1e-4)[-1])
boot = np.array(boot)
unweighted = estimate(N, w, date_id, Z, by_maturity=False)
rows = []
for i, t in enumerate(TYPES):
    lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
    p5, p95 = np.quantile(random_dates[t], [0.05, 0.95])
    rows.append(
        dict(
            event_type=t,
            theta=theta[i],
            lo=lo,
            hi=hi,
            random_mean=np.mean(random_dates[t]),
            random_p5=p5,
            random_p95=p95,
            rates_not_divided_by_maturity=unweighted[i],
        )
    )
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))

# ---------------- simulation: residuals are drawn by date, keeping the actual dates and maturities ----------------
if SIMULATIONS:
    rng = np.random.default_rng(35)
    M = N + Z @ theta
    a = np.bincount(date_id, w * M / N**2) / np.bincount(date_id, M * M / N**2)
    u = np.log(w / (a[date_id] * M))
    rows_of_date = [np.flatnonzero(date_id == i) for i in range(date_id.max() + 1)]
    size = np.array([len(x) for x in rows_of_date])
    for divide in (True, False):
        rng = np.random.default_rng(35)
        estimates = []
        for _ in range(SIMULATIONS):
            e = np.empty(len(N))
            for s in np.unique(size):
                target = np.flatnonzero(size == s)
                source = rng.choice(target, len(target))
                e[np.concatenate([rows_of_date[i] for i in target])] = np.concatenate(
                    [u[rows_of_date[i]] for i in source]
                )
            estimates.append(estimate(N, a[date_id] * M * np.exp(e), date_id, Z, divide, iterations=80, tol=1e-4)[:7])
        estimates = np.array(estimates)
        name = "sim_divided" if divide else "sim_not_divided"
        table[name + "_mean"], table[name + "_sd"] = estimates.mean(0), estimates.std(0)
    print("\nsimulated means and standard deviations, true values = theta")
    print(table[["event_type", "theta"] + [c for c in table if c.startswith("sim_")]].round(3).to_string(index=False))
table.to_csv("all_trading_days.csv", index=False)

# ---------------- eve estimates net of later events ----------------
curves = {position[d]: (g.N.values.astype(float), g.w.values) for d, g in panel.groupby("date")}
rv = realized_variance(index).values
positive = np.maximum(theta[:7], 0)


def line(x, y):
    """Least-squares line."""
    slope, intercept = fit_line(x, y)
    return (slope, intercept) if slope > 0 else (np.nan, np.nan)


def net_fit(j):
    """a and e on the eve of reaction day j after adding the variance of later events to the maturity."""
    n, v = curves[j - 1]
    m = n <= 30
    n, v = n[m], v[m]
    later = sum(
        k * (np.searchsorted(reaction[t], j - 1 + n, "right") - np.searchsorted(reaction[t], j, "right"))
        for k, t in zip(positive, TYPES)
    )
    return line(n + later, v)


events, placebo = load_eves()
events = events[(events.scheduled == 1) & (events.overlap == 0) & events.event_type.isin(TYPES)].assign(
    type=lambda d: d.event_type
)
D = pd.concat([events, placebo.assign(type="PL")], ignore_index=True)
D = D[D.segment != "A"].copy()
D["cell"] = D.segment + D.wd.astype(str) + "_" + D.gap.astype(str)
j = D.reaction_day.map(position)
D[["a_net", "e_net"]] = [net_fit(x) for x in j]
D["k_net"], D["y_net"] = D.e_net / D.a_net, rv[j] / D.a_net - 1
for c in ("k_net", "y_net"):
    D[c] = D[c].clip(*D[c].quantile([0.01, 0.99]))
    D[c] -= D.cell.map(D[D.type == "PL"].groupby("cell")[c].mean())
D = D.dropna(subset=["k_net"])


def ols(d):
    x = d.k_net - d.k_net.mean()
    return (x @ d.y_net) / (x @ x)


fitted = D.groupby("type").k_net.transform("mean")
fitted = fitted - fitted.mean()
e = D[D.type != "PL"]
print(
    "\nnet of later events: slope for events %.2f, placebo days %.2f, across event types %.2f, premium %.2f"
    % (ols(e), ols(D[D.type == "PL"]), (fitted @ D.y_net) / (fitted @ D.k_net), (e.k_net - e.y_net).mean())
)
