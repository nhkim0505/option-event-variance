"""Paths, loaders, and definitions shared by all scripts.

Importing this module makes results/ the working directory, so output files are written there.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"  # event calendar and inputs described in data/README.md
RAW = DATA / "raw"  # daily files from the KRX Open API
PROCESSED = DATA / "processed"  # combined KRX files and interest rates
DERIVED = DATA / "derived"  # panels of total variance built from the raw data
RESULTS = ROOT / "results"  # tables, figures, and logs
for folder in (PROCESSED, DERIVED, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
os.chdir(RESULTS)

# Event types
#   NFP  U.S. employment report        SSG  Samsung Electronics earnings guidance
#   CPI  U.S. consumer price index     SSF  Samsung Electronics final results
#   FOMC FOMC decision                 HYX  SK hynix earnings
#   BOK  Bank of Korea decision
EVENT_TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
PRICED = ["NFP", "CPI", "FOMC", "SSG"]  # the four priced types of Section 6.1
NOT_PRICED = ["HYX", "SSF", "BOK"]


def P(name):
    """Path of an input file: results/, data/derived/, data/processed/, or data/."""
    for folder in (RESULTS, DERIVED, PROCESSED, DATA):
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit(f"{name} not found. See README.md for the order of the scripts.")


def load_panel(name="panel_atm"):
    """Panel of total variance by date and expiry."""
    return pd.read_csv(P(name + ".csv.gz"), parse_dates=["date", "expiry"])


def load_index():
    """KOSPI 200 index by date with O, H, L, C (IDX_NM is the KRX field value of the index name)."""
    i = pd.read_csv(P("k200_index.csv.gz"), dtype=str, encoding="utf-8-sig")
    i = i[i.IDX_NM == "코스피 200"].copy()
    i["date"] = pd.to_datetime(i.BAS_DD)
    for col, name in (("OPNPRC_IDX", "O"), ("HGPRC_IDX", "H"), ("LWPRC_IDX", "L"), ("CLSPRC_IDX", "C")):
        i[name] = pd.to_numeric(i[col].str.replace(",", ""))
    return i.sort_values("date").set_index("date")


def overnight_variance(i):
    """Squared overnight gap."""
    return np.log(i.O / i.C.shift()) ** 2


def intraday_variance(i):
    """Garman and Klass (1980) estimator."""
    return 0.5 * np.log(i.H / i.L) ** 2 - (2 * np.log(2) - 1) * np.log(i.C / i.O) ** 2


def realized_variance(i):
    """Realized variance of a trading day, Equation (9)."""
    return np.log(i.O / i.C.shift()) ** 2 + 0.5 * np.log(i.H / i.L) ** 2 - (2 * np.log(2) - 1) * np.log(i.C / i.O) ** 2


def fit_line(n, w, nonnegative=False):
    """Slope a and intercept e of w = a*n + e by least squares.

    The intercept is not restricted. With nonnegative=True, a negative intercept is replaced by the line
    through the origin, which is the least-squares solution under the restriction e >= 0 (Proposition 3).
    """
    n, w = np.asarray(n, float), np.asarray(w, float)
    x = n - n.mean()
    a = (x * w).sum() / (x * x).sum()
    e = w.mean() - a * n.mean()
    if nonnegative and e < 0:
        a, e = (n * w).sum() / (n * n).sum(), 0.0
    return a, e


def load_eves():
    """Event eves and placebo eves written by table5_eve_variance.py."""
    dates = ["reaction_day", "eve_day"]
    return pd.read_csv(P("eve_events.csv"), parse_dates=dates), pd.read_csv(P("eve_placebo.csv"), parse_dates=dates)


def mean_tests(events, placebo, keys, types=None, groups=None, column="k", draws=5000, seed=11):
    """Mean of k on event eves minus the mean of the matched placebo eves, by event type.

    k is winsorized at the 1st and 99th percentiles of the pooled sample. The bootstrap resamples calendar months and
    recomputes the placebo means; p is one-sided (share of draws at or below zero). groups adds pooled event types.
    """
    e, p = events.dropna(subset=[column]).copy(), placebo.dropna(subset=[column]).copy()
    lo, hi = pd.concat([e[column], p[column]]).quantile([0.01, 0.99])
    for d in (e, p):
        d["v"] = d[column].clip(lo, hi)
        d["cell"] = d[list(keys)].astype(str).agg("|".join, axis=1)
        d["month"] = d.reaction_day.dt.strftime("%Y%m")
    e = e[e.cell.isin(p.cell)]
    months = {m: j for j, m in enumerate(sorted(set(e.month) | set(p.month)))}
    cells = {c: j for j, c in enumerate(sorted(e.cell.unique()))}
    p = p[p.cell.isin(cells)]
    M, C = len(months), len(cells)
    W = np.random.default_rng(seed).multinomial(M, np.ones(M) / M, draws).astype(float)
    W = np.vstack([np.ones(M), W])

    def total(d, values):
        t = np.zeros((M, C))
        np.add.at(t, (d.month.map(months), d.cell.map(cells)), values)
        return W @ t

    n_pl = total(p, 1.0)
    with np.errstate(all="ignore"):
        base = total(p, p.v) / n_pl
    base = np.where(n_pl > 0, base, base[0])
    rows = []
    names = [(t, [t]) for t in (EVENT_TYPES if types is None else types)] + list((groups or {}).items())
    for name, members in names:
        a = e[e.event_type.isin(members)]
        if len(a) < 5:
            rows.append(dict(event_type=name, n_mean=len(a), mean=np.nan, lo=np.nan, hi=np.nan, p_mean=np.nan))
            continue
        n = total(a, 1.0)
        with np.errstate(all="ignore"):
            b = (total(a, a.v).sum(1) - (n * base).sum(1)) / n.sum(1)
        lo_, hi_ = np.nanquantile(b[1:], [0.025, 0.975])
        rows.append(dict(event_type=name, n_mean=len(a), mean=b[0], lo=lo_, hi=hi_, p_mean=np.nanmean(b[1:] <= 0)))
    return pd.DataFrame(rows)
