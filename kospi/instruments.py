"""Instrumenting k with its value one day earlier (Sections S2 and S9).

k is re-estimated on the trading day before the eve from maturities that expire on or after the reaction day and used
as an instrument for the eve estimate, which removes errors that are unrelated across days.
 - realized on implied excess variance
 - change in implied volatility on its theoretical value, controlling for realized excess variance
Heteroskedasticity-robust (HC1) standard errors, segments B+C, events without overlap.
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, iv_change_events.csv, k200_index.csv.gz
Output: instruments.csv
"""

import numpy as np
import pandas as pd
from common import P, fit_line, load_eves, load_index, load_panel, realized_variance
from scipy import stats

TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
KEYS = ["segment", "wd", "gap"]
panel = load_panel()
bd = {d: g for d, g in panel.groupby("date")}
cal = sorted(bd)
prev = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

i = load_index()
rvh = realized_variance(i)


def fit_lag(eve, react, nmax=31):
    d = prev.get(eve)
    if d is None:
        return np.nan
    g = bd[d]
    g = g[(g.expiry >= react) & (g.N <= nmax)]
    if g.N.nunique() < 2:
        return np.nan
    a, e = fit_line(g.N, g.w)
    return e / a if a > 0 else np.nan


ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.segment.isin(["B", "C"]) & ev.event_type.isin(TYPES)].copy()
pl = pl[pl.segment.isin(["B", "C"])].copy()
cr = pd.read_csv(P("iv_change_events.csv"), parse_dates=["reaction_day", "eve_day"])[
    ["event_type", "reaction_day", "N_c", "dlogiv"]
]
for d in (ev, pl):
    d["k_lag"] = [fit_lag(a, b) for a, b in zip(d.eve_day, d.reaction_day)]
    d["y"] = d.reaction_day.map(rvh) / d.a - 1
ev = ev.dropna(subset=["k_lag", "y"])
pl = pl.dropna(subset=["k_lag", "y"])
for c in ("k", "k_lag", "y"):
    lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
    ev[c] = ev[c].clip(lo, hi)
    pl[c] = pl[c].clip(lo, hi)
base = pl.groupby(KEYS)[["k", "k_lag", "y"]].mean()
ev = ev.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["k_pl"])
ev["kx"] = ev.k - ev.k_pl
ev["kx_lag"] = ev.k_lag - ev.k_lag_pl
ev["yx"] = ev.y - ev.y_pl


def iv_fit(y, x, z, w=None):
    """just-identified 2SLS with intercept (+ optional exogenous controls w). returns beta, se for x and first-stage F."""
    n = len(y)
    X = np.column_stack([np.ones(n), x] + ([w] if w is not None else []))
    Z = np.column_stack([np.ones(n), z] + ([w] if w is not None else []))
    b = np.linalg.solve(Z.T @ X, Z.T @ y)
    u = y - X @ b
    A = np.linalg.inv(Z.T @ X)
    V = A @ ((Z * u[:, None] ** 2).T @ Z) @ A.T * n / (n - X.shape[1])
    # first stage
    Zf = Z
    bf = np.linalg.lstsq(Zf, x, rcond=None)[0]
    uf = x - Zf @ bf
    Af = np.linalg.inv(Zf.T @ Zf)
    Vf = Af @ ((Zf * uf[:, None] ** 2).T @ Zf) @ Af * n / (n - Zf.shape[1])
    F = bf[1] ** 2 / Vf[1, 1]
    return b[1], np.sqrt(V[1, 1]), F


def ols_fit(y, x, w=None):
    n = len(y)
    X = np.column_stack([np.ones(n), x] + ([w] if w is not None else []))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    A = np.linalg.inv(X.T @ X)
    V = A @ ((X * u[:, None] ** 2).T @ X) @ A * n / (n - X.shape[1])
    return b[1], np.sqrt(V[1, 1])


rows = []
# realized on implied excess variance
for t, d in [("ALL", ev)] + [(t, ev[ev.event_type == t]) for t in TYPES]:
    if len(d) < 15:
        continue
    bo, so = ols_fit(d.yx.values, d.kx.values)
    bi, si, F = iv_fit(d.yx.values, d.kx.values, d.kx_lag.values)
    lam = np.cov(d.kx, d.kx_lag)[0, 1] / d.kx.var()
    rows.append(
        dict(
            exp="realized on implied",
            event_type=t,
            n=len(d),
            corr_k_klag=np.corrcoef(d.k, d.k_lag)[0, 1],
            reliability=lam,
            ols=bo,
            ols_se=so,
            iv=bi,
            iv_se=si,
            first_F=F,
            iv_p_eq0=2 * stats.norm.sf(abs(bi / si)),
            iv_p_eq1=2 * stats.norm.sf(abs((bi - 1) / si)),
        )
    )

# implied volatility
e3 = ev.merge(cr, on=["event_type", "reaction_day"], how="inner")
pl3 = pl.copy()


def crush(eve, react):
    g0, g1 = bd.get(eve), bd.get(react)
    if g0 is None or g1 is None:
        return (np.nan, np.nan)
    g0 = g0[(g0.N >= 2) & (g0.expiry.isin(g1.expiry))].sort_values("N")
    if g0.empty:
        return (np.nan, np.nan)
    x = g0.iloc[0]
    y = g1[g1.expiry == x.expiry].iloc[0]
    return (x.N, 0.5 * np.log((y.w / y.N) / (x.w / x.N)))


pl3[["N_c", "dlogiv"]] = pd.DataFrame([crush(a, b) for a, b in zip(pl3.eve_day, pl3.reaction_day)], index=pl3.index)
pl3 = pl3.dropna(subset=["dlogiv"])
for d in (e3, pl3):
    d["pred"] = -0.5 * np.log1p((d.k / d.N_c).clip(lower=-0.9))
    d["pred_lag"] = -0.5 * np.log1p((d.k_lag / d.N_c).clip(lower=-0.9))
K3 = KEYS + ["N_c"]
b3 = pl3.groupby(K3)[["dlogiv", "pred", "pred_lag", "y"]].mean()
e3 = e3.join(b3, on=K3, rsuffix="_p3").dropna(subset=["dlogiv_p3"])
e3["dx"] = e3.dlogiv - e3.dlogiv_p3
e3["px"] = e3.pred - e3.pred_p3
e3["px_lag"] = e3.pred_lag - e3.pred_lag_p3
e3["yx3"] = e3.y - e3.y_p3
for t, d in [("ALL", e3)] + [(t, e3[e3.event_type == t]) for t in TYPES]:
    if len(d) < 15:
        continue
    bo, so = ols_fit(d.dx.values, d.px.values, d.yx3.values)
    bi, si, F = iv_fit(d.dx.values, d.px.values, d.px_lag.values, d.yx3.values)
    rows.append(
        dict(
            exp="IV change on theory",
            event_type=t,
            n=len(d),
            corr_k_klag=np.corrcoef(d.pred, d.pred_lag)[0, 1],
            reliability=np.cov(d.px, d.px_lag)[0, 1] / d.px.var(),
            ols=bo,
            ols_se=so,
            iv=bi,
            iv_se=si,
            first_F=F,
            iv_p_eq0=2 * stats.norm.sf(abs(bi / si)),
            iv_p_eq1=2 * stats.norm.sf(abs((bi - 1) / si)),
        )
    )
res = pd.DataFrame(rows)
res.to_csv("instruments.csv", index=False)
pd.set_option("display.width", 250)
print("Sample: %d events, %d placebo eves; implied volatility: %d events" % (len(ev), len(pl), len(e3)))
print(res.round(3).to_string(index=False))
