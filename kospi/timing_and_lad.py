"""When events enter option prices, instruments from earlier days, and median-regression fits (Sections S2, S3).

1) k is estimated on each of the six days L = 0 (eve) to 5 before the reaction day, using maturities that expire on or
   after the reaction day. Observations with another scheduled event between that day and the reaction day are dropped.
   Reported: excess over placebo eves by lag, and 2SLS slopes of realized on implied excess with the lag-L estimate as
   the instrument
2) w = a*N + e fitted by least absolute deviations instead of least squares
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, event_calendar.csv, k200_index.csv.gz
Output: timing.csv, timing_iv.csv, lad.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, fit_line, load_eves, load_index, load_panel, realized_variance
from scipy import stats
from scipy.optimize import linprog

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
EARN = ["SSG", "SSF", "HYX"]
TYPES = US + ["BOK"] + EARN
GRP = {**{t: "U.S. releases" for t in US}, "BOK": "BOK", **{t: "earnings" for t in EARN}}
NMAX = {"A": 45, "B": 30, "C": 30}
LAGS = range(0, 6)
rng = np.random.default_rng(0)

panel = load_panel()
bd = {d: g for d, g in panel.groupby("date")}
i = load_index()
cal = list(i.index)
pos = {d: k for k, d in enumerate(cal)}
rvh = realized_variance(i)
ret = np.log(i.C / i.C.shift())
rv5 = (ret**2).rolling(5).mean() * 252

ec = pd.read_csv(P("event_calendar.csv"), dtype=str)
ec = ec[ec.reaction_day.notna() & (ec.scheduled == "1")]
ev_days = np.array(sorted(pd.to_datetime(ec.reaction_day).unique()), dtype="datetime64[ns]")


def other_event_between(d0, react):
    """Is there a scheduled reaction day x with d0 < x < react?"""
    lo = np.searchsorted(ev_days, np.datetime64(d0), side="right")
    hi = np.searchsorted(ev_days, np.datetime64(react), side="left")
    return hi > lo


def lad(X, y):
    n, p = X.shape
    c = np.r_[np.zeros(p), np.ones(2 * n)]
    A = np.hstack([X, np.eye(n), -np.eye(n)])
    r = linprog(c, A_eq=A, b_eq=y, bounds=[(0, None), (None, None)] + [(0, None)] * (2 * n), method="highs")
    return r.x[:p] if r.success else None


def fit(d, nmax, min_exp=None, method="ols", prods=None):
    g = bd.get(d)
    if g is None:
        return None
    g = g[g.N <= nmax]
    if prods is not None:
        g = g[g["prod"].isin(prods)]
    if min_exp is not None:
        g = g[g.expiry >= min_exp]
    if g.N.nunique() < 2:
        return None
    X = np.column_stack([g.N.values.astype(float), np.ones(len(g))])
    if method == "ols":
        a, e = fit_line(g.N, g.w)
    else:
        b = lad(X, g.w.values)
        if b is None:
            return None
        a, e = b
    if a <= 0:
        return None
    return a, e, len(g)


def winsor(ev, pl, cols):
    for c in cols:
        lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
        ev[c] = ev[c].clip(lo, hi)
        pl[c] = pl[c].clip(lo, hi)


def boot_mean(x, B=5000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


def iv2sls(y, x, z):
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    Z = np.column_stack([np.ones(n), z])
    b = np.linalg.solve(Z.T @ X, Z.T @ y)
    u = y - X @ b
    A = np.linalg.inv(Z.T @ X)
    V = A @ ((Z * u[:, None] ** 2).T @ Z) @ A.T * n / (n - 2)
    bf = np.linalg.lstsq(Z, x, rcond=None)[0]
    uf = x - Z @ bf
    Af = np.linalg.inv(Z.T @ Z)
    Vf = Af @ ((Z * uf[:, None] ** 2).T @ Z) @ Af * n / (n - 2)
    return b[1], np.sqrt(V[1, 1]), bf[1] ** 2 / Vf[1, 1]


ev0, pl0 = load_eves()
ev0 = ev0[(ev0.scheduled == 1) & (ev0.overlap == 0) & ev0.event_type.isin(TYPES)].copy()
ev0["grp"] = ev0.event_type.map(GRP)
for d in (ev0, pl0):
    d["y"] = d.reaction_day.map(rvh) / d.a - 1
    d["liv"] = np.nan
pd.set_option("display.width", 250)

# =====================================================================================
# 1) timing
# =====================================================================================
print("=" * 30, "[1] Timing", "=" * 30)


def lag_ks(df):
    out = {L: [] for L in LAGS}
    for eve, react, sg in zip(df.eve_day, df.reaction_day, df.segment):
        p0 = pos.get(eve)
        for L in LAGS:
            if p0 is None or p0 - L < 0:
                out[L].append(np.nan)
                continue
            d = cal[p0 - L]
            if L > 0 and other_event_between(d, react):
                out[L].append(np.nan)
                continue
            f = fit(d, NMAX[sg] + L, min_exp=react)
            out[L].append(f[1] / f[0] if f else np.nan)
    for L in LAGS:
        df[f"k{L}"] = out[L]


lag_ks(ev0)
lag_ks(pl0)
kc = [f"k{L}" for L in LAGS]
e9, p9 = ev0.dropna(subset=["y"]).copy(), pl0.dropna(subset=["y"]).copy()
winsor(e9, p9, kc + ["y"])
base = p9.groupby(KEYS)[kc + ["y"]].mean()
e9 = e9.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["y_pl"])
for L in LAGS:
    e9[f"kx{L}"] = e9[f"k{L}"] - e9[f"k{L}_pl"]
e9["yx"] = e9.y - e9.y_pl

rows = []
for segs, slab in ((["B", "C"], "B+C"), (["A"], "A")):
    s = e9[e9.segment.isin(segs)]
    for g in ["ALL", "U.S. releases", "BOK", "earnings"]:
        d = s if g == "ALL" else s[s.grp == g]
        for L in LAGS:
            m, lo, hi = boot_mean(d[f"kx{L}"])
            rows.append(
                dict(
                    segment=slab,
                    group=g,
                    lag=L,
                    n=d[f"kx{L}"].notna().sum(),
                    k_event=d[f"k{L}"].mean(),
                    k_placebo=d[f"k{L}_pl"].mean(),
                    excess=m,
                    lo=lo,
                    hi=hi,
                )
            )
t9 = pd.DataFrame(rows)
t9.to_csv("timing.csv", index=False)
print(t9.pivot_table(index=["segment", "group"], columns="lag", values="excess").round(3).to_string())
cs = e9[e9.segment.isin(["B", "C"])].dropna(subset=["kx0", "kx1", "kx2", "kx3"])
rows = []
for g in ["ALL", "U.S. releases", "BOK", "earnings"]:
    d = cs if g == "ALL" else cs[cs.grp == g]
    for L in range(4):
        m, lo, hi = boot_mean(d[f"kx{L}"])
        rows.append(
            dict(
                segment="B+C fixed sample (all of L = 0 to 3)",
                group=g,
                lag=L,
                n=len(d),
                k_event=d[f"k{L}"].mean(),
                k_placebo=d[f"k{L}_pl"].mean(),
                excess=m,
                lo=lo,
                hi=hi,
                excess_median=d[f"kx{L}"].median(),
            )
        )
t9 = pd.concat([t9, pd.DataFrame(rows)], ignore_index=True)
t9.to_csv("timing.csv", index=False)
print("\nFixed sample (B+C, all of L = 0 to 3, %d events): mean [95%% CI]" % len(cs))
print(pd.DataFrame(rows)[["group", "lag", "n", "excess", "lo", "hi", "excess_median"]].round(3).to_string(index=False))
print("\nObservations by lag (B+C):", t9[(t9.segment == "B+C") & (t9.group == "ALL")].n.tolist())

rows = []
for segs, slab in ((["B", "C"], "B+C"), (["A", "B", "C"], "Full sample")):
    s = e9[e9.segment.isin(segs)]
    d0 = s.dropna(subset=["kx0", "yx"])
    f = smf.ols("yx ~ kx0", d0).fit(cov_type="HC1")
    rows.append(
        dict(
            segment=slab,
            instrument="OLS",
            n=len(d0),
            beta=f.params["kx0"],
            se=f.bse["kx0"],
            first_F=np.nan,
            corr_k0=1.0,
        )
    )
    for L in range(1, 6):
        d = s.dropna(subset=["kx0", "yx", f"kx{L}"])
        b, se, F = iv2sls(d.yx.values, d.kx0.values, d[f"kx{L}"].values)
        rows.append(
            dict(
                segment=slab,
                instrument=f"L={L}",
                n=len(d),
                beta=b,
                se=se,
                first_F=F,
                corr_k0=np.corrcoef(d.kx0, d[f"kx{L}"])[0, 1],
            )
        )
t9b = pd.DataFrame(rows)
t9b["p_eq1"] = 2 * stats.norm.sf(np.abs((t9b.beta - 1) / t9b.se))
t9b.to_csv("timing_iv.csv", index=False)
print("\nRealized on implied excess (L = 0), 2SLS by instrument lag")
print(t9b.round(3).to_string(index=False))

# =====================================================================================
# 2) least absolute deviations
# =====================================================================================
print("\n" + "=" * 30, "[2] Least absolute deviations", "=" * 30)
for d in (ev0, pl0):
    res = [fit(e_, NMAX[s_], method="lad") for e_, s_ in zip(d.eve_day, d.segment)]
    d["a_lad"] = [r[0] if r else np.nan for r in res]
    d["k_lad"] = [r[1] / r[0] if r else np.nan for r in res]
    d["y_lad"] = d.reaction_day.map(rvh) / d.a_lad - 1
rows = []
for meth, kcol, ycol in (("OLS", "k", "y"), ("LAD", "k_lad", "y_lad")):
    e = ev0[ev0.segment.isin(["B", "C"])].dropna(subset=[kcol, ycol]).copy()
    p = pl0[pl0.segment.isin(["B", "C"])].dropna(subset=[kcol, ycol]).copy()
    raw_e = e.copy()
    winsor(e, p, [kcol, ycol])
    b = p.groupby(KEYS)[[kcol, ycol]].mean()
    e = e.join(b, on=KEYS, rsuffix="_pl").dropna(subset=[kcol + "_pl"])
    e["kx"] = e[kcol] - e[kcol + "_pl"]
    e["yx"] = e[ycol] - e[ycol + "_pl"]
    for t in ["ALL"] + TYPES:
        d = e if t == "ALL" else e[e.event_type == t]
        r = raw_e if t == "ALL" else raw_e[raw_e.event_type == t]
        m = p[p.set_index(KEYS).index.isin(list(r.set_index(KEYS).index))]
        mw = stats.mannwhitneyu(r[kcol], m[kcol], alternative="greater").pvalue
        row = dict(method=meth, event_type=t, n=len(d), k_med=r[kcol].median(), k_med_pl=m[kcol].median(), mw_p=mw)
        if len(d) >= 10:
            f = smf.ols("yx ~ kx", d).fit(cov_type="HC1")
            pm, plo, phi = boot_mean(d.kx - d.yx)
            ym, ylo, yhi = boot_mean(d.yx)
            row.update(
                mz_slope=f.params["kx"],
                mz_se=f.bse["kx"],
                realized_excess=ym,
                re_lo=ylo,
                re_hi=yhi,
                premium=pm,
                prem_lo=plo,
                prem_hi=phi,
            )
        rows.append(row)
t11 = pd.DataFrame(rows)
both = ev0.dropna(subset=["k", "k_lad"])
both = both[both.segment.isin(["B", "C"])]
print(
    "%d events (B+C): correlation of k %.3f, median |k_LAD - k_OLS| %.3f, share equal (difference < 0.01) %.2f, median number of maturities %d"
    % (
        len(both),
        np.corrcoef(both.k, both.k_lad)[0, 1],
        (both.k - both.k_lad).abs().median(),
        ((both.k - both.k_lad).abs() < 0.01).mean(),
        both.n_exp.median(),
    )
)
t11.to_csv("lad.csv", index=False)
print(t11.round(3).to_string(index=False))

# =====================================================================================
# 3) eve and previous day by event type, same events
# =====================================================================================
print("\n" + "=" * 30, "[3] Excess k on the eve (L = 0) and one day earlier (L = 1), same events", "=" * 30)
rng = np.random.default_rng(0)
s = e9[e9.segment.isin(["B", "C"])]
rows = []
for name, d in [(t, s[s.event_type == t]) for t in TYPES] + [
    ("earnings", s[s.grp == "earnings"]),
    ("U.S. releases", s[s.grp == "U.S. releases"]),
]:
    b = d.dropna(subset=["kx0", "kx1"])
    boot_mean(d.kx0)
    m0, lo0, hi0 = boot_mean(b.kx0)
    m1, lo1, hi1 = boot_mean(b.kx1)
    rows.append(
        dict(
            event_type=name,
            n=len(b),
            eve=m0,
            eve_lo=lo0,
            eve_hi=hi0,
            day_before=m1,
            day_before_lo=lo1,
            day_before_hi=hi1,
        )
    )
by_type = pd.DataFrame(rows)
by_type.to_csv("timing_by_type.csv", index=False)
print(by_type.round(3).to_string(index=False))
