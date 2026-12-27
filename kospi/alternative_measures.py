"""Alternative measures of total variance (Section S4).

The main tests are repeated with the model-free and SSVI total variances of build_panel_modelfree.py: rank tests by event
type, predictive slope (OLS and with the previous day's k as an instrument), premium, and AUC by expiry grid in segment C.
Input : panel_modelfree.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz
Output: measures.csv, measures_by_type.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import fit_line, load_eves, load_index, load_panel, realized_variance
from scipy import stats

KEYS = ["segment", "wd", "gap"]
TYPES = ["FOMC", "CPI", "NFP", "BOK", "SSG", "SSF", "HYX"]
MEAS = {
    "w_atm": "ATM (main)",
    "w_mf_raw": "Model-free, all strikes",
    "w_mf_liq": "Model-free, liquid strikes",
    "w_mf_corr": "Model-free, truncation corrected",
    "w_ssvi": "SSVI ATM",
}
NMAX = {"A": 45, "B": 30, "C": 30}
rng = np.random.default_rng(0)

mf = load_panel("panel_modelfree")
bd = {d: g for d, g in mf.groupby("date")}
i = load_index()
cal = list(i.index)
pos = {d: k for k, d in enumerate(cal)}
rvh = realized_variance(i)


def fit(d, col, nmax, prods=None, min_exp=None):
    g = bd.get(d)
    if g is None:
        return None
    g = g[(g.N <= nmax) & g[col].notna() & (g[col] > 0)]
    if prods is not None:
        g = g[g["prod"].isin(prods)]
    if min_exp is not None:
        g = g[g.expiry >= min_exp]
    if g.N.nunique() < 2:
        return None
    a, e = fit_line(g.N, g[col])
    return (a, e / a) if a > 0 else None


ev0, pl0 = load_eves()
ev0 = ev0[(ev0.scheduled == 1) & (ev0.overlap == 0) & ev0.event_type.isin(TYPES)]
ev0, pl0 = ev0[ev0.segment.isin(["B", "C"])].copy(), pl0[pl0.segment.isin(["B", "C"])].copy()

summ, types = [], []
for col, lab in MEAS.items():
    E, Pl = ev0.copy(), pl0.copy()
    for d in (E, Pl):
        r = [fit(x, col, NMAX[s]) for x, s in zip(d.eve_day, d.segment)]
        d["a"] = [q[0] if q else np.nan for q in r]
        d["k"] = [q[1] if q else np.nan for q in r]
        prv = [cal[pos[x] - 1] if pos.get(x, 0) > 0 else None for x in d.eve_day]
        r2 = [
            fit(p_, col, NMAX[s] + 1, min_exp=rd) if p_ is not None else None
            for p_, s, rd in zip(prv, d.segment, d.reaction_day)
        ]
        d["k_lag"] = [q[1] if q else np.nan for q in r2]
        d["y"] = d.reaction_day.map(rvh) / d.a - 1
    E, Pl = E.dropna(subset=["k", "y"]), Pl.dropna(subset=["k", "y"])
    raw = E.copy()
    # rank tests by event type
    for t in TYPES:
        a = raw[raw.event_type == t]
        m = Pl[Pl.set_index(KEYS).index.isin(list(a.set_index(KEYS).index))]
        types.append(
            dict(
                measure=lab,
                event_type=t,
                n=len(a),
                k_med=a.k.median(),
                k_med_pl=m.k.median(),
                mw_p=stats.mannwhitneyu(a.k, m.k, alternative="greater").pvalue if len(a) > 2 else np.nan,
            )
        )
    # slopes and premium
    for c in ("k", "k_lag", "y"):
        lo, hi = pd.concat([E[c], Pl[c]]).quantile([0.01, 0.99])
        E[c] = E[c].clip(lo, hi)
        Pl[c] = Pl[c].clip(lo, hi)
    b = Pl.groupby(KEYS)[["k", "k_lag", "y"]].mean()
    E = E.join(b, on=KEYS, rsuffix="_pl").dropna(subset=["k_pl"])
    E["kx"] = E.k - E.k_pl
    E["yx"] = E.y - E.y_pl
    E["kxl"] = E.k_lag - E.k_lag_pl
    for t in TYPES:
        et = E[E.event_type == t]
        bm = (
            np.array([rng.choice(et.kx.values, len(et)).mean() for _ in range(2000)])
            if len(et) > 2
            else np.array([np.nan])
        )
        for r_ in types:
            if r_["measure"] == lab and r_["event_type"] == t:
                r_.update(
                    kx_mean=et.kx.mean(),
                    kx_lo=np.nanquantile(bm, 0.025),
                    kx_hi=np.nanquantile(bm, 0.975),
                    yx_mean=et.yx.mean(),
                )
    f = smf.ols("yx ~ kx", E).fit(cov_type="HC1")
    ei = E.dropna(subset=["kxl"])
    n = len(ei)
    X = np.column_stack([np.ones(n), ei.kx])
    Z = np.column_stack([np.ones(n), ei.kxl])
    bb = np.linalg.solve(Z.T @ X, Z.T @ ei.yx.values)
    u = ei.yx.values - X @ bb
    A = np.linalg.inv(Z.T @ X)
    V = A @ ((Z * u[:, None] ** 2).T @ Z) @ A.T * n / (n - 2)
    prem = E.kx - E.yx
    bp = np.array([rng.choice(prem.values, len(prem)).mean() for _ in range(5000)])
    us = E[E.event_type.isin(["FOMC", "CPI", "NFP"])]
    bok = E[E.event_type == "BOK"]
    row = dict(
        measure=lab,
        n_events=len(E),
        mean_k_event=raw.k.mean(),
        mean_k_placebo=Pl.k.mean(),
        auc_all=stats.mannwhitneyu(
            raw.k, Pl[Pl.set_index(KEYS).index.isin(list(raw.set_index(KEYS).index))].k
        ).statistic
        / (len(raw) * Pl.set_index(KEYS).index.isin(list(raw.set_index(KEYS).index)).sum()),
        mz_slope=f.params["kx"],
        mz_se=f.bse["kx"],
        mz_r2=f.rsquared,
        iv_slope=bb[1],
        iv_se=np.sqrt(V[1, 1]),
        premium=prem.mean(),
        prem_lo=np.quantile(bp, 0.025),
        prem_hi=np.quantile(bp, 0.975),
        us_minus_bok_kx=us.kx.mean() - bok.kx.mean(),
    )
    # expiry grids (segment C)
    for gname, prods, nmax in (("ALL", None, 30), ("M+Thu", ["M", "WT"], 30), ("M only", ["M"], 45)):
        ec, pc = ev0[ev0.segment == "C"], pl0[pl0.segment == "C"]
        ke = pd.Series([(fit(x, col, nmax, prods) or (np.nan, np.nan))[1] for x in ec.eve_day], index=ec.index)
        kp = pd.Series([(fit(x, col, nmax, prods) or (np.nan, np.nan))[1] for x in pc.eve_day], index=pc.index)
        mm = pc[pc.set_index(["wd", "gap"]).index.isin(list(ec.set_index(["wd", "gap"]).index))].index
        xe, xp = ke.dropna(), kp.loc[mm].dropna()
        row[f"auc_C_{gname}"] = stats.mannwhitneyu(xe, xp).statistic / (len(xe) * len(xp))
        row[f"p_C_{gname}"] = stats.mannwhitneyu(xe, xp, alternative="greater").pvalue
    summ.append(row)
    print(lab, "done", flush=True)

s = pd.DataFrame(summ)
t = pd.DataFrame(types)
s.to_csv("measures.csv", index=False)
t.to_csv("measures_by_type.csv", index=False)
pd.set_option("display.width", 260)
print(s.round(3).T.to_string())
print()
print(t.pivot_table(index="event_type", columns="measure", values="k_med").round(3).to_string())
print(t.pivot_table(index="event_type", columns="measure", values="mw_p").round(3).to_string())
print(
    t[t.event_type == "BOK"][["measure", "n", "k_med", "mw_p", "kx_mean", "kx_lo", "kx_hi", "yx_mean"]]
    .round(3)
    .to_string(index=False)
)
