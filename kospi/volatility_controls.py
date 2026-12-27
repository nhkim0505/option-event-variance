"""Event effects on k with controls for the volatility regime (Section S8).

k (winsorized at the 1st and 99th percentiles) on event dummies, log 30-day implied volatility, log 5-day and
22-day realized volatility, and fixed effects for weekday, calendar gap, days to the first expiry, and segment.
Events and placebo eves are pooled (segments B+C); standard errors are clustered by month. Median regression as a check.
Input : eve_events.csv, eve_placebo.csv, panel_atm.csv.gz, k200_index.csv.gz
Output: volatility_controls.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, load_eves, load_panel

TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
EN = {"BOK": "BOK", "FOMC": "FOMC", "CPI": "CPI", "NFP": "NFP", "SSG": "SSG", "SSF": "SSF", "HYX": "HYX"}

ev, pl = load_eves()
panel = load_panel()
idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
idx = idx[idx.IDX_NM == "코스피 200"].copy()
idx["date"] = pd.to_datetime(idx.BAS_DD)
px = pd.to_numeric(idx.CLSPRC_IDX.str.replace(",", "")).values
ret = pd.Series(np.log(px), index=idx.date).sort_index().diff()
rv5 = (ret**2).rolling(5).mean() * 252
rv22 = (ret**2).rolling(22).mean() * 252

# 30-day implied volatility: total variance interpolated linearly in calendar days
panel["cd"] = panel.tau * 365


def iv30(g):
    g = g.sort_values("cd")
    lo, hi = g[g.cd <= 30], g[g.cd >= 30]
    if len(lo) and len(hi):
        a, b = lo.iloc[-1], hi.iloc[0]
        w = a.w if b.cd == a.cd else a.w + (b.w - a.w) * (30 - a.cd) / (b.cd - a.cd)
    else:
        r = g.iloc[(g.cd - 30).abs().argmin()]
        w = r.w * 30 / r.cd
    return np.sqrt(w / (30 / 365))


iv = panel.groupby("date").apply(iv30, include_groups=False)

main = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.segment.isin(["B", "C"]) & ev.event_type.isin(TYPES)].copy()
pls = pl[pl.segment.isin(["B", "C"])].copy()
main["grp"] = main.event_type.map(EN)
pls["grp"] = "PL"
df = pd.concat([main, pls], ignore_index=True)
df["liv30"] = np.log(df.eve_day.map(iv))
df["lrv5"] = np.log(df.eve_day.map(rv5))
df["lrv22"] = np.log(df.eve_day.map(rv22))
df["r"] = df.reaction_day.map(ret)
df["y"] = df.r**2 / df.a - 1
df["ym"] = df.reaction_day.dt.strftime("%Y%m")
lo, hi = df.k.quantile([0.01, 0.99])
df["kw"] = df.k.clip(lo, hi)
df = df.dropna(subset=["liv30", "lrv5", "lrv22", "r"])
for g in EN.values():
    df[g] = (df.grp == g).astype(int)
rhs = " + ".join(EN.values())
fe = "C(wd) + C(gap) + C(N_min) + C(segment)"

out = []
for lab, f in (
    ("no controls", f"kw ~ {rhs} + {fe}"),
    ("volatility controls", f"kw ~ {rhs} + liv30 + lrv5 + lrv22 + {fe}"),
):
    m = smf.ols(f, df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.ym)[0]})
    for g in list(EN.values()) + (["liv30", "lrv5", "lrv22"] if "liv30" in f else []):
        out.append(dict(model="OLS " + lab, term=g, coef=m.params[g], se=m.bse[g], p=m.pvalues[g]))
q = smf.quantreg(f"k ~ {rhs} + liv30 + lrv5 + lrv22 + {fe}", df).fit(q=0.5, max_iter=50000, p_tol=1e-10)
for g in list(EN.values()) + ["liv30", "lrv5", "lrv22"]:
    out.append(
        dict(model="median regression, volatility controls", term=g, coef=q.params[g], se=q.bse[g], p=q.pvalues[g])
    )
reg = pd.DataFrame(out)
reg.to_csv("volatility_controls.csv", index=False)

pd.set_option("display.width", 220)
print("Sample: events", (df.grp != "PL").sum(), "placebo", (df.grp == "PL").sum())
print("\nRegression of k (event coefficients = difference from placebo eves)")
print(reg.pivot_table(index="term", columns="model", values=["coef", "p"], sort=False).round(3).to_string())
