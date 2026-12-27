"""Implied and realized excess variance and the premium by event type (Table 6), predictive slopes, and the
premium regression with volatility controls (Section 6.4).

Realized variance is the squared overnight gap plus the Garman-Klass estimator; y = RV/a - 1. Squared close-to-close
returns are used as a comparison. k and y are winsorized at the 1st and 99th percentiles of the pooled sample, and the
mean of the matched placebo eves is subtracted from both.
Input : eve_events.csv, eve_placebo.csv, k200_index.csv.gz, panel_atm.csv.gz
Output: table6.csv, predictive_slopes.csv, premium_regression.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import load_eves, load_index, load_panel
from scipy import stats

TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
KEYS = ["segment", "wd", "gap"]

i = load_index()
o = np.log(i.O / i.C.shift())
gk = 0.5 * np.log(i.H / i.L) ** 2 - (2 * np.log(2) - 1) * np.log(i.C / i.O) ** 2
r2 = np.log(i.C / i.C.shift()) ** 2
rvh = o**2 + gk

ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.segment.isin(["B", "C"]) & ev.event_type.isin(TYPES)].copy()
pl = pl[pl.segment.isin(["B", "C"])].copy()
for d in (ev, pl):
    d["y_r2"] = d.reaction_day.map(r2) / d.a - 1
    d["y_rv"] = d.reaction_day.map(rvh) / d.a - 1
    d["on_share"] = d.reaction_day.map(o**2) / d.reaction_day.map(rvh)
ev = ev.dropna(subset=["y_r2", "y_rv"])
pl = pl.dropna(subset=["y_r2", "y_rv"])
# extreme placebo eves in crisis months would dominate the cell means, so winsorize the pooled distribution
raw_k_ev, raw_k_pl = ev.k.copy(), pl.k.copy()
for c in ("k", "y_r2", "y_rv"):
    lo_, hi_ = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
    ev[c] = ev[c].clip(lo_, hi_)
    pl[c] = pl[c].clip(lo_, hi_)
base = pl.groupby(KEYS)[["y_r2", "y_rv", "k"]].mean()
ev = ev.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["y_rv_pl"])
ev["kx"] = ev.k - ev.k_pl  # implied excess over matched placebo eves
for m in ("r2", "rv"):
    ev[f"x_{m}"] = ev[f"y_{m}"] - ev[f"y_{m}_pl"]  # realized excess over matched placebo eves

print(
    "[1] Noise on placebo days: s.d. of y with squared returns %.2f, with RV %.2f (variance ratio %.2f), correlation %.2f"
    % (pl.y_r2.std(), pl.y_rv.std(), pl.y_rv.var() / pl.y_r2.var(), pl[["y_r2", "y_rv"]].corr().iloc[0, 1])
)
print("    mean y on placebo days: squared returns %.2f, RV %.2f" % (pl.y_r2.mean(), pl.y_rv.mean()))

mz, prem = [], []
rng = np.random.default_rng(0)
for t, d in [(t, ev[ev.event_type == t]) for t in TYPES] + [("ALL", ev)]:
    row = dict(event_type=t, n=len(d), mean_k=d.k.mean(), mean_kx=d.kx.mean())
    for m in ("r2", "rv"):
        f = smf.ols(f"x_{m} ~ kx", d).fit(cov_type="HC1")
        row.update(
            {
                f"{m}_c": f.params["Intercept"],
                f"{m}_gamma": f.params["kx"],
                f"{m}_se": f.bse["kx"],
                f"{m}_p_g0": f.pvalues["kx"],
                f"{m}_p_g1": 2 * stats.norm.sf(abs((f.params["kx"] - 1) / f.bse["kx"])),
                f"{m}_r2": f.rsquared,
            }
        )
    mz.append(row)
    pr = dict(event_type=t, n=len(d), mean_k=d.k.mean(), mean_kx=d.kx.mean())
    for m in ("r2", "rv"):
        x = d[f"x_{m}"].values
        diff = d.kx.values - x
        boot = np.array([rng.choice(diff, len(diff)).mean() for _ in range(10000)])
        bx = np.array([rng.choice(x, len(x)).mean() for _ in range(10000)])
        pr.update(
            {
                f"{m}_excess_real": x.mean(),
                f"{m}_excess_p": (bx <= 0).mean(),
                f"{m}_prem": diff.mean(),
                f"{m}_lo": np.quantile(boot, 0.025),
                f"{m}_hi": np.quantile(boot, 0.975),
            }
        )
    pr["overnight_share_med"] = d.on_share.median()
    prem.append(pr)
mz = pd.DataFrame(mz)
prem = pd.DataFrame(prem)
mz.to_csv("predictive_slopes.csv", index=False)
prem.to_csv("table6.csv", index=False)
pd.set_option("display.width", 250)
print("\n[2] Realized excess on implied excess")
print(
    mz[
        [
            "event_type",
            "n",
            "mean_k",
            "mean_kx",
            "r2_gamma",
            "r2_se",
            "r2_r2",
            "rv_c",
            "rv_gamma",
            "rv_se",
            "rv_p_g0",
            "rv_p_g1",
            "rv_r2",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print("\n[3] Implied excess, realized excess, and premium")
print(
    prem[
        [
            "event_type",
            "n",
            "mean_kx",
            "rv_excess_real",
            "rv_excess_p",
            "rv_prem",
            "rv_lo",
            "rv_hi",
            "r2_prem",
            "r2_lo",
            "r2_hi",
            "overnight_share_med",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print("\nMedian overnight share on placebo days: %.2f" % pl.on_share.median())

# [4] regression with volatility controls; the event coefficients are differences from placebo days
panel = load_panel()
panel["cd"] = panel.tau * 365


def iv30(g):
    g = g.sort_values("cd")
    lo_, hi_ = g[g.cd <= 30], g[g.cd >= 30]
    if len(lo_) and len(hi_):
        a_, b_ = lo_.iloc[-1], hi_.iloc[0]
        w = a_.w if b_.cd == a_.cd else a_.w + (b_.w - a_.w) * (30 - a_.cd) / (b_.cd - a_.cd)
    else:
        r_ = g.iloc[(g.cd - 30).abs().argmin()]
        w = r_.w * 30 / r_.cd
    return np.sqrt(w / (30 / 365))


iv = panel.groupby("date").apply(iv30, include_groups=False)
ret = np.log(i.C / i.C.shift())
rv5 = (ret**2).rolling(5).mean() * 252
rv22 = (ret**2).rolling(22).mean() * 252
EN = {"BOK": "BOK", "FOMC": "FOMC", "CPI": "CPI", "NFP": "NFP", "SSG": "SSG", "SSF": "SSF", "HYX": "HYX"}
df = pd.concat([ev.assign(grp=ev.event_type.map(EN)), pl.assign(grp="PL")], ignore_index=True)
df["z"] = df.k - df.y_rv
df["z2"] = df.k - df.y_r2
df["liv30"] = np.log(df.eve_day.map(iv))
df["lrv5"] = np.log(df.eve_day.map(rv5))
df["lrv22"] = np.log(df.eve_day.map(rv22))
df["ym"] = df.reaction_day.dt.strftime("%Y%m")
df = df.dropna(subset=["liv30", "lrv5", "lrv22"])
for g in EN.values():
    df[g] = (df.grp == g).astype(int)
rhs = " + ".join(EN.values()) + " + liv30 + lrv5 + lrv22 + C(wd) + C(gap) + C(N_min) + C(segment)"
cl = {"groups": pd.factorize(df.ym)[0]}
out = []
for dep, lab in (
    ("k", "implied (k)"),
    ("y_rv", "realized (RV)"),
    ("z", "premium (k - RV)"),
    ("z2", "premium (k - squared return)"),
):
    m = smf.ols(f"{dep} ~ {rhs}", df).fit(cov_type="cluster", cov_kwds=cl)
    for t, g in EN.items():
        out.append(dict(model=lab, event_type=t, coef=m.params[g], se=m.bse[g], p=m.pvalues[g]))
    if dep == "z":
        allm = smf.ols(
            "z ~ EVT + liv30 + lrv5 + lrv22 + C(wd) + C(gap) + C(N_min) + C(segment)",
            df.assign(EVT=(df.grp != "PL").astype(int)),
        ).fit(cov_type="cluster", cov_kwds=cl)
        out.append(
            dict(model=lab, event_type="ALL", coef=allm.params["EVT"], se=allm.bse["EVT"], p=allm.pvalues["EVT"])
        )
reg = pd.DataFrame(out)
reg.to_csv("premium_regression.csv", index=False)
print("\n[4] Regression with volatility controls (s.e. clustered by month)")
print(reg.pivot_table(index="event_type", columns="model", values=["coef", "p"], sort=False).round(3).to_string())
