"""Table S3: term-structure fitting and sample definition (segments B+C).

 base       main specification
 wkd_*      N replaced by N + theta * (non-trading calendar days to expiry), theta = 0.10 or 0.25
 no_near    without expiries N <= 2
 liquid     only expiries whose two interpolating options traded on the eve
 two_mat    line through the two shortest expiries (no sign constraint)
 two_mat_n  the same, placebo eves matched also on days to the first expiry
 no_crisis  without 2020-02-24 to 2020-06-30 and the top decile of the normal-day variance rate
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz
Output: tableS3_part1.csv, tableS3_part1_types.csv (the remaining rows come from tableS3_inputs.py)
"""

import numpy as np
import pandas as pd
from common import fit_line, load_eves, load_index, load_panel, mean_tests, realized_variance
from scipy import stats

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
TYPES = ["NFP", "SSG", "SSF", "CPI", "FOMC", "HYX", "BOK"]
rng = np.random.default_rng(18)

panel = load_panel()
panel["nontrade"] = (panel.expiry - panel.date).dt.days - panel.N  # non-trading calendar days to expiry
by_date = {d: g for d, g in panel[panel.N <= 30].groupby("date")}

i = load_index()
RV = realized_variance(i)

EV, PL = load_eves()
EV = EV[(EV.scheduled == 1) & (EV.overlap == 0) & EV.event_type.isin(TYPES) & EV.segment.isin(["B", "C"])].copy()
PL = PL[PL.segment.isin(["B", "C"])].copy()


def fit(d, how):
    g = by_date.get(d)
    if g is None:
        return np.nan, np.nan, np.nan
    if how == "no_near":
        g = g[g.N > 2]
    if how == "liquid":
        g = g[g.n_tr == 2]
    if g.N.nunique() < 2:
        return np.nan, np.nan, np.nan
    if how.startswith("two_mat"):
        g = g.sort_values("N").drop_duplicates("N").iloc[:2]
        a = (g.w.iloc[1] - g.w.iloc[0]) / (g.N.iloc[1] - g.N.iloc[0])
        if a <= 0:
            return np.nan, np.nan, np.nan
        return a, g.w.iloc[0] - a * g.N.iloc[0], int(g.N.iloc[0])
    x = g.N.values.astype(float)
    if how.startswith("wkd"):
        x = x + float(how.split("_")[1]) * g.nontrade.values
    a, e = fit_line(x, g.w)
    return (a, e, int(g.N.min())) if a > 0 else (np.nan, np.nan, np.nan)


def refit(df, how):
    df = df.copy()
    if how in ("base", "no_crisis"):
        return df
    ae = [fit(d, how) for d in df.eve_day]
    df["a"] = [x[0] for x in ae]
    df["e"] = [x[1] for x in ae]
    df["N_min"] = [x[2] for x in ae]
    df["k"] = df.e / df.a
    return df.dropna(subset=["k"])


def summarize(ev, pl, KEYS=KEYS):
    for d in (ev, pl):
        d["y"] = d.reaction_day.map(RV) / d.a - 1
    ev, pl = ev.dropna(subset=["k", "y"]).copy(), pl.dropna(subset=["k", "y"]).copy()
    typ = []
    for t in TYPES:
        a = ev[ev.event_type == t]
        m = pl[pl.set_index(KEYS).index.isin(list(a.set_index(KEYS).index))]
        p = stats.mannwhitneyu(a.k, m.k, alternative="greater").pvalue if len(a) > 2 and len(m) > 2 else np.nan
        typ.append(dict(event_type=t, n=len(a), k_med=a.k.median(), p_mw=p))
    for c in ("k", "y"):
        lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
        ev[c + "w"] = ev[c].clip(lo, hi)
        pl[c + "w"] = pl[c].clip(lo, hi)
    base = pl.groupby(KEYS)[["kw", "yw"]].mean()
    x = ev.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["kw_pl"])
    x["kx"] = x.kw - x.kw_pl
    x["yx"] = x.yw - x.yw_pl
    x["prem"] = x.kx - x.yx
    xv, yv = x.kx.values, x.yx.values
    slope = np.cov(xv, yv)[0, 1] / np.var(xv, ddof=1)
    se = np.sqrt(
        np.sum((yv - yv.mean() - slope * (xv - xv.mean())) ** 2) / (len(x) - 2) / np.sum((xv - xv.mean()) ** 2)
    )
    typ = pd.DataFrame(typ).merge(mean_tests(ev, pl, KEYS), on="event_type")
    b = x.prem.values[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    out = dict(
        n_events=len(x),
        n_placebo=len(pl),
        mz_slope=slope,
        mz_se=se,
        prem=x.prem.mean(),
        prem_lo=np.quantile(b, 0.025),
        prem_hi=np.quantile(b, 0.975),
        kx_all=x.kx.mean(),
        us_minus_bok=x[x.event_type.isin(US)].kx.mean() - x[x.event_type == "BOK"].kx.mean(),
    )
    return out, typ


rows, trows = [], []
crisis_a = pd.concat([EV.a, PL.a]).quantile(0.90)
for how in ["base", "wkd_0.10", "wkd_0.25", "no_near", "liquid", "two_mat", "two_mat_n", "no_crisis"]:
    ev, pl = refit(EV, how), refit(PL, how)
    if how == "no_crisis":
        bad = lambda d: d.eve_day.between("2020-02-24", "2020-06-30") | (d.a >= crisis_a)
        ev, pl = ev[~bad(ev)], pl[~bad(pl)]
    o, t = summarize(ev, pl, KEYS + ["N_min"] if how == "two_mat_n" else KEYS)
    o["variant"] = how
    t["variant"] = how
    rows.append(o)
    trows.append(t)
R = pd.DataFrame(rows).set_index("variant")
T = pd.concat(trows)
R.to_csv("tableS3_part1.csv")
T.to_csv("tableS3_part1_types.csv", index=False)
pd.set_option("display.width", 250)
print("[1] Main statistics by variant")
print(R.round(3).to_string())
for c in ("mean", "p_mean", "k_med", "p_mw", "n"):
    print("\n[2]", c)
    print(T.pivot(index="variant", columns="event_type", values=c)[TYPES].reindex(R.index).round(3).to_string())
