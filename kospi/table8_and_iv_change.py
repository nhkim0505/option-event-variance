"""Change in implied volatility after the event (Section 6.5) and event detection by expiry grid (Table 8).

Part 1. Change in the log trading-day implied volatility (variance rate w/N) of the shortest maturity that survives
the reaction day, compared with the theoretical change -0.5*log(1 + k/N). Placebo eves are matched also on the
trading days to that expiry. Regressions control for realized excess variance.
Part 2. For segment C events, k is re-estimated with all expiries, without Thursday weeklies, without Monday
weeklies, and with monthly expiries only (N <= 45). Detection is measured by the AUC.
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv, k200_index.csv.gz
Output: iv_change_events.csv, iv_change_summary.csv, table8.csv
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import P, fit_line, load_eves, load_panel, realized_variance
from scipy import stats

TYPES = ["BOK", "FOMC", "CPI", "NFP", "SSG", "SSF", "HYX"]
KEYS = ["segment", "wd", "gap", "N_c"]  # matched also on the trading days to the surviving expiry
panel = load_panel()
bd = {d: g for d, g in panel.groupby("date")}
ev, pl = load_eves()
ev = ev[(ev.scheduled == 1) & (ev.overlap == 0) & ev.event_type.isin(TYPES)].copy()


def clip_k(s, ref):
    lo, hi = ref.quantile([0.01, 0.99])
    return s.clip(lo, hi)


# ---------------- Part 1: implied volatility ----------------
def crush(r):
    g0, g1 = bd.get(r.eve_day), bd.get(r.reaction_day)
    if g0 is None or g1 is None:
        return pd.Series(dtype=float)
    g0 = g0[(g0.N >= 2) & (g0.expiry.isin(g1.expiry))].sort_values("N")
    if g0.empty:
        return pd.Series(dtype=float)
    x = g0.iloc[0]
    y = g1[g1.expiry == x.expiry].iloc[0]
    # half the log change in the variance rate w/N; calendar-day annualization would raise IV mechanically over weekends
    return pd.Series(dict(N_c=x.N, dlogiv=0.5 * np.log((y.w / y.N) / (x.w / x.N))))


idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
idx = idx[idx.IDX_NM == "코스피 200"].copy()
idx["date"] = pd.to_datetime(idx.BAS_DD)
for c_, n_ in (("OPNPRC_IDX", "O"), ("HGPRC_IDX", "H"), ("LWPRC_IDX", "L"), ("CLSPRC_IDX", "C")):
    idx[n_] = pd.to_numeric(idx[c_].str.replace(",", ""))
idx = idx.sort_values("date").set_index("date")
rvh = realized_variance(idx)

ref = pd.concat([ev.k, pl.k])
for d in (ev, pl):
    d["kc"] = clip_k(d.k, ref)
    c = d.apply(crush, axis=1)
    d[["N_c", "dlogiv"]] = c[["N_c", "dlogiv"]]
    d["pred"] = -0.5 * np.log1p((d.kc / d.N_c).clip(lower=-0.9))
    d["yr"] = d.reaction_day.map(rvh) / d.a - 1
ev = ev.dropna(subset=["dlogiv", "yr"])
pl = pl.dropna(subset=["dlogiv", "yr"])
yl, yh = pd.concat([ev.yr, pl.yr]).quantile([0.01, 0.99])
ev["yr"] = ev.yr.clip(yl, yh)
pl["yr"] = pl.yr.clip(yl, yh)
base = pl.groupby(KEYS)[["dlogiv", "pred", "yr"]].mean()
ev = ev.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["dlogiv_pl"])
ev["d_x"] = ev.dlogiv - ev.dlogiv_pl
ev["p_x"] = ev.pred - ev.pred_pl
ev["y_x"] = ev.yr - ev.yr_pl
ev.to_csv("iv_change_events.csv", index=False)
rows = []
for sgs, lab in ((["A"], "A"), (["B", "C"], "B+C")):
    e_ = ev[ev.segment.isin(sgs)]
    for t, d in [(t, e_[e_.event_type == t]) for t in TYPES] + [("ALL", e_)]:
        if len(d) < 5:
            continue
        p_ = pl[pl.segment.isin(sgs)]
        m = pl[pl.set_index(KEYS).index.isin(list(d.set_index(KEYS).index))]
        f = smf.ols("d_x ~ p_x", d).fit(cov_type="HC1")
        f2 = smf.ols("d_x ~ p_x + y_x", d).fit(cov_type="HC1")
        rows.append(
            dict(
                segment=lab,
                event_type=t,
                n=len(d),
                dlogiv_med=d.dlogiv.median(),
                dlogiv_pl_med=m.dlogiv.median(),
                p_mw_less=stats.mannwhitneyu(d.dlogiv, m.dlogiv, alternative="less").pvalue,
                crush_excess_mean=d.d_x.mean(),
                pred_excess_mean=d.p_x.mean(),
                slope=f.params["p_x"],
                slope_se=f.bse["p_x"],
                r2=f.rsquared,
                slope_ctrl=f2.params["p_x"],
                slope_ctrl_se=f2.bse["p_x"],
                p_ctrl_eq1=2 * stats.norm.sf(abs((f2.params["p_x"] - 1) / f2.bse["p_x"])),
                realized_coef=f2.params["y_x"],
                realized_p=f2.pvalues["y_x"],
                r2_ctrl=f2.rsquared,
            )
        )
s3 = pd.DataFrame(rows)
s3.to_csv("iv_change_summary.csv", index=False)

# ---------------- Part 2: expiry grids ----------------
GRIDS = {
    "Monthly + Thursday + Monday": ({"M", "WT", "WM"}, 30),
    "Without Thursday weekly": ({"M", "WM"}, 30),
    "Without Monday weekly (segment B grid)": ({"M", "WT"}, 30),
    "Monthly only (segment A grid)": ({"M"}, 45),
}


def fitg(d, prods, nmax):
    g = bd.get(d)
    if g is None:
        return None
    g = g[g["prod"].isin(prods) & (g.N <= nmax)]
    if g.N.nunique() < 2:
        return None
    a, e = fit_line(g.N, g.w)
    return (a, e / a, len(g)) if a > 0 else None


evC = load_eves()[0]
evC = evC[(evC.scheduled == 1) & (evC.overlap == 0) & (evC.segment == "C") & evC.event_type.isin(TYPES)]
plC = load_eves()[1]
plC = plC[plC.segment == "C"]
out = []
for name, (prods, nmax) in GRIDS.items():

    def run(df):
        res = df.eve_day.map(lambda d: fitg(d, prods, nmax))
        ok = res.notna()
        x = df[ok].copy()
        x["a_g"] = [r[0] for r in res[ok]]
        x["k_g"] = [r[1] for r in res[ok]]
        x["n_g"] = [r[2] for r in res[ok]]
        return x, ok.mean()

    xe, oke = run(evC)
    xp, okp = run(plC)
    allk = pd.concat([xe.k_g, xp.k_g])
    lo, hi = allk.quantile([0.01, 0.99])
    xe["kc"] = xe.k_g.clip(lo, hi)
    xp["kc"] = xp.k_g.clip(lo, hi)
    m = xp[xp.set_index(["wd", "gap"]).index.isin(list(xe.set_index(["wd", "gap"]).index))]
    u = stats.mannwhitneyu(xe.kc, m.kc, alternative="greater")
    auc = u.statistic / (len(xe) * len(m))
    xe["y"] = xe.reaction_day.map(rvh) / xe.a_g - 1
    yl, yh = xe.y.quantile([0.01, 0.99])
    xe["y"] = xe.y.clip(yl, yh)
    f = smf.ols("y ~ kc", xe).fit(cov_type="HC1")
    out.append(
        dict(
            grid=name,
            nmax=nmax,
            share_estimable=oke,
            n_events=len(xe),
            exp_per_fit=xe.n_g.mean(),
            k_med=xe.kc.median(),
            k_pos=(xe.kc > 0).mean(),
            k_pos_pl=(m.kc > 0).mean(),
            auc=auc,
            p_mw=u.pvalue,
            mz_slope=f.params["kc"],
            mz_se=f.bse["kc"],
            mz_r2=f.rsquared,
        )
    )
s5 = pd.DataFrame(out)
s5.to_csv("table8.csv", index=False)

pd.set_option("display.width", 250)
print("[1] Change in implied volatility over the reaction day")
print(s3.round(3).to_string(index=False))
print("\n[2] Segment C events by expiry grid")
print(s5.round(3).to_string(index=False))
