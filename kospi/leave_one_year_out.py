"""Leave-one-year-out estimates (Section S5; for straddles, Section S10).

All events and placebo eves of one year are dropped; the placebo means and winsorization bounds are recomputed.
Input : eve_events.csv, eve_placebo.csv, k200_index.csv.gz, straddle_trades.csv, straddle_trades_placebo.csv
Output: leave_one_year_out.csv, leave_one_year_out_types.csv
"""

import numpy as np
import pandas as pd
from common import P, load_eves, load_index, realized_variance
from scipy import stats

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
TYPES = ["NFP", "SSG", "SSF", "CPI", "FOMC", "HYX", "BOK"]
rng = np.random.default_rng(2027)

i = load_index()
rvh = realized_variance(i)

EV, PL = load_eves()
EV = EV[(EV.scheduled == 1) & (EV.overlap == 0) & EV.event_type.isin(TYPES) & EV.segment.isin(["B", "C"])].copy()
PL = PL[PL.segment.isin(["B", "C"])].copy()
for d in (EV, PL):
    d["y"] = d.reaction_day.map(rvh) / d.a - 1
EV, PL = EV.dropna(subset=["k", "y"]), PL.dropna(subset=["k", "y"])

TE = pd.read_csv(P("straddle_trades.csv"), parse_dates=["reaction_day"])
TP = pd.read_csv(P("straddle_trades_placebo.csv"), parse_dates=["reaction_day"])
TE = TE[TE.segment.isin(["B", "C"]) & (TE.scheduled == 1) & (TE.overlap == 0)]
TP = TP[TP.segment.isin(["B", "C"])]


def prep(ev, pl):
    ev, pl = ev.copy(), pl.copy()
    ev["k_raw"], pl["k_raw"] = ev.k, pl.k
    for c in ("k", "y"):
        lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
        ev[c + "w"] = ev[c].clip(lo, hi)
        pl[c + "w"] = pl[c].clip(lo, hi)
    return ev, pl


def stats_once(e, p):
    base = p.groupby(KEYS)[["kw", "yw"]].mean()
    x = e.join(base, on=KEYS, rsuffix="_pl").dropna(subset=["kw_pl"])
    x["kx"] = x.kw - x.kw_pl
    x["yx"] = x.yw - x.yw_pl
    x["prem"] = x.kx - x.yx
    out, typ = {}, []
    pk = p.set_index(KEYS).index
    for t in TYPES:
        a = e[e.event_type == t]
        m = p[pk.isin(list(a.set_index(KEYS).index))]
        r = dict(event_type=t, n=len(a))
        if len(a) > 2 and len(m) > 2:
            r["median_k"] = a.k_raw.median()
            r["auc"] = stats.mannwhitneyu(a.k_raw, m.k_raw).statistic / (len(a) * len(m))
            r["p_mw"] = stats.mannwhitneyu(a.k_raw, m.k_raw, alternative="greater").pvalue
        xt = x[x.event_type == t]
        r["kx"] = xt.kx.mean()
        r["yx"] = xt.yx.mean()
        r["prem"] = xt.prem.mean()
        typ.append(r)
    out["n_events"] = len(x)
    out["n_placebo"] = len(p)
    out["kx_all"] = x.kx.mean()
    out["prem_all"] = x.prem.mean()
    xv, yv = x.kx.values, x.yx.values
    out["mz_slope"] = np.cov(xv, yv)[0, 1] / np.var(xv, ddof=1)
    out["mz_r2"] = np.corrcoef(xv, yv)[0, 1] ** 2
    out["us_minus_bok_k"] = x[x.event_type.isin(US)].kx.mean() - x[x.event_type == "BOK"].kx.mean()
    out["us_minus_bok_y"] = x[x.event_type.isin(US)].yx.mean() - x[x.event_type == "BOK"].yx.mean()
    out["bok_kx"] = x[x.event_type == "BOK"].kx.mean()
    return out, pd.DataFrame(typ), x


def straddle(e, p):
    e, p = e.copy(), p.copy()
    for c in ("ret", "ret_move", "ret_vega"):
        lo, hi = pd.concat([e[c], p[c]]).quantile([0.01, 0.99])
        e[c] = e[c].clip(lo, hi)
        p[c] = p[c].clip(lo, hi)
    K2 = KEYS + ["N"]
    b1 = p.groupby(K2)[["ret", "ret_move", "ret_vega"]].mean()
    b2 = p.groupby(KEYS)[["ret", "ret_move", "ret_vega"]].mean()
    e = e.join(b1, on=K2, rsuffix="_pl")
    fb = e.join(b2, on=KEYS, rsuffix="_pl2")
    for c in ("ret", "ret_move", "ret_vega"):
        e[c + "_pl"] = e[c + "_pl"].fillna(fb[c + "_pl2"])
    e = e.dropna(subset=["ret_pl"])
    d = (e.ret - e.ret_pl).values
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    de = e[e.grp == "earnings"]
    dd = (de.ret - de.ret_pl).values
    return dict(
        str_n=len(d),
        str_diff=d.mean(),
        str_lo=np.quantile(b, 0.025),
        str_hi=np.quantile(b, 0.975),
        str_move=(e.ret_move - e.ret_move_pl).mean(),
        str_vega=(e.ret_vega - e.ret_vega_pl).mean(),
        str_earn=dd.mean(),
    )


rows, trows = [], []
years = sorted(EV.reaction_day.dt.year.unique())
for y in ["none"] + years:
    if y == "none":
        e, p, te, tp = EV, PL, TE, TP
    else:
        e, p = EV[EV.reaction_day.dt.year != y], PL[PL.reaction_day.dt.year != y]
        te, tp = TE[TE.reaction_day.dt.year != y], TP[TP.reaction_day.dt.year != y]
    e, p = prep(e, p)
    o, t, _ = stats_once(e, p)
    o.update(straddle(te, tp))
    o["drop_year"] = y
    o["n_drop"] = int((EV.reaction_day.dt.year == y).sum()) if y != "none" else 0
    rows.append(o)
    t["drop_year"] = y
    trows.append(t)
R = pd.DataFrame(rows).set_index("drop_year")
T = pd.concat(trows)
R.to_csv("leave_one_year_out.csv")
T.to_csv("leave_one_year_out_types.csv", index=False)
pd.set_option("display.width", 250)
print("[1] Main statistics by dropped year (first row: full sample)")
print(
    R[
        [
            "n_drop",
            "n_events",
            "kx_all",
            "prem_all",
            "mz_slope",
            "mz_r2",
            "us_minus_bok_k",
            "us_minus_bok_y",
            "bok_kx",
            "str_n",
            "str_diff",
            "str_lo",
            "str_hi",
            "str_move",
            "str_vega",
            "str_earn",
        ]
    ]
    .round(3)
    .to_string()
)
print("\n[2] Median k and Mann-Whitney p by event type")
for c in ("median_k", "p_mw", "kx"):
    print("\n--", c)
    print(
        T.pivot(index="drop_year", columns="event_type", values=c)[TYPES].reindex(["none"] + years).round(3).to_string()
    )
print("\n[3] Events by year")
print(EV.groupby([EV.reaction_day.dt.year, "event_type"]).size().unstack(fill_value=0)[TYPES].to_string())
