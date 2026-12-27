"""Table S3: placebo definition, weekend variance, nearest expiries, price inputs, and forward prices (segments B+C).

[1] Placebo eves: no matching within segment, weekday only, weekday and gap (main), same calendar week (signed-rank test)
[2] Weekend variance: theta estimated on placebo eves with at least three expiries; calendar days (theta = 1)
[3] Without expiries N <= 1, 2, or 3
[4] KRX implied volatilities; without the lowest decile of open interest; strikes within 5% of the index
[5] Forward from KOSPI 200 futures, which close at 15:45 like the options: F(e) = futures price * exp(m(e)), with m(e) the
    median over the previous ten trading days of the log ratio of parity forward to futures, interpolated to expiry e.
    fut_F interpolates as in the main text; fut_avg and pcp_avg average the implied standard deviations of put and call
Output: tableS3_part2.csv, tableS3_part2_types.csv, panel_measures.csv.gz
"""

import sys

import numpy as np
import pandas as pd
from common import DERIVED, P, fit_line, load_eves, load_panel, mean_tests, realized_variance
from scipy import stats
from scipy.optimize import brentq
from scipy.stats import norm

KEYS = ["segment", "wd", "gap"]
US = ["FOMC", "CPI", "NFP"]
TYPES = ["NFP", "SSG", "SSF", "CPI", "FOMC", "HYX", "BOK"]
num = lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce")

panel = load_panel()
panel = panel[(panel.N <= 30) & (panel.date >= "2019-09-01")].copy()
panel["H"] = (panel.expiry - panel.date).dt.days - panel.N
ix = pd.read_csv(P("k200_index.csv.gz"), dtype=str, encoding="utf-8-sig")
ix = ix[ix.IDX_NM == "코스피 200"].copy()
ix["date"] = pd.to_datetime(ix.BAS_DD)
for c, n in (("OPNPRC_IDX", "O"), ("HGPRC_IDX", "H"), ("LWPRC_IDX", "L"), ("CLSPRC_IDX", "C")):
    ix[n] = num(ix[c])
ix = ix.sort_values("date").set_index("date")
RV = realized_variance(ix)

EV, PL = load_eves()
EV = EV[(EV.scheduled == 1) & (EV.overlap == 0) & EV.event_type.isin(TYPES) & EV.segment.isin(["B", "C"])].copy()
PL = PL[PL.segment.isin(["B", "C"])].copy()
need = set(EV.eve_day) | set(PL.eve_day)


# ---------- panel of alternative measures ----------
def total_std(price, F, K, df, call):
    if not np.isfinite(price) or price <= df * max((F - K) if call else (K - F), 0.0) + 1e-6:
        return np.nan

    def f(s):
        d1 = (np.log(F / K) + 0.5 * s * s) / s
        d2 = d1 - s
        return (
            df * (F * norm.cdf(d1) - K * norm.cdf(d2)) if call else df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
        ) - price

    try:
        return brentq(f, 1e-6, 3.0)
    except ValueError:
        return np.nan


def atm(c, p, F, df, iv=None, tau=None):
    """Interpolate total variance to F from the put below and the call above; use the next strike out if inversion fails."""
    ks = sorted(set(c.index) & set(p.index))
    lo = hi = None
    for k in [k for k in ks if k <= F][-2:][::-1]:
        v = (iv[0].get(k, np.nan) / 100) ** 2 * tau if iv else total_std(p[k], F, k, df, False) ** 2
        if np.isfinite(v) and v > 0:
            lo = (k, v)
            break
    for k in [k for k in ks if k >= F][:2]:
        v = (iv[1].get(k, np.nan) / 100) ** 2 * tau if iv else total_std(c[k], F, k, df, True) ** 2
        if np.isfinite(v) and v > 0:
            hi = (k, v)
            break
    if lo is None or hi is None:
        return np.nan
    return lo[1] if lo[0] == hi[0] else lo[1] + (hi[1] - lo[1]) * (F - lo[0]) / (hi[0] - lo[0])


def pcp(c, p, S, df):
    ks = np.array(sorted(set(c.index) & set(p.index)))
    if len(ks) < 3:
        return np.nan
    o5 = np.argsort(np.abs(ks - S), kind="stable")[:5]
    return float(np.median([ks[j] + (c[ks[j]] - p[ks[j]]) / df for j in o5]))


def futures_table():
    f = pd.read_csv(P("k200_futures.csv.gz"), dtype=str, encoding="utf-8-sig")
    f = f[
        (f.MKT_NM == "정규") & f.ISU_NM.str.contains(r" F \d{6}") & f.BAS_DD.ge("20190601")
    ].copy()  # drop the night session
    f["date"] = pd.to_datetime(f.BAS_DD)
    f["ym"] = f.ISU_NM.str.extract(r" F (\d{6})")[0]
    f["px"] = num(f.TDD_CLSPRC)
    f["vol"] = num(f.ACC_TRDVOL)
    f = f[(f.vol > 0) & f.px.notna()]
    cal = set(ix.index)

    def second_thu(ym):
        d = pd.Timestamp(int(ym[:4]), int(ym[4:]), 1)
        d += pd.Timedelta(days=(3 - d.weekday()) % 7 + 7)
        while d <= ix.index[-1] and d not in cal:
            d -= pd.Timedelta(days=1)
        return d

    f["Tf"] = f.ym.map({y: second_thu(y) for y in f.ym.unique()})
    f = f[f.Tf > f.date].sort_values(["date", "Tf"])
    f = f.groupby("date").head(2).copy()
    front = f.groupby("date").first()  # front-month contract
    px = f.set_index(["date", "Tf"]).px
    full = load_panel()
    full = full[full.date >= "2019-06-01"]
    curve = {d: g.sort_values("expiry") for d, g in full.groupby("date")}
    cal_l = list(ix.index)
    pos = {d: i for i, d in enumerate(cal_l)}

    def fwd(d, e):
        if d not in front.index:
            return np.nan
        Tf, fp = front.Tf[d], front.px[d]
        m = []
        for dd in cal_l[max(0, pos[d] - 10) : pos[d]]:
            if (dd, Tf) in px.index and dd in curve:
                g = curve[dd]
                m.append(np.interp(e.toordinal(), [t.toordinal() for t in g.expiry], np.log(g.F.values / px[(dd, Tf)])))
        return fp * np.exp(np.median(m)) if len(m) >= 5 else np.nan

    return fwd


def atm_avg(c, p, F, df):
    """Average the total standard deviations of put and call at the two strikes around F and interpolate."""
    ks = sorted(set(c.index) & set(p.index))
    v = {}
    for k in [k for k in ks if k <= F][-1:] + [k for k in ks if k >= F][:1]:
        q = [total_std(p[k], F, k, df, False), total_std(c[k], F, k, df, True)]
        v[k] = np.mean(q) ** 2  # missing if any inversion fails
    if not v or min(v) > F or max(v) < F:
        return np.nan
    a, b = min(v), max(v)
    return v[a] if a == b else v[a] + (v[b] - v[a]) * (F - a) / (b - a)


def build():
    pm = {"코스피200 옵션": "M", "코스피200 위클리(목) 옵션": "WT", "코스피200 위클리(월) 옵션": "WM"}
    days = {d.strftime("%Y%m%d") for d in need}
    parts = []
    for o in pd.read_csv(
        P("k200_options_regular.csv.gz"),
        dtype=str,
        encoding="utf-8-sig",
        chunksize=500000,
        usecols=[
            "BAS_DD",
            "PROD_NM",
            "ISU_NM",
            "TDD_CLSPRC",
            "IMP_VOLT",
            "NXTDD_BAS_PRC",
            "ACC_TRDVOL",
            "ACC_OPNINT_QTY",
        ],
    ):
        o = o[o.BAS_DD.isin(days)]
        if o.empty:
            continue
        o = o.copy()
        x = o.ISU_NM.str.extract(r"^(\S+)\s+([CP])\s+(\S+)\s+([\d.,]+)")
        o["kind"], o["code"], o["K"] = x[1], x[2], num(x[3])
        o["prod"] = o.PROD_NM.map(pm)
        v = num(o.ACC_TRDVOL)
        cl = num(o.TDD_CLSPRC)
        o["price"] = np.where((v > 0) & cl.notna(), cl, num(o.NXTDD_BAS_PRC))
        o["iv"] = num(o.IMP_VOLT)
        o["oi"] = num(o.ACC_OPNINT_QTY).fillna(0)
        o["date"] = pd.to_datetime(o.BAS_DD)
        parts.append(o[["date", "prod", "code", "kind", "K", "price", "iv", "oi"]])
    o = pd.concat(parts, ignore_index=True).dropna(subset=["kind", "code", "K", "prod"])
    # expiry dates by the exchange rule, matched with the expiries in the panel
    cal = set(ix.index)
    last = ix.index[-1]

    def rule(prod, code):
        try:
            if prod == "M":
                y, m, wd, n = int(code[:4]), int(code[4:6]), 3, 2
            else:
                y, m, wd, n = 2000 + int(code[:2]), int(code[2:4]), 3 if prod == "WT" else 0, int(code[5:])
            d = pd.Timestamp(y, m, 1)
        except ValueError:
            return pd.NaT
        d += pd.Timedelta(days=(wd - d.weekday()) % 7 + 7 * (n - 1))
        while d <= last and d not in cal:
            d += pd.Timedelta(days=1 if prod == "WM" else -1)
        return d

    m = o[["prod", "code"]].drop_duplicates()
    m["expiry"] = [rule(a, b) for a, b in zip(m["prod"], m.code)]
    o = o.merge(m, on=["prod", "code"])
    o = o[(o.expiry > o.date) & (o.price > 0)]
    o["oi_cut"] = o.groupby("date").oi.transform(lambda s: s.quantile(0.10))
    fwd = futures_table()
    key = panel.set_index(["date", "expiry", "prod"])[["N", "tau", "F", "w", "r", "H"]]
    rows = []
    for (d, e, pr), g in o.groupby(["date", "expiry", "prod"]):
        if (d, e, pr) not in key.index:
            continue
        q = key.loc[(d, e, pr)]
        df = np.exp(-q.r * q.tau)
        S = ix.C[d]
        side = lambda h, col: (h[h.kind == "C"].groupby("K")[col].first(), h[h.kind == "P"].groupby("K")[col].first())
        c, p = side(g, "price")
        r = dict(date=d, expiry=e, prod=pr, N=int(q.N), H=int(q.H), F=q.F, w=q.w)
        r["w_chk"] = atm(c, p, pcp(c, p, S, df), df)
        ivc, ivp = side(g, "iv")
        r["w_krxiv"] = atm(
            c, p, q.F, df, iv=(ivp, ivc), tau=q.tau + 1 / 365
        )  # KRX counts one more calendar day to expiry
        h = g[g.oi > g.oi_cut]
        a, b = side(h, "price")
        f1 = pcp(a, b, S, df)
        r["w_oi"] = atm(a, b, f1, df) if np.isfinite(f1) else np.nan
        h = g[(g.K / S - 1).abs() <= 0.05]
        a, b = side(h, "price")
        f1 = pcp(a, b, S, df)
        r["w_atm5"] = atm(a, b, f1, df) if np.isfinite(f1) else np.nan
        r["F_fut"] = fwd(d, e)
        ok = np.isfinite(r["F_fut"])
        r["w_fut"] = atm(c, p, r["F_fut"], df) if ok else np.nan
        r["w_futavg"] = atm_avg(c, p, r["F_fut"], df) if ok else np.nan
        r["w_pcpavg"] = atm_avg(c, p, q.F, df)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(DERIVED / "panel_measures.csv.gz", index=False)
    return out


if not (DERIVED / "panel_measures.csv.gz").exists() or "rebuild" in sys.argv:
    build()
Q = pd.read_csv(DERIVED / "panel_measures.csv.gz", parse_dates=["date", "expiry"])
print("[check] %d rows; max |difference| from the main w %.2e" % (len(Q), (Q.w_chk - Q.w).abs().max()))
fr = Q.F_fut / Q.F - 1
print(
    "Futures-based F / parity F - 1: median %.4f%%, 5th to 95th percentile [%.3f%%, %.3f%%]"
    % (100 * fr.median(), 100 * fr.quantile(0.05), 100 * fr.quantile(0.95))
)
for c in ("w_krxiv", "w_oi", "w_atm5", "w_fut", "w_futavg", "w_pcpavg"):
    z = np.sqrt(Q[c] / Q.w)
    print(
        "  %-8s missing %d, IV ratio: median %.4f, 5th to 95th percentile [%.3f, %.3f], correlation %.4f"
        % (c, Q[c].isna().sum(), z.median(), z.quantile(0.05), z.quantile(0.95), np.sqrt(Q[c]).corr(np.sqrt(Q.w)))
    )
by = {d: g for d, g in Q.groupby("date")}


def fit(d, col="w", theta=0.0, nmin=0):
    g = by.get(d)
    if g is None:
        return np.nan, np.nan
    g = g[(g.N > nmin) & g[col].notna()]
    if g.N.nunique() < 2:
        return np.nan, np.nan
    a, e = fit_line(g.N + theta * g.H, g[col])
    return (a, e) if a > 0 else (np.nan, np.nan)


def refit(df, **kw):
    df = df.copy()
    ae = [fit(d, **kw) for d in df.eve_day]
    df["a"] = [x[0] for x in ae]
    df["k"] = [x[1] / x[0] if x[0] > 0 else np.nan for x in ae]
    return df.dropna(subset=["k"])


def summarize(ev, pl, keys=KEYS, week=False):
    rng = np.random.default_rng(19)
    for d in (ev, pl):
        d["y"] = d.reaction_day.map(RV) / d.a - 1
        d["week"] = d.eve_day.dt.to_period("W-SUN").astype(str)
    ev, pl = ev.dropna(subset=["k", "y"]).copy(), pl.dropna(subset=["k", "y"]).copy()
    if week:
        keys = ["week"]
    for c in ("k", "y"):
        lo, hi = pd.concat([ev[c], pl[c]]).quantile([0.01, 0.99])
        ev[c + "w"] = ev[c].clip(lo, hi)
        pl[c + "w"] = pl[c].clip(lo, hi)
    x = ev.join(pl.groupby(keys)[["kw", "yw"]].mean(), on=keys, rsuffix="_pl").dropna(subset=["kw_pl"])
    x["kx"] = x.kw - x.kw_pl
    x["yx"] = x.yw - x.yw_pl
    x["prem"] = x.kx - x.yx
    typ = []
    for t in TYPES:
        a = ev[ev.event_type == t]
        xt = x[x.event_type == t]
        if week:
            p = stats.wilcoxon(xt.kx, alternative="greater", zero_method="zsplit").pvalue if len(xt) > 5 else np.nan
            n = len(xt)
        else:
            m = pl[pl.set_index(keys).index.isin(list(a.set_index(keys).index))]
            p = stats.mannwhitneyu(a.k, m.k, alternative="greater").pvalue
            n = len(a)
        b = xt.kx.values[rng.integers(0, len(xt), (4000, len(xt)))].mean(1)
        typ.append(
            dict(
                event_type=t,
                n=n,
                k_med=a.k.median(),
                p=p,
                kx=xt.kx.mean(),
                kx_lo=np.quantile(b, 0.025),
                kx_hi=np.quantile(b, 0.975),
            )
        )
    typ = pd.DataFrame(typ).merge(mean_tests(ev, pl, keys), on="event_type")
    xv, yv = x.kx.values, x.yx.values
    s = np.cov(xv, yv)[0, 1] / np.var(xv, ddof=1)
    u_ = yv - yv.mean() - s * (xv - xv.mean())
    se = np.sqrt(len(x) / (len(x) - 2) * np.sum(((xv - xv.mean()) * u_) ** 2)) / np.sum((xv - xv.mean()) ** 2)
    b = x.prem.values[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    u, bk = x[x.event_type.isin(US)].kx.values, x[x.event_type == "BOK"].kx.values
    g = u[rng.integers(0, len(u), (5000, len(u)))].mean(1) - bk[rng.integers(0, len(bk), (5000, len(bk)))].mean(1)
    return (
        dict(
            n=len(x),
            n_pl=len(pl),
            slope=s,
            slope_se=se,
            prem=x.prem.mean(),
            prem_lo=np.quantile(b, 0.025),
            prem_hi=np.quantile(b, 0.975),
            gap=u.mean() - bk.mean(),
            gap_lo=np.quantile(g, 0.025),
            gap_hi=np.quantile(g, 0.975),
        ),
        typ,
    )


# ---------- estimate of theta ----------
def theta_hat():
    days = [d for d in PL.eve_day if d in by and by[d].N.nunique() >= 3]
    grid = np.arange(-0.30, 1.501, 0.05)
    S = np.zeros((len(days), len(grid)))
    for i, d in enumerate(days):
        g = by[d]
        y = g.w.values / g.w.mean()
        for j, th in enumerate(grid):
            x_ = (g.N + th * g.H).values
            a, e = fit_line(x_, y)
            S[i, j] = ((y - a * x_ - e) ** 2).sum()
    S = np.minimum(S, np.quantile(S, 0.99, axis=0))  # limit outliers by date
    mon = pd.Series(days).dt.to_period("M").astype(str).values
    ids = np.unique(mon)
    rng = np.random.default_rng(7)
    M = np.array([S[mon == q].sum(0) for q in ids])
    b = [grid[M[rng.integers(0, len(ids), len(ids))].sum(0).argmin()] for _ in range(2000)]
    return (
        grid[S.sum(0).argmin()],
        np.quantile(b, [0.025, 0.975]),
        len(days),
        dict(zip(grid.round(2), S.sum(0).round(4))),
    )


th, ci, nd, prof = theta_hat()
print("theta estimated: %.2f [%.2f, %.2f] (%d placebo eves)" % (th, *ci, nd))
print("  objective:", {k: v for k, v in prof.items() if round(k * 100) % 25 == 0})
RUN = [
    ("base", {}, {}),
    ("pl_none", {}, dict(keys=["segment"])),
    ("pl_wd", {}, dict(keys=["segment", "wd"])),
    ("pl_week", {}, dict(week=True)),
    ("theta_hat", dict(theta=th), {}),
    ("calendar", dict(theta=1.0), {}),
    ("no_N1", dict(nmin=1), {}),
    ("no_N2", dict(nmin=2), {}),
    ("no_N3", dict(nmin=3), {}),
    ("krx_iv", dict(col="w_krxiv"), {}),
    ("oi10", dict(col="w_oi"), {}),
    ("atm5", dict(col="w_atm5"), {}),
    ("fut_F", dict(col="w_fut"), {}),
    ("fut_avg", dict(col="w_futavg"), {}),
    ("pcp_avg", dict(col="w_pcpavg"), {}),
]
R, T = [], []
for name, fk, sk in RUN:
    s, t = summarize(refit(EV, **fk), refit(PL, **fk), **sk)
    s["variant"] = name
    t["variant"] = name
    R.append(s)
    T.append(t)
R = pd.DataFrame(R).set_index("variant")
T = pd.concat(T)
R["theta_hat"] = th
R.to_csv("tableS3_part2.csv")
T.to_csv("tableS3_part2_types.csv", index=False)
pd.set_option("display.width", 250)
print(R.drop(columns="theta_hat").round(3).to_string())
for c in ("n", "mean", "p_mean", "k_med", "p", "kx"):
    print("\n--", c)
    print(
        T.pivot(index="variant", columns="event_type", values=c)[TYPES]
        .reindex(R.index)
        .round(4 if c == "p" else 3)
        .to_string()
    )
b = T[T.event_type == "BOK"].set_index("variant")
print("\nBank of Korea excess k [95% CI]")
print(b[["kx", "kx_lo", "kx_hi"]].round(3).T.to_string())
