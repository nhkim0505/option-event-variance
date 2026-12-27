"""Model-free and SSVI total variance by date and expiry (Section S4).

Input : k200_options_regular.csv.gz, k200_index.csv.gz, panel_atm.csv.gz (forward, rate, and maturity)
Output: panel_modelfree.csv.gz
- w_mf_raw : discrete sum over all listed out-of-the-money strikes (VIX formula)
- w_mf_liq : the same over strikes with volume or open interest
- w_mf_corr: corrected for truncation. Implied total variance is interpolated in log-moneyness over the liquid
             strikes, extended flat beyond the outermost ones, and integrated on a fine grid
- w_ssvi   : at-the-money total variance of an SSVI surface fitted to all maturities of a day,
             v(x; theta) = theta/2 * (1 + rho*phi*x + sqrt((phi*x + rho)^2 + 1 - rho^2)), phi = eta/sqrt(theta)
- cover_lo, cover_hi: distance to the outermost liquid strike in units of sqrt(w_atm)
"""

import numpy as np
import pandas as pd
from common import DERIVED, P, load_panel
from scipy.optimize import least_squares
from scipy.special import ndtr

TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

NMAX_KEEP = 45
panel = load_panel()
panel = panel[panel.N <= NMAX_KEEP]

o = pd.read_csv(
    P("k200_options_regular.csv.gz"),
    dtype=str,
    usecols=["BAS_DD", "PROD_NM", "ISU_NM", "TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL", "ACC_OPNINT_QTY"],
)
o["date"] = pd.to_datetime(o.BAS_DD)
o = o[o.date.isin(panel.date.unique())]
for c in ("TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL", "ACC_OPNINT_QTY"):
    o[c] = pd.to_numeric(o[c].str.replace(",", ""), errors="coerce")
o["price"] = np.where((o.ACC_TRDVOL > 0) & o.TDD_CLSPRC.notna(), o.TDD_CLSPRC, o.NXTDD_BAS_PRC)
o["liq"] = (o.ACC_TRDVOL.fillna(0) > 0) | (o.ACC_OPNINT_QTY.fillna(0) > 0)
parts = o.ISU_NM.str.extract(r"^(\S+)\s+([CP])\s+(\S+)\s+([\d.,]+)")
o["kind"], o["code"] = parts[1], parts[2]
o["K"] = pd.to_numeric(parts[3].str.replace(",", ""), errors="coerce")
o["prod"] = o.PROD_NM.map({"코스피200 옵션": "M", "코스피200 위클리(목) 옵션": "WT", "코스피200 위클리(월) 옵션": "WM"})
o = o.dropna(subset=["kind", "code", "K", "prod"])
o = o[["date", "prod", "code", "kind", "K", "price", "liq"]]
print("option rows", len(o), flush=True)

# expiry dates as in build_panel.py
import datetime as dt

idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
cal = [d.date() for d in sorted(pd.to_datetime(idx.BAS_DD.unique()))]
last_data = cal[-1]
extra = [
    d.date()
    for d in pd.bdate_range(pd.Timestamp(last_data) + pd.Timedelta(days=1), "2029-12-31")
    if d.strftime("%m%d") not in ("1225", "1231", "0101")
]
cal_set = set(cal + extra)


def nth_weekday(y, m, weekday, n):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    d += dt.timedelta(weeks=n - 1)
    return d if d.month == m else None


def rule_expiry(prod, code):
    try:
        if prod == "M":
            d = nth_weekday(int(code[:4]), int(code[4:6]), 3, 2)
        else:
            d = nth_weekday(2000 + int(code[:2]), int(code[2:4]), 3 if prod == "WT" else 0, int(code[5:]))
    except ValueError:
        return None
    if d is None:
        return None
    step = 1 if prod == "WM" else -1
    while d not in cal_set:
        d += dt.timedelta(days=step)
    return d


allo = pd.read_csv(P("k200_options_regular.csv.gz"), dtype=str, usecols=["BAS_DD", "PROD_NM", "ISU_NM"])
allo["prod"] = allo.PROD_NM.map(
    {"코스피200 옵션": "M", "코스피200 위클리(목) 옵션": "WT", "코스피200 위클리(월) 옵션": "WM"}
)
allo["code"] = allo.ISU_NM.str.extract(r"^\S+\s+[CP]\s+(\S+)")[0]
emp = allo.dropna(subset=["prod", "code"]).groupby(["prod", "code"]).BAS_DD.max()
del allo
ex = []
for (prod, code), last in emp.items():
    last = pd.Timestamp(last).date()
    ex.append((prod, code, pd.Timestamp(last if last < last_data else rule_expiry(prod, code))))
ex = pd.DataFrame(ex, columns=["prod", "code", "expiry"]).dropna()
o = o.merge(ex, on=["prod", "code"])
o = o.merge(panel[["date", "expiry", "prod", "N", "tau", "F", "r", "w"]], on=["date", "expiry", "prod"])
o = o[o.price > 0]
o["df"] = np.exp(-o.r * o.tau)
print("option rows matched with the panel", len(o), flush=True)


def black_fwd(F, K, s, call):
    """Undiscounted Black price; s is the total standard deviation."""
    s = np.maximum(s, 1e-8)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    c = F * ndtr(d1) - K * ndtr(d2)
    return np.where(call, c, c - F + K)


# vectorized implied total standard deviation (bisection)
fp = (o.price / o.df).values
F_, K_ = o.F.values, o.K.values
call = (o.kind == "C").values
intr = np.where(call, np.maximum(F_ - K_, 0), np.maximum(K_ - F_, 0))
lo, hi = np.full(len(o), 1e-5), np.full(len(o), 2.0)
valid = fp > intr + 1e-9
for _ in range(55):
    mid = 0.5 * (lo + hi)
    pm = black_fwd(F_, K_, mid, call)
    up = pm > fp
    hi = np.where(up, mid, hi)
    lo = np.where(up, lo, mid)
o["s"] = np.where(valid, 0.5 * (lo + hi), np.nan)
o["otm"] = np.where(call, K_ >= F_, K_ <= F_)
print("implied volatilities done", flush=True)


def mf_discrete(g, F, r, tau):
    """Discrete VIX-type sum for one expiry; g has the columns price, K, kind."""
    c = g[g.kind == "C"].groupby("K").price.first()
    p = g[g.kind == "P"].groupby("K").price.first()
    ks = np.array(sorted(set(c.index) | set(p.index)))
    below = ks[ks <= F]
    if len(below) == 0:
        return np.nan
    K0 = below.max()
    Q = []
    for k in ks:
        if k < K0:
            q = p.get(k, np.nan)
        elif k > K0:
            q = c.get(k, np.nan)
        else:
            q = np.nanmean([c.get(k, np.nan), p.get(k, np.nan)])
        Q.append(q)
    Q = np.array(Q, float)
    ok = np.isfinite(Q)
    ks, Q = ks[ok], Q[ok]
    if len(ks) < 3:
        return np.nan
    dK = np.gradient(ks)
    return 2 * np.exp(r * tau) * np.sum(dK / ks**2 * Q) - (F / K0 - 1) ** 2


def mf_corr(x, v, F, w_atm):
    L = max(10 * np.sqrt(w_atm), 0.3)
    gx = np.linspace(-L, L, 2001)
    gv = np.interp(gx, x, v)  # flat extension beyond the outermost strikes
    K = F * np.exp(gx)
    callm = gx > 0
    pr = black_fwd(F, K, np.sqrt(gv), callm)
    integrand = 2 * pr / K**2 * K  # dK = K dx
    return TRAPZ(integrand, gx)


def ssvi_v(x, th, rho, eta):
    ph = eta / np.sqrt(th)
    return th / 2 * (1 + rho * ph * x + np.sqrt((ph * x + rho) ** 2 + 1 - rho**2))


rows = []
G = o.groupby("date", sort=True)
for n_, (d, gd) in enumerate(G):
    slices = []
    for (e, prod), g in gd.groupby(["expiry", "prod"]):
        F, r, tau, N, w_atm = g.F.iloc[0], g.r.iloc[0], g.tau.iloc[0], g.N.iloc[0], g.w.iloc[0]
        rec = dict(date=d, expiry=e, prod=prod, N=N, tau=tau, w_atm=w_atm, w_mf_raw=mf_discrete(g, F, r, tau))
        gl = g[g.liq | (g.K == g.K[g.K <= F].max())]
        rec["w_mf_liq"] = mf_discrete(gl, F, r, tau)
        q = g[g.otm & g.liq & g.s.notna()].sort_values("K")
        x = np.log(q.K.values / F)
        v = q.s.values**2
        _, iu = np.unique(x, return_index=True)
        x, v = x[iu], v[iu]
        rec["n_otm"], rec["n_liq"] = int(g.otm.sum()), len(x)
        sd = np.sqrt(w_atm)
        rec["cover_lo"] = -x.min() / sd if len(x) else np.nan
        rec["cover_hi"] = x.max() / sd if len(x) else np.nan
        rec["w_mf_corr"] = mf_corr(x, v, F, w_atm) if len(x) >= 3 and x.min() < 0 < x.max() else np.nan
        sel = np.abs(x) <= 3 * sd
        slices.append((rec, x[sel], v[sel]))
        rows.append(rec)
    # SSVI: one day at a time
    use = [(i, xs, vs) for i, (rec, xs, vs) in enumerate(slices) if len(xs) >= 3]
    for rec, _, _ in slices:
        rec["w_ssvi"] = np.nan
    if len(use) >= 1:
        th0 = np.array([slices[i][0]["w_atm"] for i, _, _ in use])

        def resid(p):
            th = np.exp(p[: len(use)])
            rho = np.tanh(p[-2])
            eta = np.exp(p[-1])
            out = [(ssvi_v(xs, th[j], rho, eta) - vs) / th[j] for j, (_, xs, vs) in enumerate(use)]
            return np.concatenate(out)

        p0 = np.r_[np.log(th0), np.arctanh(-0.4), np.log(0.5)]
        try:
            fit = least_squares(resid, p0, method="trf", max_nfev=300)
            th = np.exp(fit.x[: len(use)])
            for j, (i, _, _) in enumerate(use):
                slices[i][0]["w_ssvi"] = th[j]
                slices[i][0]["ssvi_rho"] = np.tanh(fit.x[-2])
                slices[i][0]["ssvi_eta"] = np.exp(fit.x[-1])
        except Exception:
            pass
    if n_ % 500 == 0:
        print(" ", d.date(), flush=True)

mf = pd.DataFrame(rows)
mf.to_csv(DERIVED / "panel_modelfree.csv.gz", index=False)
pd.set_option("display.width", 200)
for c in ("w_mf_raw", "w_mf_liq", "w_mf_corr", "w_ssvi"):
    r_ = mf[c] / mf.w_atm
    print(
        "%-10s missing %.3f  median w/w_atm %.3f  (1st and 99th percentile: %.3f, %.3f)"
        % (c, mf[c].isna().mean(), r_.median(), r_.quantile(0.01), r_.quantile(0.99))
    )
print(mf.groupby("prod")[["n_otm", "n_liq", "cover_lo", "cover_hi"]].median().round(2).to_string())
