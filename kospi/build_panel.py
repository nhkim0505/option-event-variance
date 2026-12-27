"""At-the-money total variance by date and expiry (Section 4.2).

Input : k200_options_regular.csv.gz, k200_index.csv.gz, rates_daily.csv
Output: panel_atm.csv.gz (date, expiry, prod, N trading days, tau, F, w = total variance, atm_iv, n_k, r, n_tr)
- price: close if the series traded, otherwise the next-day base price
- discount rate: 91-day CD rate, last available value
- forward: median of the put-call parity forwards of the five strikes closest to the index close
- total variance: Black (1976) implied variance of the out-of-the-money put below and call above the forward,
  interpolated linearly to the forward
- expiry date: last listing day within the sample; for expiries after the end of the sample the exchange rule
  (second Thursday or the n-th Thursday, moved to the previous trading day on holidays; n-th Monday, moved to the
  next trading day). The rule reproduces every expiry inside the sample
"""

import datetime as dt

import numpy as np
import pandas as pd
from common import DERIVED, P
from scipy.optimize import brentq
from scipy.stats import norm

NMAX_KEEP = 45

# read only the columns needed, 500,000 rows at a time, to limit memory use
_PM = {"코스피200 옵션": "M", "코스피200 위클리(목) 옵션": "WT", "코스피200 위클리(월) 옵션": "WM"}
_chunks = []
for o in pd.read_csv(
    P("k200_options_regular.csv.gz"),
    dtype=str,
    chunksize=500000,
    usecols=["BAS_DD", "PROD_NM", "ISU_NM", "TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL"],
):
    o["date"] = pd.to_datetime(o.BAS_DD)
    for c in ("TDD_CLSPRC", "NXTDD_BAS_PRC", "ACC_TRDVOL"):
        o[c] = pd.to_numeric(o[c].str.replace(",", ""), errors="coerce")
    o["traded"] = (o.ACC_TRDVOL > 0) & o.TDD_CLSPRC.notna()
    o["price"] = np.where(o.traded, o.TDD_CLSPRC, o.NXTDD_BAS_PRC)
    parts = o.ISU_NM.str.extract(r"^(\S+)\s+([CP])\s+(\S+)\s+([\d.,]+)")
    o["kind"], o["code"] = parts[1], parts[2]
    o["K"] = pd.to_numeric(parts[3].str.replace(",", ""), errors="coerce")
    o["prod"] = o.PROD_NM.map(_PM)
    o = o.dropna(subset=["kind", "code", "K", "prod"])
    _chunks.append(o[["date", "prod", "code", "kind", "K", "price", "traded"]])
o = pd.concat(_chunks, ignore_index=True)
del _chunks

idx = pd.read_csv(P("k200_index.csv.gz"), dtype=str)
cal = sorted(pd.to_datetime(idx.BAS_DD.unique()))
cal = [d.date() for d in cal]
last_data = cal[-1]
extra = [
    d.date()
    for d in pd.bdate_range(pd.Timestamp(last_data) + pd.Timedelta(days=1), "2029-12-31")
    if d.strftime("%m%d") not in ("1225", "1231", "0101")
]
cal_ext = cal + extra
cal_set = set(cal_ext)
pos = {d: i for i, d in enumerate(cal_ext)}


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
    step = (
        1 if prod == "WM" else -1
    )  # Monday weeklies move to the next trading day on holidays, the others to the previous one
    while d not in cal_set:
        d += dt.timedelta(days=step)
    return d


emp = o.groupby(["prod", "code"]).date.max().dt.date
ex = []
for (prod, code), last in emp.items():
    r = rule_expiry(prod, code)
    ex.append((prod, code, r, last, last if last < last_data else r))
ex = pd.DataFrame(ex, columns=["prod", "code", "rule", "last", "expiry"])
inside = ex[ex["last"] < last_data]
mm = inside[inside.rule != inside["last"]]
print("expiries", len(ex), "inside the sample", len(inside), "rule differs from the last listing day", len(mm))
if len(mm):
    print(mm.to_string())
ex = ex.dropna(subset=["expiry"])
o = o.merge(ex[["prod", "code", "expiry"]], on=["prod", "code"])
o["expiry"] = pd.to_datetime(o.expiry)
o = o[(o.expiry > o.date) & ((o.expiry - o.date).dt.days <= 75) & (o.price > 0)]

rt = pd.read_csv(P("rates_daily.csv"), dtype={"date": str})
rt["date"] = pd.to_datetime(rt.date)
cd = rt.set_index("date").cd91.astype(float).reindex(pd.to_datetime(cal)).ffill().bfill() / 100
cd = cd.fillna(0.03)
spot = (
    idx[idx.IDX_NM == "코스피 200"]
    .assign(date=lambda x: pd.to_datetime(x.BAS_DD))
    .set_index("date")
    .CLSPRC_IDX.str.replace(",", "")
    .astype(float)
    .to_dict()
)


def total_std(price, F, K, df, call):
    intrinsic = df * max((F - K) if call else (K - F), 0.0)
    if not np.isfinite(price) or price <= intrinsic + 1e-6:
        return np.nan

    def f(s):
        d1 = (np.log(F / K) + 0.5 * s * s) / s
        d2 = d1 - s
        if call:
            return df * (F * norm.cdf(d1) - K * norm.cdf(d2)) - price
        return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1)) - price

    try:
        return brentq(f, 1e-6, 3.0)
    except ValueError:
        return np.nan


rows = []
for i, ((d, e, prod), g) in enumerate(o.groupby(["date", "expiry", "prod"], sort=True)):
    N = pos[e.date()] - pos[d.date()]
    if N > NMAX_KEEP:
        continue
    tau = (e - d).days / 365.0
    r = float(cd.get(d, 0.03))
    df = np.exp(-r * tau)
    c = g[g.kind == "C"].groupby("K").price.first()
    p = g[g.kind == "P"].groupby("K").price.first()
    c_tr = g[g.kind == "C"].groupby("K").traded.first()
    p_tr = g[g.kind == "P"].groupby("K").traded.first()
    ks = sorted(set(c.index) & set(p.index))
    if len(ks) < 3:
        continue
    diff = np.array([c[k] - p[k] for k in ks])
    # Forward: median of the parity forwards of the five strikes closest to the index close.
    # Choosing strikes by the index and not by the smallest |C - P|, together with the median, keeps isolated erroneous
    # trades (for example 2019-04-10, May expiry) from distorting the forward.
    S = spot.get(d, np.nan)
    anchor = S if np.isfinite(S) else ks[int(np.argmin(np.abs(diff)))]
    # ties are broken toward the lower strike (stable sort, strikes ascending)
    order = np.argsort(np.abs(np.array(ks) - anchor), kind="stable")[:5]
    F = float(np.median([ks[j] + diff[j] / df for j in order]))
    pts = []
    for k in [k for k in ks if k <= F][-2:]:
        s = total_std(p[k], F, k, df, call=False)
        if np.isfinite(s):
            pts.append((k, s * s))
    for k in [k for k in ks if k >= F][:2]:
        s = total_std(c[k], F, k, df, call=True)
        if np.isfinite(s):
            pts.append((k, s * s))
    pts = sorted(set(pts))
    lo = [q for q in pts if q[0] <= F]
    hi = [q for q in pts if q[0] >= F]
    if not lo or not hi:
        continue
    (k1, w1), (k2, w2) = lo[-1], hi[0]
    w = w1 if k2 == k1 else w1 + (w2 - w1) * (F - k1) / (k2 - k1)
    n_tr = int(bool(p_tr.get(k1, False))) + int(
        bool(c_tr.get(k2, False))
    )  # how many of the two options used in the interpolation traded that day (liquidity filter in Table S3)
    rows.append((d, e, prod, N, tau, F, w, len(ks), r, n_tr))
    if i % 5000 == 0:
        print(" ", d.date(), flush=True)

panel = pd.DataFrame(rows, columns=["date", "expiry", "prod", "N", "tau", "F", "w", "n_k", "r", "n_tr"])
# one row per date and expiry
panel = panel.sort_values(["date", "expiry", "n_k"], ascending=[True, True, False]).drop_duplicates(["date", "expiry"])
panel["atm_iv"] = np.sqrt(panel.w / panel.tau)
panel.to_csv(DERIVED / "panel_atm.csv.gz", index=False)
print(
    panel.groupby(panel.date.dt.year)
    .agg(days=("date", "nunique"), rows=("w", "size"), exp_per_day_N30=("N", lambda x: (x <= 30).sum()))
    .to_string()
)
print(panel.atm_iv.describe().round(3).to_string())
