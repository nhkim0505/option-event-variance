"""The same U.S. releases in S&P 500 and KOSPI 200 options (Section 6.7, Table 9, Section S11, Table S5).

KOSPI 200: w(N) = a*N + e as in the main analysis. S&P 500: expiries are so dense that other releases inside the maturity
window distort the line, so every later U.S. release gets a step term (specification 'step'):
    w(N) = a*N + e + sum_m e_m * 1{N >= n_m},  n_m = trading days to the m-th later release,
with observations divided by N. 'simple' is the estimator of the main analysis; 'alldays' estimates the mean variance by
event type from all trading days, as in Section S6.
Placebo cells: market segment (S&P 500: before and after 2022-05-11) x weekday x calendar gap. k and y are winsorized at the
1st and 99th percentiles by market. Columns ending in _nw are not winsorized. Confidence intervals come from a bootstrap over
calendar months that draws the same months in both markets and recomputes the placebo means.
Input : spx_panel.csv.gz, spx_events.csv, event_calendar.csv, panel_atm.csv.gz, k200_index.csv.gz; spy_price.csv and calendar.csv
        in the folder --data
Output: results/spx_*.csv, results/spx_log.txt
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kospi"))
from common import DATA, DERIVED, RESULTS, P, load_index, load_panel  # noqa: E402

SAMPLE_END = pd.Timestamp("2026-12-18")  # end of both samples in this comparison
US = ["NFP", "CPI", "FOMC"]
KR = ["BOK", "SSG", "SSF", "HYX"]
KEYS = ["segment", "wd", "gap"]
START = pd.Timestamp("2019-09-23")
T = pd.Timestamp


def least_squares(X, y):
    """Least squares without sign restrictions."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ---------------- one market: table of events and placebo eves ----------------
class Market:
    def __init__(s, name, panel, rv, cal, seg, near_types):
        s.name, s.rv, s.cal, s.seg, s.near_types = name, rv, list(cal), seg, near_types
        s.pos = {d: i for i, d in enumerate(s.cal)}
        s.by = {d: g for d, g in panel.groupby("date")}
        s.closures = []  # (unscheduled closure, date announced): counted as a trading day before the announcement
        s.epos = np.array(
            [], int
        )  # events with step terms (positions of the reaction days); empty = estimator of the main analysis

    def fit(s, d, nmax=30, nmin=1, grid=None, step=True):
        g = s.by.get(d)
        if g is None:
            return None
        g = g[(g.N <= nmax) & (g.N >= nmin)]
        if (
            grid is not None
        ):  # keep only maturities like those in Korea: for each target N the closest expiry (difference of at most 1)
            if not len(grid) or not len(g):
                return None
            n = g.N.values
            j = sorted({int(np.argmin(abs(n - t))) for t in grid if abs(n - t).min() <= 1})
            g = g.iloc[j]
        if g.N.nunique() < 2:
            return None
        N = g.N.values.astype(float)
        X = [N, np.ones(len(g))]
        mixed = 0
        if step and len(s.epos):
            n = s.epos - s.pos[d]
            seen = {tuple(X[1])}
            for c, known in s.closures:
                if d < known:
                    n = n + (s.epos >= next(i for i, x in enumerate(s.cal) if x > c)) * (n > 0)
            mixed = int(
                ((n > 1) & (n <= N.min())).any()
            )  # another release before the first expiry cannot be separated from the intercept
            for m in n[(n > 1) & (n <= nmax)]:
                c = (N >= m).astype(float)
                if c.any() and tuple(c) not in seen:
                    X.append(c)
                    seen.add(tuple(c))
        X = np.column_stack(X)
        if X.shape[0] < X.shape[1]:
            return None
        b = least_squares(X / N[:, None], g.w.values / N) if step and len(s.epos) else least_squares(X, g.w.values)
        a, e = b[0], b[1]
        return (
            None
            if a <= 0
            else dict(a=a, e=e, k=e / a, n_exp=len(g), N_min=int(N.min()), n_step=X.shape[1] - 2, mixed=mixed)
        )

    def row(s, eve, rea, **kw):
        f = s.fit(eve, **kw)
        if f is None:
            return None
        i = s.pos[rea]
        r = dict(
            eve_day=eve,
            reaction_day=rea,
            segment=s.seg(rea),
            wd=eve.weekday(),
            gap=(rea - eve).days,
            ym=eve.strftime("%Y-%m"),
            **f,
        )
        for h, c in ((-1, "ym1"), (0, "y"), (1, "yp1")):
            r[c] = s.rv.get(s.cal[i + h], np.nan) / f["a"] - 1 if 0 <= i + h < len(s.cal) else np.nan
        return r

    def build(s, ev, start=START, grids=None, **kw):
        """ev has event_type, eve, reaction, overlap. Returns the event and placebo tables; x_* are net of the placebo cell mean."""
        grids = grids or {}
        g = lambda d: dict(kw, grid=grids[d]) if d in grids else dict(kw, grid=[]) if grids else kw
        near = set()
        for d in ev[ev.event_type.isin(s.near_types)].reaction:
            i = s.pos[d]
            near.update(s.cal[max(0, i - 1) : i + 2])
        E = []
        for r in ev[ev.reaction >= start].itertuples():
            f = s.row(r.eve, r.reaction, **g(r.eve))
            if f:
                E.append(dict(event_type=r.event_type, id=r.id, overlap=r.overlap, **f))
        L = [s.row(a, b, **g(a)) for a, b in zip(s.cal[:-1], s.cal[1:]) if b >= start and b not in near]
        E, L = pd.DataFrame(E), pd.DataFrame([x for x in L if x])
        for c in ("k", "y", "ym1", "yp1"):
            lo, hi = pd.concat([E[c], L[c]]).quantile([0.01, 0.99])
            E[c + "w"], L[c + "w"] = E[c].clip(lo, hi), L[c].clip(lo, hi)
        L = L.dropna(subset=["yw"])
        L["cell"] = L[KEYS].astype(str).agg("|".join, axis=1)
        E["cell"] = E[KEYS].astype(str).agg("|".join, axis=1)
        E = E[E.cell.isin(L.cell)].dropna(subset=["yw"]).copy()
        b = L.groupby("cell")[["kw", "yw", "ym1w", "yp1w", "k", "y"]].mean()
        for c in b:
            E["x_" + c] = E[c] - E.cell.map(b[c])
        return E, L


# ---------------- bootstrap over months ----------------
class Boot:
    def __init__(s, months, B=5000, seed=34):
        s.m = sorted(months)
        s.i = {m: j for j, m in enumerate(s.m)}
        s.W = np.random.default_rng(seed).multinomial(len(s.m), np.ones(len(s.m)) / len(s.m), size=B).astype(float)

    def mean(s, E, L, cols):
        """Bootstrap distribution (B x columns) of event means net of the matched placebo mean."""
        cells = sorted(E.cell.unique())
        ci = {c: j for j, c in enumerate(cells)}
        L = L[L.cell.isin(ci)]
        M, C = len(s.m), len(cells)
        n = np.zeros((M, C))
        np.add.at(n, (E.ym.map(s.i), E.cell.map(ci)), 1)
        nl = np.zeros((M, C))
        np.add.at(nl, (L.ym.map(s.i), L.cell.map(ci)), 1)
        NE, NL = s.W @ n, s.W @ nl
        out = []
        for c in cols:
            v = np.zeros(M)
            np.add.at(v, E.ym.map(s.i), E[c])
            u = np.zeros((M, C))
            np.add.at(u, (L.ym.map(s.i), L.cell.map(ci)), L[c])
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (s.W @ u) / NL
                fall = np.array(
                    [L[L.cell == q][c].mean() for q in cells]
                )  # an empty cell in a draw gets the mean of the original sample
                b = np.where(NL > 0, b, fall)
                out.append(((s.W @ v) - (NE * b).sum(1)) / NE.sum(1))
        return np.column_stack(out)


ci = lambda b: np.nanquantile(b, [0.025, 0.975])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    m = 0
    for r, j in enumerate(o):
        m = max(m, min(1, p[j] * (len(p) - r)))
        q[j] = m
    return q


def summary(M, E, L, types, bt, label):
    """By event type: rank test, implied and realized excess (day before, day, day after), premium with CIs, detectable effect"""
    R = []
    for t in types + (["U.S. three"] if set(US) <= set(types) else []):
        a = E[E.event_type.isin(US) if t == "U.S. three" else E.event_type == t]
        if len(a) < 5:
            continue
        m = L[L.cell.isin(a.cell)]
        r = dict(
            market=label,
            event_type=t,
            n=len(a),
            n_placebo=len(m),
            n_exp=a.n_exp.median(),
            k_med=a.k.median(),
            k_pos=(a.k > 0).mean(),
            k_med_pl=m.k.median(),
            p_mw=stats.mannwhitneyu(a.k, m.k, alternative="greater").pvalue,
        )
        b = bt.mean(a, L, ["kw", "yw", "ym1w", "yp1w", "k", "y"])
        for j, (c, q) in enumerate(
            (("x_kw", "implied"), ("x_yw", "realized"), ("x_ym1w", "realized_m1"), ("x_yp1w", "realized_p1"))
        ):
            r[q] = a[c].mean()
            r[q + "_lo"], r[q + "_hi"] = ci(b[:, j])
        z = b[:, 0] - b[:, 1]
        r["premium"] = r["implied"] - r["realized"]
        r["premium_lo"], r["premium_hi"] = ci(z)
        r["realized_nw"] = a.x_y.mean()
        r["premium_nw"] = a.x_k.mean() - a.x_y.mean()
        r["premium_nw_lo"], r["premium_nw_hi"] = ci(b[:, 4] - b[:, 5])  # not winsorized
        r["mde80"] = 2.80 * np.nanstd(z)
        r["p_implied_le0"] = np.mean(b[:, 0] <= 0)
        r["p_realized_le0"] = np.mean(b[:, 1] <= 0)
        r["raw_premium_event"] = (a.kw - a.yw).mean()
        r["raw_premium_placebo"] = (a.kw - a.yw).mean() - r["premium"]  # without subtracting placebo days
        R.append(r)
    R = pd.DataFrame(R)
    k = R.event_type.isin(types)
    R.loc[k, "p_holm"] = holm(R[k].p_mw)
    return R


def ols_fe(d, y, x):
    """Slope with event-type fixed effects and month-clustered standard error"""
    d = d.dropna(subset=[y, x])
    Y = d[y] - d.groupby("event_type")[y].transform("mean")
    X = d[x] - d.groupby("event_type")[x].transform("mean")
    b = (X * Y).sum() / (X * X).sum()
    u = Y - b * X
    g = (X * u).groupby(d.ym).sum()
    G = len(g)
    return b, np.sqrt((g**2).sum() * G / (G - 1)) / (X * X).sum(), len(d)


def all_days(M, ev, types, start, nmax=30, weekday=True, it=60):
    """Estimator of Section S6: w/N = a_t*(N + c + weekday effects + sum theta_type * releases)/N on all trading days, by
    alternating least squares. theta is the mean event variance by type in normal-day units."""
    n = len(M.cal)
    C = {t: np.zeros(n + 80) for t in types}
    for r in ev[ev.event_type.isin(types)].itertuples():
        C[r.event_type][M.pos[r.reaction]] += 1
    CS = {t: np.r_[0, np.cumsum(v)] for t, v in C.items()}
    dates = [d for d in M.by if d >= start and d in M.pos]
    D = []
    for d in dates:
        g = M.by[d]
        g = g[g.N <= nmax]
        i = M.pos[d]
        g = g.assign(N0=g.N0 if "N0" in g else g.N)
        g = g[i + g.N0 < n]
        if g.N.nunique() < 2:
            continue
        q = pd.DataFrame(dict(date=d, N=g.N.values.astype(float), w=g.w.values))
        j = i + 1 + g.N0.values
        for t in types:
            q[t] = CS[t][j] - CS[t][i + 1]
        if weekday:
            wd = np.array([x.weekday() for x in M.cal[i + 1 : i + 1 + int(g.N0.max())]])
            for k_ in (0, 1, 3, 4):
                q["wd%d" % k_] = [np.sum(wd[: int(m)] == k_) - np.sum(wd[: int(m)] == 2) for m in g.N0.values]
        D.append(q)
    D = pd.concat(D, ignore_index=True)
    D["ym"] = D.date.dt.strftime("%Y-%m")
    cols = ["c"] + types + (["wd0", "wd1", "wd3", "wd4"] if weekday else [])
    D["c"] = 1.0
    X = D[cols].values / D.N.values[:, None]
    y = D.w.values / D.N.values
    code = pd.factorize(D.date)[0]
    nd = code.max() + 1

    def solve(wt, b0=None, tol=1e-6):
        """wt: row weights (how often the month was drawn). a_t by least squares within dates, the common coefficients from the normal equations."""
        b = np.zeros(len(cols)) if b0 is None else b0.copy()
        W = wt[:, None] * X
        A = X.T @ W
        dead = np.bincount(code, wt, nd) == 0
        for _ in range(it):
            f = 1 + X @ b
            h = np.bincount(code, wt * f * f, nd)
            h[dead] = 1
            a_ = np.bincount(code, wt * f * y, nd) / h
            a_[dead] = 1
            nb = np.linalg.lstsq(A, W.T @ (y / a_[code] - 1), rcond=1e-10)[0]
            done = np.abs(nb - b).max() < tol
            b = nb
            if done:
                break
        return b

    return D, cols, solve


def all_days_table(M, ev, types, start, B=300, **kw):
    D, cols, solve = all_days(M, ev, types, start, **kw)
    b = solve(np.ones(len(D)))
    m = pd.factorize(D.ym)[0]
    G = m.max() + 1
    r = np.random.default_rng(34)
    bs = np.array([solve(np.bincount(r.integers(0, G, G), minlength=G)[m].astype(float), b, 1e-4) for _ in range(B)])
    k = [cols.index(t) for t in types]
    return pd.DataFrame(
        dict(
            market=M.name,
            event_type=types,
            theta=b[k],
            lo=np.quantile(bs[:, k], 0.025, 0),
            hi=np.quantile(bs[:, k], 0.975, 0),
            n_dates=D.date.nunique(),
        )
    )


# ---------------- data ----------------
def garman(o, d):
    return o**2 + 0.5 * np.log(d.High / d.Low) ** 2 - (2 * np.log(2) - 1) * np.log(d.Close / d.Open) ** 2


CLOSURES = [
    (T("2018-12-05"), T("2018-12-01")),
    (T("2025-01-09"), T("2024-12-30")),
]  # closures for national days of mourning and the dates on which they were announced


def clean_panel(P):
    """Cleaning rules fixed before the results were computed; they remove quote errors only.
    (1) forward more than 1% from the median of the day, or a range of more than 1% across the six strikes
    (2) ATM spread above 50%  (3) ATM IV below 40% of the median of the day
    Unscheduled closures are counted as trading days before they were announced; N0 is the actual number of trading days.
    """
    P = P.copy()
    g = P.groupby("date")
    bad = (
        ((P.F / g.F.transform("median") - 1).abs() > 0.01)
        | (P.F_range_bp > 100)
        | (P.spr > 0.5)
        | (np.sqrt(P.w / P.tau) < 0.4 * g.atm_iv.transform("median"))
    )
    drop = P[bad]
    P = P[~bad].copy()
    P["N0"] = P.N
    for c, known in CLOSURES:
        P.loc[(P.date < known) & (P.expiry >= c), "N"] += 1
    return P, drop


def load_spx(D, panel_file, start_cal="2017-01-03"):
    W = pd.read_csv(panel_file, parse_dates=["date", "expiry"])
    if "spr" in W:
        W, drop = clean_panel(W)
        print(
            f"Expiries dropped for quote errors: {len(drop)} ({drop.date.nunique()} days):",
            drop.groupby(drop.date.dt.date).size().to_dict(),
        )
    cal = [d for d in pd.to_datetime(pd.read_csv(D / "calendar.csv").date) if d >= T(start_cal)]
    p = pd.read_csv(D / "spy_price.csv", parse_dates=["date"]).set_index("date")
    o = np.log((p.Open + p.Dividends) / p.Close.shift())  # add the dividend on ex-dividend days
    rv = garman(o, p)
    ev = pd.read_csv(P("spx_events.csv"), parse_dates=["announce_date", "spx_eve", "spx_reaction"])
    ev["id"] = ev.event_type + "|" + ev.announce_date.astype(str)
    ev["overlap"] = np.where(ev.market == "US", ev.spx_n_us_types > 1, ev.spx_n_us_types > 0)
    ev = ev.rename(columns={"spx_eve": "eve", "spx_reaction": "reaction"})[
        ["event_type", "id", "eve", "reaction", "overlap"]
    ]
    seg = lambda d: "S0" if d < START else "S1" if d < T("2022-05-11") else "S2"
    M = Market("SPX", W, rv.to_dict(), cal, seg, US + ["US_ELECTION"])
    M.closures = [c for c in CLOSURES if c[1] <= cal[-1]] if "N0" in W else []
    M.epos = np.array(sorted({M.pos[d] for d in ev[ev.event_type.isin(M.near_types)].reaction}))
    # releases already scheduled after the end of the sample (2026-12-18): 2027-01-08 employment, 01-13 CPI, 01-27 FOMC (13, 16, and 25 trading days later)
    if cal[-1] == SAMPLE_END:
        M.epos = np.r_[M.epos, M.pos[cal[-1]] + np.array([13, 16, 25])]
    return M, ev


def load_kospi():
    W = load_panel()
    W = W[W.date <= SAMPLE_END]
    q = load_index().rename(columns=dict(O="Open", H="High", L="Low", C="Close"))[["Open", "High", "Low", "Close"]]
    q = q[q.index <= SAMPLE_END]
    rv = garman(np.log(q.Open / q.Close.shift()), q)
    e = pd.read_csv(P("event_calendar.csv"), dtype=str)
    e = e[e.reaction_day.notna()].copy()
    e["eve"], e["reaction"] = pd.to_datetime(e.eve_day), pd.to_datetime(e.reaction_day)
    e = e[e.reaction <= q.index[-1]]
    allt = e.event_type.unique().tolist()
    e["id"] = e.event_type + "|" + e.announce_date_local
    e["overlap"] = e.n_types_same_day.astype(int) > 1
    near = e[["event_type", "id", "eve", "reaction", "overlap", "scheduled"]]
    seg = lambda d: "A" if d < START else "B" if d < T("2023-07-31") else "C"
    return Market("KOSPI", W, rv.to_dict(), list(q.index), seg, allt), near


def run(D, panel_file, out, B=5000):
    buf = io.StringIO()

    def say(*x):
        print(*x)
        print(*x, file=buf)

    fm = lambda d: d.round(3).to_string(index=False)
    SP, es = load_spx(D, panel_file)
    KO, ek = load_kospi()
    # ---- main analysis ----
    Es, Ls = SP.build(es)
    Ek, Lk = KO.build(ek)
    Ek = Ek[Ek.id.isin(ek[ek.scheduled == "1"].id)]
    ms, mk = Es[~Es.overlap], Ek[~Ek.overlap & Ek.event_type.isin(US + KR)]
    bt = Boot(set(Es.ym) | set(Ls.ym) | set(Ek.ym) | set(Lk.ym), B)
    main = pd.concat([summary(SP, ms, Ls, US, bt, "SPX"), summary(KO, mk, Lk, US + KR, bt, "KOSPI")], ignore_index=True)
    main.to_csv(out / "spx_main.csv", index=False)
    c = [
        "market",
        "event_type",
        "n",
        "n_placebo",
        "n_exp",
        "k_med",
        "k_med_pl",
        "p_mw",
        "p_holm",
        "implied",
        "implied_lo",
        "implied_hi",
        "realized",
        "realized_lo",
        "realized_hi",
        "premium",
        "premium_lo",
        "premium_hi",
        "mde80",
    ]
    c2 = ["market", "event_type", "realized", "realized_nw", "premium", "premium_nw", "premium_nw_lo", "premium_nw_hi"]
    say("[1] Implied and realized excess variance and premium")
    say(fm(main[c]))
    say("\n[1b] Without winsorizing")
    say(fm(main[c2]))
    say("\n[2] Realized excess on the day before and the day after")
    say(
        fm(
            main[
                [
                    "market",
                    "event_type",
                    "realized_m1",
                    "realized_m1_lo",
                    "realized_m1_hi",
                    "realized",
                    "realized_p1",
                    "realized_p1_lo",
                    "realized_p1_hi",
                ]
            ]
        )
    )
    say("\n[3] Premium without subtracting placebo days, and the same measure on placebo days")
    say(fm(main[["market", "event_type", "raw_premium_event", "raw_premium_placebo", "premium"]]))
    # ---- the same releases in both markets ----
    j = ["event_type", "ym", "cell", "kw", "yw", "x_kw", "x_yw", "e"]
    pr = (
        ms[ms.event_type.isin(US)]
        .set_index("id")[j]
        .join(mk.set_index("id")[j], lsuffix="_s", rsuffix="_k", how="inner")
        .rename(columns={"event_type_s": "event_type", "ym_s": "ym"})
    )
    R = []
    for t in US + ["U.S. three"]:
        a = pr if t == "U.S. three" else pr[pr.event_type == t]
        if len(a) < 5:
            continue
        sub = lambda E: E[E.id.isin(a.index)]
        bs, bk = bt.mean(sub(ms), Ls, ["kw", "yw"]), bt.mean(sub(mk), Lk, ["kw", "yw"])
        r = dict(event_type=t, n=len(a))
        for i_, q in enumerate(("implied", "realized")):
            v = ("x_kw", "x_yw")[i_]
            r[q + "_spx"], r[q + "_kospi"] = a[v + "_s"].mean(), a[v + "_k"].mean()
            r[q + "_diff"] = r[q + "_kospi"] - r[q + "_spx"]
            r[q + "_diff_lo"], r[q + "_diff_hi"] = ci(bk[:, i_] - bs[:, i_])
        R.append(r)
    R = pd.DataFrame(R)
    R.to_csv(out / "spx_pairs.csv", index=False)
    pr.reset_index().to_csv(out / "spx_pair_events.csv", index=False)
    say("\n[4] Releases measured in both markets: KOSPI - SPX")
    say(fm(R))
    for y, x, lab in (
        ("x_kw_k", "x_kw_s", "implied: KOSPI on SPX"),
        ("x_yw_k", "x_yw_s", "realized: KOSPI on SPX"),
        ("x_yw_k", "x_kw_s", "KOSPI realized on SPX implied"),
        ("x_yw_s", "x_kw_s", "SPX realized on SPX implied"),
    ):
        b, se, n = ols_fe(pr, y, x)
        say(f"  slope with type fixed effects  {lab}: {b:.3f} (s.e. {se:.3f}, n={n})")
    # ---- falsification: Korean events ----
    fk = summary(SP, ms[ms.event_type.isin(KR) & (ms.mixed == 0)], Ls, KR, bt, "SPX (Korean events)")
    fk.to_csv(out / "spx_falsification.csv", index=False)
    say("\n[5] Falsification: Korean events in S&P 500 options")
    say(fm(fk[c]))
    # ---- estimates from all trading days, both markets ----
    ad = pd.concat(
        [
            all_days_table(SP, es[~es.event_type.isin(KR)], US + ["US_ELECTION"], START, B=min(B, 300)),
            all_days_table(
                KO,
                ek[ek.scheduled == "1"],
                [t for t in ek.event_type.unique() if (ek[ek.reaction >= START].event_type == t).sum() >= 5],
                START,
                B=min(B, 300),
            ),
        ],
        ignore_index=True,
    )
    ad.to_csv(out / "spx_alldays.csv", index=False)
    say("\n[5b] Event variance by type from all trading days")
    say(fm(ad))
    # ---- robustness ----
    kg = {d: sorted(g[g.N <= 30].N.unique()) for d, g in KO.by.items()}
    kd = np.array(sorted(kg), dtype="datetime64[ns]")
    gr = {}
    for d in SP.cal:  # use the KOSPI maturities of the same (or previous) day
        i = np.searchsorted(kd, np.datetime64(d), side="right") - 1
        if i >= 0:
            gr[d] = kg[T(kd[i])]
    el = es[es.event_type.isin(US + ["US_ELECTION"])]
    rs = set(el.reaction)  # another U.S. release on the eve
    V = [
        ("Main (step terms)", {}, None),
        ("Main-text estimator", dict(step=False), None),
        ("Main-text estimator, KOSPI maturities", dict(step=False, grids=gr), None),
        ("Without days with another release before the first expiry", {}, lambda E: E[E.mixed == 0]),
        ("N<=20", dict(nmax=20), None),
        ("N<=10", dict(nmax=10), None),
        ("Without one-day expiry", dict(nmin=2), None),
        ("Without releases that follow another release by one day", {}, lambda E: E[~E.eve_day.isin(rs)]),
        (
            "Without February-June 2020",
            {},
            lambda E: E[~E.ym.isin(["2020-02", "2020-03", "2020-04", "2020-05", "2020-06"])],
        ),
        ("From 2022-05-11 (daily expiries)", dict(start=T("2022-05-11")), None),
        ("2017-01~2019-09", dict(start=T("2017-01-05")), lambda E: E[E.segment == "S0"]),
        ("From January 2017", dict(start=T("2017-01-05")), None),
    ]
    Q = []
    for lab, kw, flt in V:
        E, L = SP.build(el, **kw)
        E = E[~E.overlap]
        if flt:
            E = flt(E)
        b2 = bt if set(E.ym) | set(L.ym) <= set(bt.m) else Boot(set(E.ym) | set(L.ym), B)
        s = summary(SP, E, L, US, b2, "SPX")
        s.insert(0, "variant", lab)
        Q.append(s)
    Q = pd.concat(Q, ignore_index=True)
    Q.to_csv(out / "spx_robust.csv", index=False)
    say("\n[6] Robustness (SPX)")
    say(
        fm(
            Q[
                [
                    "variant",
                    "event_type",
                    "n",
                    "n_exp",
                    "k_med",
                    "k_med_pl",
                    "p_mw",
                    "implied",
                    "implied_lo",
                    "implied_hi",
                    "realized",
                    "premium",
                    "premium_lo",
                    "premium_hi",
                ]
            ]
        )
    )
    (out / "spx_log.txt").write_text(buf.getvalue(), encoding="utf-8")
    return main, R, fk, Q, pr


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA / "spx"))
    p.add_argument("--panel", default=str(DERIVED / "spx_panel.csv.gz"))
    p.add_argument("--B", type=int, default=5000)
    a = p.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    if not Path(a.panel).exists():
        sys.exit("spx_panel.csv.gz not found. Run spx_panel.py first.")
    run(Path(a.data).resolve(), Path(a.panel).resolve(), RESULTS, a.B)
