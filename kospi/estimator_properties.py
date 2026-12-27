"""Properties of the intercept estimator: grid factors (Table 1, Table 8) and simulation (Tables 3, 4, and S7, Section 5).

Part 1. Curvature and noise factors of the least-squares intercept (Proposition 1). With weights c_j = 1/n - M*(N_j - M)/S,
the intercept equals sum(c_j*w_j). A quadratic term kappa*N^2 shifts it by kappa*sum(c_j*N_j^2) = -kappa*Gamma; pricing
errors with standard deviations sigma*N_j give it the standard deviation sigma*Lambda, Lambda = sqrt(sum(c_j^2*N_j^2)).
Part 2. A known event variance is added to the term structures of placebo eves: recovered mean difference, size, and power
by estimator and by expiry grid. The estimator restricted to e >= 0 is max(k, 0) (Proposition 3).
Input : panel_atm.csv.gz, eve_events.csv, eve_placebo.csv
Output: table1.csv, grid_factors.csv (Table 8), table3.csv (all grids; Figure 3), table4.csv (Table 4: 80 events; Table S7: 30 and 80 events)
"""

import numpy as np
import pandas as pd
from common import EVENT_TYPES, load_eves, load_panel
from scipy import stats

KEYS = ["segment", "wd", "gap"]
GRIDS = {
    "Monthly + Thursday + Monday": ({"M", "WT", "WM"}, 30),
    "Monthly + Thursday": ({"M", "WT"}, 30),
    "Monthly + Monday": ({"M", "WM"}, 30),
    "Monthly only": ({"M"}, 45),
}
curves = {d: g.sort_values("N") for d, g in load_panel().groupby("date")}
events, placebo = load_eves()
events = events[(events.scheduled == 1) & (events.overlap == 0) & events.event_type.isin(EVENT_TYPES)]


def weights(n):
    """Weights of the intercept and of the slope of the least-squares line."""
    m, x = n.mean(), n - n.mean()
    s = (x * x).sum()
    return 1 / len(n) - m * x / s, x / s


def line(d, products, nmax, two=False):
    g = curves.get(d)
    if g is None:
        return None
    g = g[g["prod"].isin(products) & (g.N <= nmax)].drop_duplicates("N")
    if two:
        g = g.head(2)
    if len(g) < 2:
        return None
    n, w = g.N.values.astype(float), g.w.values
    c, b = weights(n)
    a, e = b @ w, c @ w
    if a <= 0:
        return None
    return dict(a=a, k=e / a, curvature=c @ n**2, noise=np.sqrt((c**2 * n**2).sum()), noise_equal=np.sqrt((c**2).sum()),
                n1=n[0], n2=n[1], m=len(n))  # fmt: skip


def fits(D, products, nmax, two=False):
    r = [line(d, products, nmax, two) for d in D.eve_day]
    keep = [x is not None for x in r]
    return pd.concat([D[keep].reset_index(drop=True), pd.DataFrame([x for x in r if x])
                      .rename(columns=dict(a="a_g", k="k_g"))], axis=1)  # fmt: skip


# ---------------- Part 1 ----------------
rows = []
eC = events[events.segment == "C"].drop(columns=["a", "k"])
pC = placebo[placebo.segment == "C"].drop(columns=["a", "k"])
common = None
for g, (p, m) in GRIDS.items():
    f = fits(eC, p, m)
    common = set(f.eve_day) if common is None else common & set(f.eve_day)
for g, (p, m) in GRIDS.items():
    f, h = fits(eC, p, m), fits(pC, p, m)
    f = f[f.eve_day.isin(common)]
    u = stats.mannwhitneyu(f.k_g, h.k_g, alternative="greater")
    rows.append(dict(sample="segment C", grid=g, n=len(f), expiries=f.m.mean(), n1=f.n1.median(), n2=f.n2.median(),
                     curvature=-f.curvature.median(), curvature_mean=-f.curvature.mean(), noise=f.noise.median(),
                     noise_equal=f.noise_equal.median(), sd_placebo=h.k_g.std(),
                     iqr_placebo=np.subtract(*h.k_g.quantile([0.75, 0.25])), median_placebo=h.k_g.median(),
                     negative_placebo=(h.k_g < 0).mean(), auc=u.statistic / (len(f) * len(h))))  # fmt: skip
for s, nmax in (("A", 45), ("B", 30), ("C", 30)):
    f = fits(events[events.segment == s].drop(columns=["a", "k"]), {"M", "WT", "WM"}, nmax)
    h = fits(placebo[placebo.segment == s].drop(columns=["a", "k"]), {"M", "WT", "WM"}, nmax)
    u = stats.mannwhitneyu(f.k_g, h.k_g, alternative="greater")
    rows.append(dict(sample="actual", grid="segment " + s, n=len(f), expiries=f.m.mean(), n1=f.n1.median(), n2=f.n2.median(),
                     curvature=-f.curvature.median(), curvature_mean=-f.curvature.mean(), noise=f.noise.median(),
                     noise_equal=f.noise_equal.median(), sd_placebo=h.k_g.std(),
                     iqr_placebo=np.subtract(*h.k_g.quantile([0.75, 0.25])), median_placebo=h.k_g.median(),
                     negative_placebo=(h.k_g < 0).mean(), auc=u.statistic / (len(f) * len(h))))  # fmt: skip
G = pd.DataFrame(rows)
G.to_csv("grid_factors.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(G.round(3).to_string(index=False))

# Table 1: the factors for two expiries at the median trading days to the first and second expiry of each segment
two = G[G["sample"] == "actual"][["grid", "n1", "n2"]].copy()
two["Gamma"] = two.n1 * two.n2
two["Lambda"] = np.sqrt(2) * two.n1 * two.n2 / (two.n2 - two.n1)
two.to_csv("table1.csv", index=False)
print("\nTable 1\n" + two.round(1).to_string(index=False))

# Shape of the term structure on placebo eves: average daily variance to the first expiry and between successive expiries
shape = []
for d in placebo[placebo.segment != "A"].eve_day:
    g = curves[d]
    g = g[g.N <= 30].drop_duplicates("N")
    n, w = np.r_[0, g.N.values].astype(float), np.r_[0, g.w.values]
    step = np.diff(np.diff(w) / np.diff(n))
    shape.append(((step >= 0).all(), (step <= 0).all()))
rising, falling = np.mean(shape, axis=0)
print("Placebo eves with daily variance rising throughout %.2f, falling throughout %.2f" % (rising, falling))

# ---------------- Part 2 ----------------
DELTAS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
rng = np.random.default_rng(20261223)
REP = 2000
rec, power = [], []


def simulate(P_, k0, k1, sizes, label):
    """Rejection rates of the test of means and of the rank test when n placebo eves receive an event."""
    out = []
    lo, hi = np.quantile(k0, [0.01, 0.99])
    for n in sizes:
        rm = rr = 0
        for _ in range(REP):
            j = rng.permutation(len(k0))
            a, b = k1[j[:n]], k0[j[n:]]
            aw, bw = np.clip(a, lo, hi), np.clip(b, lo, hi)
            t = (aw.mean() - bw.mean()) / np.sqrt(aw.var(ddof=1) / n + bw.var(ddof=1) / len(b))
            rm += t > stats.norm.ppf(0.95)
            rr += stats.mannwhitneyu(a, b, alternative="greater").pvalue < 0.05
        out.append((n, rm / REP, rr / REP))
    return out


allp = placebo[placebo.segment != "A"].drop(columns=["a", "k"])
full = fits(allp, {"M", "WT", "WM"}, 30)
true_a = full.set_index("eve_day").a_g
for name, D, (p, m), two in (
    [("Least squares, unrestricted", allp, GRIDS["Monthly + Thursday + Monday"], False),
     ("Two shortest expiries", allp, GRIDS["Monthly + Thursday + Monday"], True)]
    + [("Segment C: " + g, pC, v, False) for g, v in GRIDS.items()]
):  # fmt: skip
    f = fits(D, p, m, two)
    f = f[f.eve_day.isin(true_a.index)]
    a = f.eve_day.map(true_a).values  # the added variance is delta normal days of the full grid
    for restricted in (False, True) if name.startswith("Least") else (False,):
        k0 = np.maximum(f.k_g.values, 0) if restricted else f.k_g.values
        label = name.replace("unrestricted", "non-negative") if restricted else name
        for delta in DELTAS:
            k1 = f.k_g.values + delta * a / f.a_g.values
            if restricted:
                k1 = np.maximum(k1, 0)
            lo, hi = np.quantile(np.r_[k0, k1], [0.01, 0.99])
            u = stats.mannwhitneyu(k1, k0, alternative="greater").statistic / len(k0) ** 2
            rec.append(dict(estimator=label, delta=delta, n=len(k0), recovered=(k1.clip(lo, hi) - k0.clip(lo, hi)).mean(),
                            recovered_raw=(k1 - k0).mean(), auc=u))  # fmt: skip
            if delta in (0.0, 0.2, 0.35, 0.5):
                for n, x, y in simulate(None, k0, k1, (30, 80), label):
                    power.append(dict(estimator=label, delta=delta, events=n, mean_test=x, rank_test=y))
rec, power = pd.DataFrame(rec), pd.DataFrame(power)
rec.to_csv("table3.csv", index=False)
power.to_csv("table4.csv", index=False)
print(rec.round(3).to_string(index=False))
print(power.to_string(index=False))
