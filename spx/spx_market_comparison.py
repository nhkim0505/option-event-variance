"""Premium for the same U.S. releases in S&P 500 and KOSPI 200 options (Sections 6.7 and S11).

The test is the difference in the premium between the two markets for the releases that can be measured in both. The month
bootstrap draws the same months in both markets. Three estimates: the unrestricted intercept, the variance of the option that
expires on the reaction day (no fitted intercept), and S&P 500 estimates from maturities as in Korea.
Output: spx_premium.csv (S&P 500 releases), spx_market_difference.csv, spx_market_difference_loyo.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import table9_tableS5 as x

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(x.DATA / "spx"))
args = p.parse_args()
SP, es = x.load_spx(Path(args.data).resolve(), x.DERIVED / "spx_panel.csv.gz")
KO, ek = x.load_kospi()
scheduled = set(ek[ek.scheduled == "1"].id)


def winsorize(E, L):
    for c in "ky":
        lo, hi = pd.concat([E[c], L[c]]).quantile([0.01, 0.99])
        E[c + "w"], L[c + "w"] = E[c].clip(lo, hi), L[c].clip(lo, hi)
    return E[E.cell.isin(L.cell)], L


def one_day(M, d, far):
    """k and y from the option that expires on the reaction day, relative to the average daily variance up to the longest
    expiry within far trading days."""
    d, out = d.copy(), []
    for r in d.itertuples():
        g = M.by[r.eve_day].sort_values("N")
        g = g[g.N <= far]
        n, w = g.N.values.astype(float), g.w.values
        s = (w[-1] - w[0]) / (n[-1] - 1) if len(n) > 1 and n[0] == 1 else np.nan
        out.append((w[0] / s - 1, M.rv[r.reaction_day] / s - 1) if s > 0 else (np.nan, np.nan))
    d[["k", "y"]] = out
    return d.dropna(subset=["k", "y"])


def tables(M, ev, keep=None, **kw):
    E, L = M.build(ev, **kw)
    return E[~E.overlap & (E.id.isin(keep) if keep else True)], L


S, K = tables(SP, es), tables(KO, ek, scheduled)
kospi_grid = {d: sorted(g[g.N <= 30].N.unique()) for d, g in KO.by.items()}
dates = np.array(sorted(kospi_grid))
grids = {d: kospi_grid[dates[np.searchsorted(dates, d, side="right") - 1]] for d in SP.by if d >= dates[0]}
SETS = {
    "unrestricted intercept": (S, K),
    "option expiring on the reaction day": (
        winsorize(*[one_day(SP, d, 8) for d in S]),
        winsorize(*[one_day(KO, d, 30) for d in K]),
    ),
    "S&P 500 maturities as in KOSPI 200": (tables(SP, es, step=False, grids=grids), K),
}
months = set().union(*[set(d.ym) for v in SETS.values() for m in v for d in m])
bt = x.Boot(months, 10000, seed=2026)
text = lambda v: "[%.2f, %.2f]" % tuple(np.nanquantile(v, [0.025, 0.975]))
two_sided = lambda z: 2 * min(np.mean(z <= 0), np.mean(z >= 0))


def mean_excess(E, L, columns):
    return [(E[c] - E.cell.map(L.groupby("cell")[c].mean())).mean() for c in columns]


def one_market(T, types, columns):
    E, L = T
    E = E[E.event_type.isin(types)]
    b = bt.mean(E, L, columns)
    return len(E), mean_excess(E, L, columns), b


rows = []
for name, (s, _) in SETS.items():
    for w in (True, False):
        c = ["kw", "yw"] if w else ["k", "y"]
        for t in x.US + ["All three"]:
            n, v, b = one_market(s, x.US if t == "All three" else [t], c)
            z = b[:, 0] - b[:, 1]
            rows.append(dict(measure=name, winsorized=w, event_type=t, n=n, implied=v[0], implied_ci=text(b[:, 0]), realized=v[1],
                             realized_ci=text(b[:, 1]), premium=v[0] - v[1], premium_ci=text(z), p=two_sided(z)))  # fmt: skip
pd.DataFrame(rows).to_csv(x.RESULTS / "spx_premium.csv", index=False)
pd.set_option("display.width", 230)
print("[1] S&P 500 releases")
print(pd.DataFrame(rows).round(3).to_string(index=False))


def difference(name, types, w, without=None):
    s, k = SETS[name]
    c = ["kw", "yw"] if w else ["k", "y"]
    both = set(s[0][s[0].event_type.isin(types)].id) & set(k[0].id)
    pick = lambda T: (T[0][T[0].id.isin(both) & (T[0].ym.str[:4] != str(without))], T[1])
    n, vs, bs = one_market(pick(s), types, c)
    _, vk, bk = one_market(pick(k), types, c)
    ps, pk = bs[:, 0] - bs[:, 1], bk[:, 0] - bk[:, 1]
    d = lambda j: bk[:, j] - bs[:, j]
    return dict(measure=name, winsorized=w, event_type=types[0] if len(types) == 1 else "All three", n=n,
        implied_spx=vs[0], implied_kospi=vk[0], implied_diff=vk[0] - vs[0], implied_diff_ci=text(d(0)), implied_diff_p=two_sided(d(0)),
        realized_spx=vs[1], realized_kospi=vk[1], realized_diff=vk[1] - vs[1], realized_diff_ci=text(d(1)), realized_diff_p=two_sided(d(1)),
        premium_spx=vs[0] - vs[1], premium_spx_ci=text(ps), premium_kospi=vk[0] - vk[1], premium_kospi_ci=text(pk),
        premium_diff=vk[0] - vk[1] - vs[0] + vs[1], premium_diff_ci=text(pk - ps), p=two_sided(pk - ps))  # fmt: skip


R = pd.DataFrame(
    [difference(n, t, w) for n in SETS for w in (True, False) for t in ([["NFP"], ["CPI"], ["FOMC"], x.US])]
)
R.to_csv(x.RESULTS / "spx_market_difference.csv", index=False)
print("\n[2] KOSPI 200 minus S&P 500, same releases")
print(R.round(3).to_string(index=False))
Y = pd.DataFrame(
    [
        dict(without=y, **difference("unrestricted intercept", ["FOMC"], w, y))
        for w in (True, False)
        for y in range(2019, 2027)
    ]
)
Y.to_csv(x.RESULTS / "spx_market_difference_loyo.csv", index=False)
print("\n[3] FOMC decisions, leaving out one year")
print(Y[["without", "winsorized", "n", "premium_diff", "premium_diff_ci", "p"]].round(4).to_string(index=False))

# ---------------- premium without subtracting placebo days, and slopes ----------------
rng = np.random.default_rng(7)


def slope(a, b):
    a = a - a.mean()
    return (a * b).sum() / (a * a).sum()


out = []
for market, (E, L), types in (("S&P 500", S, x.US), ("KOSPI 200", K, x.US + x.KR)):
    for w in (True, False):
        k, y = ("kw", "yw") if w else ("k", "y")
        e, l = E[E.event_type.isin(types)].copy(), L.copy()
        l = l[l.cell.isin(e.cell)].copy()
        base = l.groupby("cell")[[k, y]].mean()
        for d in (e, l):
            for c in (k, y):
                d["z" + c] = d[c] - d.cell.map(base[c])
        ms = sorted(set(e.ym) | set(l.ym))
        ge, gl = dict(list(e.groupby("ym"))), dict(list(l.groupby("ym")))
        share = e.cell.value_counts(normalize=True)
        B = []
        for _ in range(2000):
            m = rng.choice(ms, len(ms))
            a, b = pd.concat([ge[i] for i in m if i in ge]), pd.concat([gl[i] for i in m if i in gl])
            q = (b[k] - b[y]).groupby(b.cell).mean()
            v = share.reindex(q.index).fillna(0)
            B.append(
                (
                    (a[k] - a[y]).mean(),
                    (q * v).sum() / v.sum(),
                    slope(a["z" + k], a["z" + y]),
                    slope(b["z" + k], b["z" + y]),
                )
            )
        B = np.array(B)
        raw = (e[k] - e[y]).mean()
        est = (
            raw,
            raw - (e["z" + k] - e["z" + y]).mean(),
            slope(e["z" + k], e["z" + y]),
            slope(l["z" + k], l["z" + y]),
        )
        r = dict(market=market, winsorized=w, n=len(e), n_placebo=len(l))
        for j, c in enumerate(("direct_events", "direct_placebo", "slope_events", "slope_placebo")):
            r[c], r[c + "_ci"] = est[j], text(B[:, j])
        r["slope_difference"], r["slope_difference_ci"] = est[2] - est[3], text(B[:, 2] - B[:, 3])
        out.append(r)
out = pd.DataFrame(out)
out.to_csv(x.RESULTS / "spx_direct_and_slopes.csv", index=False)
print("\n[4] Premium without subtracting placebo days, and slopes of realized on implied excess variance")
print(out.round(3).to_string(index=False))
